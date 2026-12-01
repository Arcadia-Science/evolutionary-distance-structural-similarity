"""Run and report the six matched distance/response controls on fresh families."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.controls import PROTOCOL, run_control_family
from twilight_zone_explorer.estimands import aggregate_targets
from twilight_zone_explorer.io import (
    metric_provenance,
    read_parquet,
    write_parquet,
    write_resolved_config,
)
from twilight_zone_explorer.substitution import expected_identity
from twilight_zone_explorer.sweep import enumerate_cells


def main():
    cfg = load_config("config/matched_controls.yaml")
    dest = Path(cfg.runtime.results_dir)
    cells = enumerate_cells(cfg)
    assert len(cells) == 6
    write_resolved_config(cfg, dest)
    signature = metric_provenance(cfg)["metric_signature"]

    def work(cell):
        fit_path = dest / "cells" / f"fits_{cell['cell_id']:03d}.parquet"
        family_path = dest / "cells" / f"families_{cell['cell_id']:03d}.parquet"
        if fit_path.exists() and family_path.exists():
            fits, m = read_parquet(fit_path)
            families, fm = read_parquet(family_path)
            if (
                m.get("metric_signature") == fm.get("metric_signature") == signature
                and m.get("config_hash") == fm.get("config_hash") == cfg.config_hash
                and len(fits) == cfg.runtime.replicates * 9
                and len(families) == cfg.runtime.replicates
            ):
                return
        fits, families = [], []
        for rep in range(cfg.runtime.replicates):
            rows, family = run_control_family(cell, rep, cfg)
            fits.extend(rows)
            families.append(family)
        write_parquet(pd.DataFrame(fits), fit_path, cfg)
        write_parquet(pd.DataFrame(families), family_path, cfg)

    Parallel(n_jobs=cfg.runtime.n_jobs, verbose=5)(delayed(work)(c) for c in cells)
    fits = pd.concat(
        [read_parquet(dest / "cells" / f"fits_{c['cell_id']:03d}.parquet")[0] for c in cells],
        ignore_index=True,
    )
    families = pd.concat(
        [read_parquet(dest / "cells" / f"families_{c['cell_id']:03d}.parquet")[0] for c in cells],
        ignore_index=True,
    )
    assert not fits.duplicated(["cell_id", "replicate", "predictor", "response"]).any()
    assert fits.groupby(["cell_id", "replicate"]).size().eq(9).all()
    assert len(families) == len(cells) * cfg.runtime.replicates
    assert fits.groupby(["cell_id", "replicate"]).n_pairs.nunique().eq(1).all()
    for frame in (fits, families):
        frame["half_identity_pct"] = frame.k.map(
            lambda k: round(100 * float(expected_identity(np.log(2) / k)))
        )
    write_parquet(fits, dest / "fits.parquet", cfg)
    write_parquet(families, dest / "families.parquet", cfg)
    keys = ["cell_id", "half_identity_pct", "mean_pw_distance", "predictor", "response"]
    summaries = []
    for key, group in fits.groupby(keys):
        summaries.append(
            {
                **dict(zip(keys, key, strict=True)),
                **aggregate_targets(group),
                "both_parameters_25pct": float(group.both_parameters_25pct.mean()),
                "converged_fraction": float(group.converged.mean()),
                "predictor_clamped_fraction": float(group.predictor_clamped_fraction.mean()),
                "mean_sse": float(group.sse.mean()),
            }
        )
    summary = pd.DataFrame(summaries)
    write_parquet(summary, dest / "summary.parquet", cfg)
    summary.to_csv(dest / "summary.csv", index=False)

    contrasts = []
    for key, group in fits.groupby(["cell_id", "half_identity_pct", "mean_pw_distance"]):
        for target in ("slope", "both_parameters"):
            success = (
                group["target__slope__relative_error"].abs() <= 0.25
                if target == "slope"
                else group.both_parameters_25pct
            ).astype(float)
            table = group.assign(success=success).pivot(
                index="replicate", columns=["predictor", "response"], values="success"
            )
            effects = {}
            for response in ("clean", "noisy_unclipped", "noisy_clipped"):
                effects[f"gain_true_distance__{response}"] = (
                    table["true", response] - table["sampled_inverse", response]
                )
            for predictor in ("true", "sampled_inverse"):
                effects[f"gain_remove_noise__{predictor}"] = (
                    table[predictor, "clean"] - table[predictor, "noisy_unclipped"]
                )
                effects[f"gain_remove_clipping__{predictor}"] = (
                    table[predictor, "noisy_unclipped"] - table[predictor, "noisy_clipped"]
                )
            effects["expected_inverse_minus_true__clean"] = (
                table["expected_inverse", "clean"] - table["true", "clean"]
            )
            effects["noise_interaction_with_distance_gain"] = (
                effects["gain_true_distance__noisy_unclipped"]
                - effects["gain_true_distance__clean"]
            )
            for name, values in effects.items():
                delta = float(values.mean())
                se = float(values.std(ddof=1) / np.sqrt(len(values)))
                contrasts.append(
                    dict(
                        cell_id=key[0],
                        half_identity_pct=key[1],
                        mean_pw_distance=key[2],
                        target=target,
                        contrast=name,
                        paired_accuracy_difference=delta,
                        mc_se=se,
                        mc_normal_lo=delta - 1.96 * se,
                        mc_normal_hi=delta + 1.96 * se,
                        n_families=len(values),
                    )
                )
    pd.DataFrame(contrasts).to_csv(dest / "paired_contrasts.csv", index=False)

    manifest = dict(
        protocol=PROTOCOL,
        settings=len(cells),
        independent_families=len(families),
        fitted_arms=len(fits),
        nonconverged=int((~fits.converged.astype(bool)).sum()),
        max_expected_inverse_error=float(families.expected_inverse_max_abs_error.max()),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interval_calibration=False,
    )
    (dest / "validation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print(
        summary.pivot(
            index=["half_identity_pct", "mean_pw_distance"],
            columns=["predictor", "response"],
            values="target__slope__accuracy_25pct",
        )
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()

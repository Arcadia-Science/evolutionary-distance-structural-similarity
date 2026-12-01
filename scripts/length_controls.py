"""Matched sequence-length intervention and family-level paired comparisons."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.estimands import aggregate_targets
from twilight_zone_explorer.io import (
    metric_provenance,
    read_parquet,
    write_parquet,
    write_resolved_config,
)
from twilight_zone_explorer.length_controls import LENGTHS, PROTOCOL, run_length_family
from twilight_zone_explorer.substitution import expected_identity
from twilight_zone_explorer.sweep import enumerate_cells


def main():
    cfg = load_config("config/length_controls.yaml")
    dest = Path(cfg.runtime.results_dir)
    cells = enumerate_cells(cfg)
    write_resolved_config(cfg, dest)
    signature = metric_provenance(cfg)["metric_signature"]

    def work(cell):
        paths = [
            dest / "cells" / f"{kind}_{cell['cell_id']:03d}.parquet"
            for kind in ("fits", "families")
        ]
        if all(p.exists() for p in paths):
            saved = [read_parquet(p) for p in paths]
            if all(
                m.get("metric_signature") == signature and m.get("config_hash") == cfg.config_hash
                for _, m in saved
            ):
                if [len(df) for df, _ in saved] == [
                    cfg.runtime.replicates * 4,
                    cfg.runtime.replicates * 3,
                ]:
                    return
        fits, families = [], []
        for rep in range(cfg.runtime.replicates):
            rows, metrics = run_length_family(cell, rep, cfg)
            fits.extend(rows)
            families.extend(metrics)
        for frame, path in zip((fits, families), paths, strict=True):
            write_parquet(pd.DataFrame(frame), path, cfg)

    Parallel(n_jobs=cfg.runtime.n_jobs, verbose=5)(delayed(work)(c) for c in cells)
    frames = []
    for kind in ("fits", "families"):
        frame = pd.concat(
            [read_parquet(dest / "cells" / f"{kind}_{c['cell_id']:03d}.parquet")[0] for c in cells],
            ignore_index=True,
        )
        frame["half_identity_pct"] = frame.k.map(
            lambda k: round(100 * float(expected_identity(np.log(2) / k)))
        )
        write_parquet(frame, dest / f"{kind}.parquet", cfg)
        frames.append(frame)
    fits, families = frames
    assert not fits.duplicated(["cell_id", "replicate", "predictor"]).any()
    assert fits.groupby(["cell_id", "replicate"]).size().eq(4).all()
    assert families.groupby(["cell_id", "replicate"]).size().eq(3).all()
    for frame in frames:
        for field in ("tree_distance_hash", "response_hash", "n_pairs"):
            assert frame.groupby(["cell_id", "replicate"])[field].nunique().eq(1).all()
    keys = ["cell_id", "half_identity_pct", "mean_pw_distance", "predictor"]
    summary = pd.DataFrame(
        [
            {
                **dict(zip(keys, key, strict=True)),
                **aggregate_targets(g),
                "both_parameters_25pct": g.both_parameters_25pct.mean(),
                "clamped_fraction": g.predictor_clamped_fraction.mean(),
                "unresolved_fraction": g.observed_unresolved_fraction.mean(),
                "converged_fraction": g.converged.mean(),
                "mean_predictor_rmse": g.predictor_rmse.mean(),
            }
            for key, g in fits.groupby(keys)
        ]
    )
    summary.to_csv(dest / "summary.csv", index=False)
    write_parquet(summary, dest / "summary.parquet", cfg)
    contrasts = []
    for key, g in fits.groupby(keys[:3]):
        for target in ("slope", "both_parameters"):
            success = (
                (g["target__slope__relative_error"].abs() <= 0.25) & g.converged
                if target == "slope"
                else g.both_parameters_25pct & g.converged
            )
            table = g.assign(success=success.astype(float)).pivot(
                index="replicate", columns="predictor", values="success"
            )
            for low, high in [("100", "300"), ("300", "1000"), ("100", "1000"), ("1000", "true")]:
                difference = table[high] - table[low]
                delta = difference.mean()
                se = difference.std(ddof=1) / np.sqrt(len(difference))
                contrasts.append(
                    {
                        **dict(zip(keys[:3], key, strict=True)),
                        "target": target,
                        "contrast": f"{high}_minus_{low}",
                        "accuracy_gain": delta,
                        "mc_se": se,
                        "mc_normal_lo": delta - 1.96 * se,
                        "mc_normal_hi": delta + 1.96 * se,
                        "n_families": len(difference),
                    }
                )
    pd.DataFrame(contrasts).to_csv(dest / "paired_contrasts.csv", index=False)
    zone_keys = ["half_identity_pct", "mean_pw_distance", "seq_length_actual"]
    zone_columns = [
        c
        for c in families
        if c.startswith("regime__")
        and ("__F_" in c or "__V_" in c or "__frac_pairs_" in c or c.endswith("__mean_r"))
    ]
    zones = families.groupby(zone_keys)[zone_columns].mean().reset_index()
    zones.to_csv(dest / "zone_summary.csv", index=False)
    manifest = dict(
        protocol=PROTOCOL,
        settings=len(cells),
        lengths=LENGTHS,
        independent_families=len(fits) // 4,
        fitted_arms=len(fits),
        nonconverged=int((~fits.converged).sum()),
        metric_signature=signature,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interval_calibration=False,
    )
    (dest / "validation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

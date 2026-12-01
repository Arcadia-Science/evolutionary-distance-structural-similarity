"""Replay the length experiment exactly, crossing lengths with ceiling choices."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from twilight_zone_explorer.clamp_controls import PROTOCOL, run_clamp_family
from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.io import metric_provenance, read_parquet, write_parquet
from twilight_zone_explorer.sweep import enumerate_cells


def main():
    # This original config is the seed namespace: changing it would break matching.
    cfg = load_config("config/length_controls.yaml")
    dest = Path("results/clamp_controls")
    signature = metric_provenance(cfg)["metric_signature"]
    cells = enumerate_cells(cfg)

    def work(cell):
        path = dest / "cells" / f"fits_{cell['cell_id']:03d}.parquet"
        if path.exists():
            saved, meta = read_parquet(path)
            if meta.get("metric_signature") == signature and len(saved) == 1500:
                return
        rows = []
        for rep in range(cfg.runtime.replicates):
            rows.extend(run_clamp_family(cell, rep, cfg))
        write_parquet(pd.DataFrame(rows), path, cfg)

    Parallel(n_jobs=3, verbose=5)(delayed(work)(c) for c in cells)
    fits = pd.concat(
        [read_parquet(dest / "cells" / f"fits_{c['cell_id']:03d}.parquet")[0] for c in cells],
        ignore_index=True,
    )
    fits["half_identity_pct"] = np.where(fits.k > 0.1, 35, 10)
    fits["slope_accuracy"] = fits.converged & (fits["target__slope__relative_error"].abs() <= 0.25)
    assert fits.groupby(["cell_id", "replicate"]).size().eq(10).all()
    for field in ["tree_distance_hash", "response_hash"]:
        assert fits.groupby(["cell_id", "replicate"])[field].nunique().eq(1).all()
    assert (
        fits.groupby(["cell_id", "replicate", "seq_length_actual"])
        .identity_hash.nunique()
        .eq(1)
        .all()
    )
    old = pd.read_parquet("results/length_controls/fits.parquet")
    baseline = fits[(fits.epsilon == 0.001) | (fits.predictor == "true")]
    joined = baseline.merge(
        old, on=["cell_id", "replicate", "seq_length_actual"], suffixes=("_new", "_old")
    )
    assert len(joined) == len(old) == 3600
    for field in ["tree_distance_hash", "response_hash", "fitted_params"]:
        assert joined[field + "_new"].eq(joined[field + "_old"]).all()
    write_parquet(fits, dest / "fits.parquet", cfg)
    keys = ["half_identity_pct", "mean_pw_distance", "seq_length_actual", "epsilon"]
    summary = (
        fits.groupby(keys)[
            [
                "slope_accuracy",
                "both_parameters_25pct",
                "predictor_clamped_fraction",
                "observed_unresolved_fraction",
                "predictor_ceiling",
            ]
        ]
        .mean()
        .reset_index()
    )
    summary.to_csv(dest / "summary.csv", index=False)
    contrasts = []
    for key, g in fits[fits.seq_length_actual > 0].groupby(keys[:3]):
        for target in ["slope_accuracy", "both_parameters_25pct"]:
            t = g.pivot(index="replicate", columns="epsilon", values=target).astype(float)
            for e in [0.01, 0.0001]:
                delta = t[e] - t[0.001]
                se = delta.std(ddof=1) / np.sqrt(len(delta))
                contrasts.append(
                    {
                        **dict(zip(keys[:3], key, strict=True)),
                        "target": target,
                        "epsilon": e,
                        "gain_vs_default": delta.mean(),
                        "mc_se": se,
                        "mc_lo": delta.mean() - 1.96 * se,
                        "mc_hi": delta.mean() + 1.96 * se,
                    }
                )
    pd.DataFrame(contrasts).to_csv(dest / "paired_contrasts.csv", index=False)
    manifest = dict(
        protocol=PROTOCOL,
        families=900,
        fits=len(fits),
        nonconverged=int((~fits.converged).sum()),
        baseline_exact_match=True,
        epsilons=[0.01, 0.001, 0.0001],
        seed_config="config/length_controls.yaml",
        metric_signature=signature,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (dest / "validation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

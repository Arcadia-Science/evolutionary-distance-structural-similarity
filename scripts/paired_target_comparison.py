"""Compare initial-rate and whole-curve recovery within the same saved fits."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from paired_recovery_comparison import (
    REPEATS,
    ROOT,
    SEED,
    bootstrap_grid,
    paired_statistics,
    prepare_pairs,
)
from statsmodels.stats.multitest import multipletests

PREDICTORS = ("true", "sequence")


def target_statistics(initial, whole):
    """Reuse paired inference with explicit target names (positive = initial advantage)."""
    names = {
        "true_only_pass": "initial_only_pass",
        "sequence_only_pass": "whole_only_pass",
        "true_recovery_pct": "initial_recovery_pct",
        "sequence_recovery_pct": "whole_recovery_pct",
        "loss_pp": "difference_pp",
    }
    return {names.get(k, k): v for k, v in paired_statistics(initial, whole).items()}


def compare_targets(data, repeats=REPEATS, seed=SEED):
    """Keep the two criteria paired and retain each family's repeated timings."""
    rows, blocks = [], []
    for (depth, half), cell in data.groupby(["depth_index", "half_index"]):
        assert cell.replicate.is_unique
        for predictor in PREDICTORS:
            rows.append(
                {
                    "depth_index": depth,
                    "half_index": half,
                    "mean_pw_distance": cell.mean_pw_distance.iloc[0],
                    "half_distance": cell.half_distance.iloc[0],
                    "beta": 0,
                    "predictor": predictor,
                    **target_statistics(
                        cell[f"initial_rate_{predictor}"], cell[f"whole_curve_{predictor}"]
                    ),
                }
            )
    cells = pd.DataFrame(rows)
    cells["p_holm"] = multipletests(cells.p_exact, method="holm")[1]
    for _, stratum in data.groupby("depth_index"):
        matrices = []
        for predictor in PREDICTORS:
            values = stratum.assign(
                difference=stratum[f"initial_rate_{predictor}"].astype(int)
                - stratum[f"whole_curve_{predictor}"].astype(int)
            ).pivot(index="replicate", columns="half_index", values="difference")
            assert values.notna().all().all()
            matrices.append(values.to_numpy())
        blocks.append(np.stack(matrices, axis=-1))
    draws = bootstrap_grid(blocks, repeats=repeats, seed=seed)
    overall = []
    for i, predictor in enumerate(PREDICTORS):
        subset = cells[cells.predictor == predictor]
        lo, hi = np.quantile(draws[:, i], [0.025, 0.975])
        overall.append(
            {
                "predictor": predictor,
                "beta": 0,
                "n_independent_families": len(data[["depth_index", "replicate"]].drop_duplicates()),
                "n_conditions": len(subset),
                "initial_recovery_pct": subset.initial_recovery_pct.mean(),
                "whole_recovery_pct": subset.whole_recovery_pct.mean(),
                "initial_only_pct": (100 * subset.initial_only_pass / subset.n_families).mean(),
                "whole_only_pct": (100 * subset.whole_only_pass / subset.n_families).mean(),
                "difference_pp": subset.difference_pp.mean(),
                "ci_low_pp": lo,
                "ci_high_pp": hi,
                "holm_initial_advantage_cells": int(
                    ((subset.p_holm < 0.05) & (subset.difference_pp > 0)).sum()
                ),
                "holm_whole_advantage_cells": int(
                    ((subset.p_holm < 0.05) & (subset.difference_pp < 0)).sum()
                ),
            }
        )
    return cells, pd.DataFrame(overall)


def main():
    source = ROOT / "results/dense_core/fits.parquet"
    fits = pd.read_parquet(source)
    assert fits.beta.eq(0).all()
    data = prepare_pairs(fits)
    assert len(data) == 12800
    assert data.groupby(["depth_index", "half_index"]).size().eq(50).all()
    cells, overall = compare_targets(data)
    assert len(cells) == 512
    dest = ROOT / "results/paired_target_comparison"
    dest.mkdir(parents=True, exist_ok=True)
    cells.to_csv(dest / "cells.csv", index=False)
    overall.to_csv(dest / "overall.csv", index=False)
    sources = [source, Path(__file__), ROOT / "scripts/paired_recovery_comparison.py"]
    (dest / "provenance.json").write_text(
        json.dumps(
            {
                "sha256": {
                    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sources
                },
                "bootstrap_repeats": REPEATS,
                "seed": SEED,
                "contrast": "initial-rate minus whole-curve success, within the same fit",
                "tests": (
                    "two-sided exact McNemar; Holm across 512 cell/predictor tests "
                    "as a separate exploratory testing family"
                ),
                "cell_interval": (
                    "conservative pointwise 95% difference of simultaneous "
                    "97.5% Clopper-Pearson bounds"
                ),
                "overall_interval": (
                    "pointwise 95% percentile family bootstrap within 16 "
                    "mean-distance strata; all timings and predictors retained"
                ),
                "estimand": "equally weighted mean across the fixed 256-condition beta-zero grid",
            },
            indent=2,
        )
        + "\n"
    )
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()

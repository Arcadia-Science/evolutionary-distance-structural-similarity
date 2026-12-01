"""Paired true-minus-sequence recovery comparisons for the beta-zero dense grid."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parents[1]
SEED = 20260919
REPEATS = 10000


def paired_statistics(true, inferred):
    """Exact McNemar test and conservative pointwise CI for paired risk difference.

    Simultaneous 97.5% Clopper–Pearson bounds on the two discordant
    probabilities imply at least 95% coverage for their difference by Bonferroni.
    This remains nondegenerate when the observed outcomes are all identical.
    """
    true, inferred = np.asarray(true, dtype=bool), np.asarray(inferred, dtype=bool)
    assert true.shape == inferred.shape and true.ndim == 1 and len(true) > 0
    n = len(true)
    b, c = int((true & ~inferred).sum()), int((~true & inferred).sum())
    blo, bhi = proportion_confint(b, n, alpha=0.025, method="beta")
    clo, chi = proportion_confint(c, n, alpha=0.025, method="beta")
    return {
        "n_families": n,
        "both_pass": int((true & inferred).sum()),
        "true_only_pass": b,
        "sequence_only_pass": c,
        "neither_pass": int((~true & ~inferred).sum()),
        "true_recovery_pct": 100 * true.mean(),
        "sequence_recovery_pct": 100 * inferred.mean(),
        "loss_pp": 100 * (b - c) / n,
        "ci_low_pp": 100 * (blo - chi),
        "ci_high_pp": 100 * (bhi - clo),
        "p_exact": binomtest(b, b + c, p=0.5).pvalue if b + c else 1.0,
    }


def prepare_pairs(fits):
    """Validate one-to-one pairing and independently reconstruct recovery verdicts."""
    fits = fits.copy()
    assert fits.predictor.isin(["true", "inferred"]).all()
    a, k = fits["target__S_inf__estimate"], fits["target__k__estimate"]
    at, kt = fits["target__S_inf__truth"], fits["target__k__truth"]
    valid = fits.converged & np.isfinite(a) & np.isfinite(k)
    fits["initial_rate"] = valid & ((a * k / (at * kt) - 1).abs() <= 0.25)
    fits["whole_curve"] = valid & ((a / at - 1).abs() <= 0.25) & ((k / kt - 1).abs() <= 0.25)
    assert fits.whole_curve.equals(fits.both_parameters_25pct)
    keys = ["depth_index", "half_index", "replicate"]
    left = fits[fits.predictor == "true"].set_index(keys).sort_index()
    right = fits[fits.predictor == "inferred"].set_index(keys).sort_index()
    assert left.index.is_unique and right.index.is_unique
    assert left.index.equals(right.index)
    for field in [
        "parent_id",
        "tree_distance_hash",
        "identity_hash",
        "noise_hash",
        "response_hash",
        "mean_pw_distance",
        "half_distance",
        "beta",
        "target__S_inf__truth",
        "target__k__truth",
    ]:
        assert left[field].equals(right[field]), f"Pairing mismatch: {field}"
    meta = left.reset_index()
    for field in ["parent_id", "tree_distance_hash", "identity_hash", "noise_hash"]:
        assert meta.groupby(["depth_index", "replicate"])[field].nunique().eq(1).all()
    for target in ["initial_rate", "whole_curve"]:
        meta[f"{target}_true"] = left[target].to_numpy()
        meta[f"{target}_sequence"] = right[target].to_numpy()
    return meta


def bootstrap_grid(blocks, repeats=REPEATS, seed=SEED):
    """Resample families within distance strata; retain timings and targets together.

    Each block has shape (families, timings, targets), containing paired differences.
    """
    rng = np.random.default_rng(seed)
    draws = np.zeros((repeats, blocks[0].shape[-1]))
    for block in blocks:
        n = len(block)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=repeats)
        draws += weights @ block.mean(axis=1) / n / len(blocks)
    return 100 * draws


def main():
    source = ROOT / "results/dense_core/fits.parquet"
    fits = pd.read_parquet(source)
    assert fits.beta.eq(0).all()
    data = prepare_pairs(fits)
    assert len(data) == 12800
    rows, blocks = [], []
    targets = ["initial_rate", "whole_curve"]
    for (depth, half), cell in data.groupby(["depth_index", "half_index"]):
        assert len(cell) == 50 and cell.replicate.nunique() == 50
        for target in targets:
            rows.append(
                {
                    "depth_index": depth,
                    "half_index": half,
                    "mean_pw_distance": cell.mean_pw_distance.iloc[0],
                    "half_distance": cell.half_distance.iloc[0],
                    "beta": 0,
                    "target": target,
                    **paired_statistics(cell[f"{target}_true"], cell[f"{target}_sequence"]),
                }
            )
    cells = pd.DataFrame(rows)
    assert len(cells) == 512
    cells["p_holm"] = multipletests(cells.p_exact, method="holm")[1]
    for _, stratum in data.groupby("depth_index"):
        matrices = []
        for target in targets:
            values = stratum.assign(
                difference=stratum[f"{target}_true"].astype(int)
                - stratum[f"{target}_sequence"].astype(int)
            ).pivot(index="replicate", columns="half_index", values="difference")
            assert values.shape == (50, 16) and values.notna().all().all()
            matrices.append(values.to_numpy())
        blocks.append(np.stack(matrices, axis=-1))
    assert len(blocks) == 16
    draws = bootstrap_grid(blocks)
    overall = []
    for i, target in enumerate(targets):
        subset = cells[cells.target == target]
        lo, hi = np.quantile(draws[:, i], [0.025, 0.975])
        overall.append(
            {
                "target": target,
                "beta": 0,
                "n_independent_families": 800,
                "n_conditions": 256,
                "true_recovery_pct": subset.true_recovery_pct.mean(),
                "sequence_recovery_pct": subset.sequence_recovery_pct.mean(),
                "loss_pp": subset.loss_pp.mean(),
                "ci_low_pp": lo,
                "ci_high_pp": hi,
                "holm_significant_loss_cells": int(
                    ((subset.p_holm < 0.05) & (subset.loss_pp > 0)).sum()
                ),
                "holm_significant_gain_cells": int(
                    ((subset.p_holm < 0.05) & (subset.loss_pp < 0)).sum()
                ),
            }
        )
    dest = ROOT / "results/paired_recovery_comparison"
    dest.mkdir(parents=True, exist_ok=True)
    cells.to_csv(dest / "cells.csv", index=False)
    pd.DataFrame(overall).to_csv(dest / "overall.csv", index=False)
    (dest / "provenance.json").write_text(
        json.dumps(
            {
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "seed": SEED,
                "bootstrap_repeats": REPEATS,
                "cell_test": "two-sided exact McNemar; Holm across all 512 cell/target tests",
                "cell_interval": (
                    "conservative pointwise 95%: difference of simultaneous 97.5% CP bounds"
                ),
                "overall_interval": (
                    "pointwise percentile family bootstrap, stratified by 16 mean distances"
                ),
                "overall_estimand": (
                    "equally weighted mean recovery difference over the fixed beta-zero grid"
                ),
            },
            indent=2,
        )
        + "\n"
    )
    print(pd.DataFrame(overall).to_string(index=False))


if __name__ == "__main__":
    main()

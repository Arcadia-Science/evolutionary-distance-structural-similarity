"""Prespecified bias-versus-spread diagnosis using saved precision-probe draws only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


def wilson(success, n):
    p, z = success / n, norm.ppf(0.975)
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def main():
    source = Path("results/stage_a_precision/fits.parquet")
    protocol = Path("docs/checkpoint-protocols.md")
    frame = pd.read_parquet(source)
    assert len(frame) == 150 and frame.converged.all()
    assert not frame.duplicated(["mean_pw_distance", "replicate"]).any()
    rows, summaries = [], []
    for depth, g in frame.groupby("mean_pw_distance"):
        g = g.sort_values("replicate")
        est = g["target__slope__estimate"].to_numpy()
        truth = g["target__slope__truth"].to_numpy()
        lo = g["target__slope__ci_lo"].to_numpy()
        hi = g["target__slope__ci_hi"].to_numpy()
        error = est - truth
        variances = []
        for value in g.bootstrap_joint_draws:
            draws = np.asarray(json.loads(value)["coupling_draws_block"])
            variances.append(np.nanvar(draws, ddof=1))
        available = np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
        folds = g.replicate.to_numpy() % 2
        corrected = np.zeros(len(g), dtype=bool)
        original = available & (lo <= truth) & (truth <= hi)
        for fold in [0, 1]:
            test, train = folds == fold, folds != fold
            bias = float(error[train].mean())
            corrected[test] = (
                available[test]
                & (lo[test] - bias <= truth[test])
                & (truth[test] <= hi[test] - bias)
            )
            n = int(test.sum())
            for method, success in [("original", original), ("bias_corrected", corrected)]:
                count = int(success[test].sum())
                lower, upper = wilson(count, n)
                rows.append(
                    dict(
                        depth=depth,
                        test_fold=fold,
                        method=method,
                        n=n,
                        n_available=int(available[test].sum()),
                        coverage=count / n,
                        coverage_lo=lower,
                        coverage_hi=upper,
                        training_bias=bias,
                        rejects_bias_only=(
                            method == "bias_corrected" and count / n < 0.9 and upper < 0.95
                        ),
                    )
                )
        summaries.append(
            dict(
                depth=depth,
                n=len(g),
                original_coverage=float(original.mean()),
                corrected_coverage_descriptive=float(corrected.mean()),
                paired_change_descriptive=float(
                    (corrected.astype(int) - original.astype(int)).mean()
                ),
                mean_error=float(error.mean()),
                empirical_sd=float(est.std(ddof=1)),
                bootstrap_rms_sd=float(np.sqrt(np.mean(variances))),
                empirical_to_bootstrap_sd=float(est.std(ddof=1) / np.sqrt(np.mean(variances))),
                interval_availability=float(available.mean()),
            )
        )
    dest = Path("results/interval_diagnosis")
    dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "heldout_coverage.csv", index=False)
    result = pd.DataFrame(summaries)
    result.to_csv(dest / "summary.csv", index=False)
    meta = dict(
        source=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        new_simulations=0,
        corrected_intervals_deployable=False,
    )
    (dest / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(result.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

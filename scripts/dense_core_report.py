"""Summarize all dense-core cells; point accuracy and paired differences, not calibrated power."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_distribution

DEST = Path("results/dense_core")


def wilson(p, n):
    z = 1.95996398454
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def main(destination=DEST):
    global DEST
    DEST = Path(destination)
    fits = pd.read_parquet(DEST / "fits.parquet")
    budgets = pd.read_parquet(DEST / "budgets.parquet")
    keys = ["cell_id", "depth_index", "half_index", "mean_pw_distance", "half_distance"]
    summary = []
    for key, g in fits.groupby(keys + ["predictor"]):
        row = dict(zip(keys + ["predictor"], key, strict=True))
        row["n_families"] = len(g)
        row["converged_fraction"] = float(g.converged.mean())
        row["clamped_fraction"] = float(g.clamped_fraction.mean())
        for target in ["slope", "k", "S_inf"]:
            errors = g[f"target__{target}__relative_error"]
            valid = errors[np.isfinite(errors) & g.converged]
            row[target + "__median_signed_relative_error"] = (
                float(valid.median()) if len(valid) else np.nan
            )
            row[target + "__median_absolute_relative_error"] = (
                float(valid.abs().median()) if len(valid) else np.nan
            )
            row[target + "__q90_absolute_relative_error"] = (
                float(valid.abs().quantile(0.9)) if len(valid) else np.nan
            )
            row[target + "__n_valid"] = len(valid)
            row[target + "__bound_fraction"] = float(g[f"target__{target}__fit_at_bound"].mean())
            for tol in [10, 25, 50]:
                p = float(((errors.abs() <= tol / 100) & g.converged).mean())
                name = f"{target}__accuracy_{tol}pct"
                row[name] = p
                row[name + "__lo"], row[name + "__hi"] = wilson(p, len(g))
        row["both__accuracy_25pct"] = float(g.both_parameters_25pct.mean())
        row["both__accuracy_25pct__lo"], row["both__accuracy_25pct__hi"] = wilson(
            row["both__accuracy_25pct"], len(g)
        )
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(DEST / "summary.csv", index=False)
    contrast = []
    for key, g in fits.groupby(keys):
        for target in ["slope", "k", "S_inf", "both"]:
            ok = (
                g.both_parameters_25pct
                if target == "both"
                else ((g[f"target__{target}__relative_error"].abs() <= 0.25) & g.converged)
            )
            t = g.assign(success=ok.astype(float)).pivot(
                index="parent_id", columns="predictor", values="success"
            )
            delta = t["true"] - t["inferred"]
            se = float(delta.std(ddof=1) / np.sqrt(len(delta)))

            # Simultaneous 97.5% exact marginal intervals give a conservative
            # 95% difference interval by the union bound, valid under pairing.
            def bounds(values):
                successes, n = int(values.sum()), len(values)
                lo = (
                    0.0
                    if successes == 0
                    else beta_distribution.ppf(0.0125, successes, n - successes + 1)
                )
                hi = (
                    1.0
                    if successes == n
                    else beta_distribution.ppf(0.9875, successes + 1, n - successes)
                )
                return float(lo), float(hi)

            true_lo, true_hi = bounds(t["true"])
            inferred_lo, inferred_hi = bounds(t["inferred"])
            contrast.append(
                {
                    **dict(zip(keys, key, strict=True)),
                    "target": target,
                    "true_minus_inferred": float(delta.mean()),
                    "mc_se": se,
                    "normal_interval_degenerate": se == 0.0,
                    "conservative_95_lo": true_lo - inferred_hi,
                    "conservative_95_hi": true_hi - inferred_lo,
                    "mc_lo": float(delta.mean() - 1.96 * se),
                    "mc_hi": float(delta.mean() + 1.96 * se),
                }
            )
    contrast = pd.DataFrame(contrast)
    contrast.to_csv(DEST / "paired_contrasts.csv", index=False)
    numeric = [
        c for c in budgets.select_dtypes("number") if c not in keys + ["parent_id", "replicate"]
    ]
    means = budgets.groupby(keys)[numeric].mean().reset_index()
    for basis in ["observed", "expected"]:
        means[f"identity__{basis}__n_defined_share"] = (
            budgets.groupby(keys)[f"identity__{basis}__daylight__share"].count().to_numpy()
        )
    means.to_csv(DEST / "budget_summary.csv", index=False)

    headline = {}
    for predictor in ["true", "inferred"]:
        sub = summary[summary.predictor == predictor]
        headline[predictor] = {
            t: int((sub[t + "__accuracy_25pct"] >= 0.8).sum())
            for t in ["slope", "k", "S_inf", "both"]
        }
    headline["max_slope_gap"] = (
        contrast[contrast.target == "slope"].sort_values("true_minus_inferred").iloc[-1].to_dict()
    )
    headline["total_clean_variance_range"] = [
        float(means["identity__observed__V_total"].min()),
        float(means["identity__observed__V_total"].max()),
    ]
    (DEST / "headline.json").write_text(json.dumps(headline, indent=2) + "\n")
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()

"""Compare every prespecified topology on common axes; independent across beta."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_distribution

DEST = Path("results/dense_topology")
BETAS = [-1.9, -1.5, -0.75, 0.0, 2.0, 10.0]


def exact_bounds(p, n=50, tail=0.0125):
    count = int(round(p * n))
    return (
        0.0 if count == 0 else float(beta_distribution.ppf(tail, count, n - count + 1)),
        1.0 if count == n else float(beta_distribution.ppf(1 - tail, count + 1, n - count)),
    )


def main():
    summary = pd.read_csv(DEST / "summary.csv")
    budgets = pd.read_csv(DEST / "budget_summary.csv")
    parents = pd.read_csv(DEST / "parent_tree_metrics.csv")
    assert len(summary) == 3072 and len(budgets) == 1536 and len(parents) == 4800
    assert not summary.duplicated(["beta", "cell_id", "predictor"]).any()
    rows = []
    for (beta, predictor), g in summary.groupby(["beta", "predictor"]):
        rows.append(
            dict(
                beta=beta,
                predictor=predictor,
                **{
                    target: int((g[target + "__accuracy_25pct"] >= 0.8).sum())
                    for target in ["slope", "k", "S_inf", "both"]
                },
            )
        )
    counts = pd.DataFrame(rows)
    counts.to_csv(DEST / "recovery_cell_counts.csv", index=False)

    # Across-beta contrasts use independent parents; these are not paired interventions.
    comparisons = []
    baseline = summary[summary.beta == 0].set_index(["cell_id", "predictor"])
    for _, r in summary[summary.beta != 0].iterrows():
        ref = baseline.loc[(r.cell_id, r.predictor)]
        for target in ["slope", "both"]:
            key = target + "__accuracy_25pct"
            p, q = float(r[key]), float(ref[key])
            lo, hi = exact_bounds(p)
            ref_lo, ref_hi = exact_bounds(q)
            comparisons.append(
                dict(
                    beta=r.beta,
                    cell_id=r.cell_id,
                    depth_index=r.depth_index,
                    half_index=r.half_index,
                    mean_pw_distance=r.mean_pw_distance,
                    half_distance=r.half_distance,
                    predictor=r.predictor,
                    target=target,
                    accuracy_difference_vs_beta0=p - q,
                    independent_mc_se=np.sqrt(p * (1 - p) / 50 + q * (1 - q) / 50),
                    conservative_95_lo=lo - ref_hi,
                    conservative_95_hi=hi - ref_lo,
                )
            )
    pd.DataFrame(comparisons).to_csv(DEST / "independent_beta_contrasts.csv", index=False)

    parents["median_to_mean_distance"] = parents.distance_median / parents.mean_pw_distance
    tree_summary = parents.groupby("beta")[
        ["colless_norm", "sackin_norm", "median_to_mean_distance", "distance_cv"]
    ].agg(["mean", "median", "min", "max"])
    tree_summary.to_csv(DEST / "tree_distribution_summary.csv")

    # Describe across-shape variability at every cell rather than just a selected peak.
    inferred = summary[summary.predictor == "inferred"]
    spread = inferred.groupby(["cell_id", "mean_pw_distance", "half_distance"])[
        "slope__accuracy_25pct"
    ].agg(["min", "max"])
    spread["range"] = spread["max"] - spread["min"]
    spread.to_csv(DEST / "slope_spread_across_shapes.csv")
    headline = dict(
        counts=counts.to_dict(orient="records"),
        median_slope_range=float(spread["range"].median()),
        cells_with_slope_range_at_least_20points=int((spread["range"] >= 0.2 - 1e-12).sum()),
        max_slope_range=float(spread["range"].max()),
    )
    (DEST / "headline.json").write_text(json.dumps(headline, indent=2) + "\n")
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()

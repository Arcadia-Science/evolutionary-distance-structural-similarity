"""Map assumed structural curves and coverage-tree comparisons onto expected identity.

Replays the 900 Stage A coverage trees, not observed identities or real proteins.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.io import provenance
from twilight_zone_explorer.regimes import r_of_d
from twilight_zone_explorer.substitution import expected_identity
from twilight_zone_explorer.trees import make_tree, true_pairwise_distances


def main():
    cfg = load_config("config/stage_a_coverage.yaml")
    dest = Path("results/sequence_identity_context")
    dest.mkdir(parents=True, exist_ok=True)
    model = dict(
        matrix=cfg.substitution.matrix,
        alpha=cfg.substitution.gamma_alpha[0],
        p_inv=cfg.substitution.p_inv[0],
    )
    length = cfg.substitution.seq_length[0]
    rows = []
    for identity in (0.9, 0.7, 0.5, 0.35, 0.3, 0.2, 0.15, 0.1):
        distance = brentq(
            lambda x, target=identity: float(expected_identity(x, **model)) - target, 0, 1000
        )
        row = dict(expected_identity=identity, true_distance=distance)
        for k in (0.1, 1.0):
            row[f"fraction_of_ceiling_k_{k:g}"] = -np.expm1(-k * distance)
        for s in cfg.resolution_scenarios:
            r = float(r_of_d(distance, length, s, **model))
            row[f"r_{s.label}"] = r
            row[f"zone_{s.label}"] = (
                "daylight" if r >= 0.8 else "twilight" if r >= 0.2 else "midnight"
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(dest / "identity_lookup.csv", index=False)

    bins = np.array([0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.000001])
    labels = ["<10", "10–20", "20–35", "35–50", "50–70", "70–90", "90–100"]
    records = []
    axes_grid = product(
        cfg.tree_axes.n_taxa,
        cfg.tree_axes.beta,
        cfg.tree_axes.mean_pw_distance,
        range(cfg.runtime.replicates),
    )
    for tree_id, (n, beta, depth, rep) in enumerate(axes_grid):
        rng = np.random.default_rng(np.random.SeedSequence([cfg.runtime.seed, tree_id]))
        tree = make_tree(
            n, beta, cfg.tree_axes.clock_cv[0], depth, rng, height_model=cfg.tree_axes.height_model
        )
        _, distances = true_pairwise_distances(tree)
        distances = distances[np.triu_indices(n, 1)]
        identity = expected_identity(distances, **model)
        groups = np.digitize(identity, bins) - 1
        for k in (0.1, 1.0):
            response = 0.6 * -np.expm1(-k * distances)
            shifted = response - response[0]
            v = (shifted - shifted.mean()) ** 2
            for b, label in enumerate(labels):
                mask = groups == b
                records.append(
                    dict(
                        tree_id=tree_id,
                        replicate=rep,
                        n_taxa=n,
                        beta=beta,
                        mean_pw_distance=depth,
                        k=k,
                        identity_bin=label,
                        n_pairs=len(distances),
                        pair_fraction=float(mask.mean()),
                        V_total=float(v.mean()),
                        V_bin=float(v[mask].sum() / len(v)),
                        variation_share=float(v[mask].sum() / v.sum()) if v.sum() else np.nan,
                    )
                )
    frame = pd.DataFrame(records)
    np.testing.assert_allclose(frame.groupby(["tree_id", "k"]).pair_fraction.sum(), 1)
    np.testing.assert_allclose(frame.groupby(["tree_id", "k"]).variation_share.sum(), 1)
    frame.to_csv(dest / "identity_budgets_by_tree.csv", index=False)
    mean = (
        frame.groupby(["mean_pw_distance", "k", "identity_bin"])[
            ["pair_fraction", "variation_share", "V_bin", "V_total"]
        ]
        .mean()
        .reset_index()
    )
    mean.to_csv(dest / "identity_budget_overview.csv", index=False)
    meta = provenance(cfg)
    meta.update(
        analysis="expected-identity replay of Stage A coverage trees; no empirical data",
        independent_trees=str(frame.tree_id.nunique()),
    )
    (dest / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

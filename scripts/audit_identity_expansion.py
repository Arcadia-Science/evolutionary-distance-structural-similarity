"""Independently audit expanded collections; write numerical outputs only."""

import json
from pathlib import Path

import mixed_family_confirmation_report as checks
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_distribution
from scipy.stats import t

from twilight_zone_explorer.config import SweepConfig
from twilight_zone_explorer.grouping_paths import ROOT, SOURCE, design_counts
from twilight_zone_explorer.mixed_families import IDENTITY_TARGETS, digest, save_json
from twilight_zone_explorer.substitution import expected_identity


def main():
    cells, replicates, planned = design_counts()
    checks.DEST = SOURCE
    gate = json.loads((SOURCE / "gate.json").read_text())
    assert gate["status"] == "passed" and gate["passed"] == gate["attempted"] == planned
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    cfg = SweepConfig.model_validate(manifest["config"])
    for name, checksum in manifest["sources"].items():
        assert digest(ROOT / name) == checksum, name
    scores = pd.read_csv(SOURCE / "scores.csv")
    budgets = pd.read_parquet(SOURCE / "budgets.parquet")
    seeds = pd.read_csv(SOURCE / "seed_plan.csv")
    assert len(scores) == planned and len(budgets) == planned * 12
    assert len(scores[["cell", "replicate"]].drop_duplicates()) == planned
    assert scores.groupby("cell").size().eq(replicates).all()
    assert set(scores.cell) == set(range(cells))
    assert set(scores.replicate) == set(range(replicates))
    for name, field in [
        ("seed_plan.csv", "seed_plan_sha256"),
        ("anchors.csv", "anchor_plan_sha256"),
    ]:
        assert digest(SOURCE / name) == manifest[field]
    original = pd.read_csv(ROOT / "results/mixed_family_confirmation/seed_plan.csv")
    for stage in ["topology", "sequences"]:
        assert seeds[stage].nunique() == planned * 10
        assert not set(seeds[stage]).intersection(original[stage])
    np.testing.assert_allclose(
        expected_identity(cfg.tree_axes.mean_pw_distance, matrix="WAG", alpha=1, p_inv=0),
        IDENTITY_TARGETS,
        atol=1e-12,
        rtol=0,
    )
    pd.DataFrame(
        [
            dict(
                cell=b * len(IDENTITY_TARGETS) + d,
                beta=beta,
                reference_expected_identity=q,
                mean_pw_distance=cfg.tree_axes.mean_pw_distance[d],
                collections=replicates,
            )
            for b, beta in enumerate(cfg.tree_axes.beta)
            for d, q in enumerate(IDENTITY_TARGETS)
        ]
    ).to_csv(SOURCE / "design.csv", index=False)
    elapsed = []
    for row in scores.itertuples():
        expected_beta = cfg.tree_axes.beta[row.cell // len(IDENTITY_TARGETS)]
        expected_depth = cfg.tree_axes.mean_pw_distance[row.cell % len(IDENTITY_TARGETS)]
        assert row.beta == expected_beta and np.isclose(row.mean_pw_distance, expected_depth)
        elapsed.append(checks.audit_collection(row, budgets, seeds, manifest, cfg))
    scores["any_false_join"] = scores.false_joined_pairs > 0
    keys = ["cell", "beta", "mean_pw_distance"]
    summary = (
        scores.groupby(keys)
        .agg(
            replicates=("replicate", "size"),
            collections_with_false_join=("any_false_join", "sum"),
            pair_retention=("target_pair_retention", "mean"),
            pair_retention_sd=("target_pair_retention", "std"),
            baseline_pair_retention=("baseline_pair_retention", "mean"),
            false_joined_pairs=("false_joined_pairs", "sum"),
            predicted_joined_pairs=("predicted_joined_pairs", "sum"),
            anchor_recall=("anchor_recall", "mean"),
            fragments=("target_fragment_count", "mean"),
        )
        .reset_index()
    )
    summary["false_join_fraction"] = (
        summary.false_joined_pairs / summary.predicted_joined_pairs.replace(0, np.nan)
    )
    margin = t.ppf(0.975, replicates - 1) * summary.pair_retention_sd / np.sqrt(replicates)
    summary["pair_retention_lo"] = (summary.pair_retention - margin).clip(0, 1)
    summary["pair_retention_hi"] = (summary.pair_retention + margin).clip(0, 1)
    k = summary.collections_with_false_join
    summary["false_join_collection_probability_upper95"] = [
        float(beta_distribution.ppf(0.95, int(x) + 1, replicates - int(x)))
        if x < replicates
        else 1.0
        for x in k
    ]
    for band in ["daylight", "twilight", "midnight"]:
        band_counts = (
            scores.groupby(keys)[[band + "_pairs", band + "_retained"]].sum().reset_index()
        )
        summary = summary.merge(band_counts, on=keys, validate="one_to_one")
    summary.to_csv(SOURCE / "summary.csv", index=False)
    budget_summary = (
        budgets.groupby(keys + ["half_distance", "response", "grouping"])
        .agg(
            V_all=("V_all", "mean"),
            V_retained=("V_retained", "mean"),
            V_lost=("V_lost", "mean"),
            defined_shares=("retained_variance_share", "count"),
            retained_variance_share=("retained_variance_share", "mean"),
            mean_separation_all=("mean_separation_all", "mean"),
            mean_separation_retained=("mean_separation_retained", "mean"),
        )
        .reset_index()
    )
    for metric in [
        "V_all",
        "V_retained",
        "V_lost",
        "retained_variance_share",
        "mean_separation_all",
        "mean_separation_retained",
    ]:
        grouped = budgets.groupby(keys + ["half_distance", "response", "grouping"])[metric]
        variation = grouped.agg(["std", "count"]).reset_index()
        variation = variation.rename(columns={"std": metric + "_sd", "count": metric + "_n"})
        budget_summary = budget_summary.merge(
            variation, on=keys + ["half_distance", "response", "grouping"], validate="one_to_one"
        )
        margin = (
            t.ppf(0.975, budget_summary[metric + "_n"] - 1)
            * budget_summary[metric + "_sd"]
            / np.sqrt(budget_summary[metric + "_n"])
        )
        budget_summary[metric + "_lo"] = (budget_summary[metric] - margin).clip(lower=0)
        budget_summary[metric + "_hi"] = budget_summary[metric] + margin
        if metric == "retained_variance_share":
            budget_summary[metric + "_hi"] = budget_summary[metric + "_hi"].clip(upper=1)
    budget_summary.to_csv(SOURCE / "budget_summary.csv", index=False)
    audit = dict(
        status="passed",
        independently_checked_collections=planned,
        checked_budgets=len(budgets),
        replayed_targets=cells,
        false_joined_pairs=int(scores.false_joined_pairs.sum()),
        predicted_joined_pairs=int(scores.predicted_joined_pairs.sum()),
        audit_script_sha256=digest(Path(__file__)),
        collection_auditor_sha256=digest(Path(checks.__file__)),
        input_hashes={
            name: digest(SOURCE / name)
            for name in ["scores.csv", "budgets.parquet", "manifest.json", "gate.json"]
        },
    )
    save_json(SOURCE / "audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Independently reconstruct focal-only groups, identities and variance calculations."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from twilight_zone_explorer import substitution, trees
from twilight_zone_explorer.config import SweepConfig
from twilight_zone_explorer.grouping_paths import ROOT, SOURCE, design_counts
from twilight_zone_explorer.mixed_families import IDENTITY_TARGETS, digest, save_json, select_anchor
from twilight_zone_explorer.rng import derive_seed, spawn
from twilight_zone_explorer.substitution import expected_identity

DEST = SOURCE


def audit_collection(row, budgets, seed_plan, manifest, cfg):
    dest = DEST / f"cell{row.cell}_rep{row.replicate}"
    status = json.loads((dest / "status.json").read_text())
    assert status["status"] == "passed"
    for name, expected in status["hashes"].items():
        assert hashlib.sha256((dest / name).read_bytes()).hexdigest() == expected
    truth = pd.read_csv(dest / "truth.csv")
    ids = truth.id.tolist()
    assert len(set(ids)) == 32 and truth.groupby("family").size().eq(32).all()
    assert all(len(x) == 5 and x[0] == "p" and x[1:].isdigit() for x in ids)
    adjacency = {x: set() for x in ids}
    for line in (dest / "hits.tsv").read_text().splitlines():
        a, b, identity, qc, tc = line.split("\t")
        if float(identity) >= 0.3 and float(qc) >= 0.8 and float(tc) >= 0.8:
            adjacency[a].add(b)
            adjacency[b].add(a)
    # Independent graph traversal, not the scipy adapter used in the runner.
    labels = {}
    for node in ids:
        if node in labels:
            continue
        stack = [node]
        while stack:
            current = stack.pop()
            if current in labels:
                continue
            labels[current] = node
            stack.extend(adjacency[current] - labels.keys())
    group = np.array([labels[x] for x in ids])
    saved_groups = pd.read_csv(dest / "partitions.csv").set_index("id").loc[ids, "group"].to_numpy()
    assert np.array_equal(group[:, None] == group, saved_groups[:, None] == saved_groups)
    family_seeds = seed_plan[(seed_plan.cell == row.cell) & (seed_plan.replicate == row.replicate)]
    for family in range(1):
        expected_seed = derive_seed(
            manifest["seed_namespace"], row.cell, row.replicate * 10 + family, "sequences"
        )
        assert truth[truth.family == family].sequence_seed.eq(expected_seed).all()
        assert int(family_seeds[family_seeds.family == family].sequences.iloc[0]) == expected_seed
    target = truth[truth.family == 0].sort_values("tip")
    target_groups = np.array([labels[x] for x in target.id])
    i, j = np.triu_indices(32, 1)
    kept = target_groups[i] == target_groups[j]
    assert np.isclose(kept.mean(), row.target_pair_retention)
    assert len(set(target_groups)) == row.target_fragment_count
    anchor_tip = int(row.anchor_tip)
    assert anchor_tip == status["anchor_tip"]
    assert anchor_tip == select_anchor(cfg, row.cell, row.replicate)
    anchor_group = group == labels[target.id.iloc[anchor_tip]]
    assert np.isclose((anchor_group & (truth.family.to_numpy() == 0)).sum() / 32, row.anchor_recall)
    pairs = pd.read_parquet(dest / "target_pairs.parquet")
    assert np.array_equal(kept, pairs.retained)
    # Verify identities directly from the raw FASTA, independent of saved q.
    lines = (dest / "input.fasta").read_text().splitlines()
    seqs = {lines[k][1:]: lines[k + 1] for k in range(0, len(lines), 2)}
    assert list(seqs) == ids and all(len(s) == 300 for s in seqs.values())
    residues = np.array([list(seqs[x]) for x in target.id])
    q = (residues[i] == residues[j]).mean(axis=1)
    assert np.array_equal(q, pairs.known_alignment_identity)
    assert np.isclose(pairs.true_distance.mean(), row.mean_pw_distance, rtol=1e-12)
    if row.replicate == 0:
        # Replay one prespecified target per cell to check the provenance-to-data link.
        tree = trees.make_tree(
            32,
            row.beta,
            0.3,
            cfg.tree_axes.mean_pw_distance[row.cell % len(cfg.tree_axes.mean_pw_distance)],
            spawn(manifest["seed_namespace"], row.cell, 0, "topology"),
        )
        labels, distances = trees.true_pairwise_distances(tree)
        np.testing.assert_array_equal(distances[i, j], pairs.true_distance.to_numpy())
        replay = substitution.simulate_columns(
            tree, length=300, seed=derive_seed(manifest["seed_namespace"], row.cell, 0, "sequences")
        )
        assert [replay[x] for x in labels] == [seqs[x] for x in target.id]
    for band, mask in [
        ("daylight", q > 0.35),
        ("twilight", (q >= 0.2) & (q <= 0.35)),
        ("midnight", q < 0.2),
    ]:
        assert mask.sum() == getattr(row, band + "_pairs")
        assert (mask & kept).sum() == getattr(row, band + "_retained")
    for budget in budgets[
        (budgets.cell == row.cell) & (budgets.replicate == row.replicate)
    ].itertuples():
        clean = 0.6 * (
            1 - np.exp(-np.log(2) * pairs.true_distance.to_numpy() / budget.half_distance)
        )
        response = (
            clean
            if budget.response == "clean"
            else np.clip(clean + 0.02 * pairs.standard_noise.to_numpy(), 0, 1)
        )
        mask = kept if budget.grouping == "mmseqs" else pairs.baseline_retained.to_numpy()
        centered = (response - response.mean()) ** 2
        assert np.isclose(centered.mean(), budget.V_all, rtol=1e-12, atol=1e-16)
        assert np.isclose((centered * mask).mean(), budget.V_retained, rtol=1e-12, atol=1e-16)
        assert np.isclose((centered * ~mask).mean(), budget.V_lost, rtol=1e-12, atol=1e-16)
    return status["elapsed_seconds"]


def main():
    cells, replicates, planned = design_counts()
    gate = json.loads((SOURCE / "gate.json").read_text())
    assert gate["status"] == "passed" and gate["passed"] == gate["attempted"] == planned
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    cfg = SweepConfig.model_validate(manifest["config"])
    for name, checksum in manifest["sources"].items():
        snapshot = SOURCE / "source_snapshot" / name
        assert digest(snapshot if snapshot.exists() else ROOT / name) == checksum, name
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
    for stage in ["topology", "sequences"]:
        assert seeds[stage].nunique() == planned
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
        elapsed.append(audit_collection(row, budgets, seeds, manifest, cfg))
    keys = ["cell", "beta", "mean_pw_distance"]
    summary = (
        scores.groupby(keys)
        .agg(
            replicates=("replicate", "size"),
            pair_retention=("target_pair_retention", "mean"),
            pair_retention_sd=("target_pair_retention", "std"),
            baseline_pair_retention=("baseline_pair_retention", "mean"),
            anchor_recall=("anchor_recall", "mean"),
            fragments=("target_fragment_count", "mean"),
        )
        .reset_index()
    )
    margin = t.ppf(0.975, replicates - 1) * summary.pair_retention_sd / np.sqrt(replicates)
    summary["pair_retention_lo"] = (summary.pair_retention - margin).clip(0, 1)
    summary["pair_retention_hi"] = (summary.pair_retention + margin).clip(0, 1)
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
        audit_script_sha256=digest(Path(__file__)),
        search_scope="single focal family",
        input_hashes={
            name: digest(SOURCE / name)
            for name in ["scores.csv", "budgets.parquet", "manifest.json", "gate.json"]
        },
    )
    save_json(SOURCE / "audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()

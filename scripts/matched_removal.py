"""Exact one-member removal expectations on the saved confirmation graphs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.grouping_paths import BASE, SOURCE, design_counts
from twilight_zone_explorer.sampling import deletion_partitions, matched_masks
from twilight_zone_explorer.sequence_grouping import search_components

ROOT = Path(__file__).resolve().parents[1]

DEST = BASE / "matched_removal"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def traversal(n, edges, removed=None):
    """Independent traversal for checking the sparse-matrix implementation."""
    adjacency = [set() for _ in range(n)]
    for a, b in edges:
        if removed not in (a, b):
            adjacency[a].add(b)
            adjacency[b].add(a)
    groups = np.full(n, -1)
    for v in range(n):
        if groups[v] != -1:
            continue
        stack = [v]
        while stack:
            node = stack.pop()
            if groups[node] != -1:
                continue
            groups[node] = v
            stack.extend(x for x in adjacency[node] if groups[x] == -1)
    return groups


def main():
    _, _, planned = design_counts()
    audit = json.loads((SOURCE / "audit.json").read_text())
    assert audit["status"] == "passed" and audit["independently_checked_collections"] == planned
    DEST.mkdir(exist_ok=False)
    sources = [
        ROOT / "scripts/matched_removal.py",
        ROOT / "src/twilight_zone_explorer/sampling.py",
        ROOT / "src/twilight_zone_explorer/sequence_grouping.py",
        ROOT / "docs/focal-family-grouping.md",
        SOURCE / "audit.json",
        SOURCE / "manifest.json",
        SOURCE / "scores.csv",
    ]
    (DEST / "manifest.json").write_text(
        json.dumps(
            dict(
                protocol="matched-removal/v1",
                original_collections=planned,
                link_policy="fixed",
                random_control="exact_uniform_32",
                target_policy="uniform_articulation",
                sources={str(p.relative_to(ROOT)): digest(p) for p in sources},
            ),
            indent=2,
        )
        + "\n"
    )
    rows, comparisons, budgets = [], [], []
    for row in pd.read_csv(SOURCE / "scores.csv").itertuples():
        dest = SOURCE / f"cell{row.cell}_rep{row.replicate}"
        status = json.loads((dest / "status.json").read_text())
        for name, expected in status["hashes"].items():
            assert digest(dest / name) == expected
        truth = pd.read_csv(dest / "truth.csv")
        ids = truth.id.tolist()
        target = truth[truth.family == 0].sort_values("tip").index.to_numpy()
        tip_for_vertex = {int(v): i for i, v in enumerate(target)}
        full, edges = search_components(ids, (dest / "hits.tsv").read_text())
        original, deleted, eligible = deletion_partitions(len(truth), edges, target)
        np.testing.assert_array_equal(full[:, None] == full, original[:, None] == original)
        independent = {int(v): traversal(len(truth), edges, int(v)) for v in target}
        for v in target:
            a, b = deleted[int(v)], independent[int(v)]
            np.testing.assert_array_equal(a[:, None] == a, b[:, None] == b)
        pairs = pd.read_parquet(dest / "target_pairs.parquet")
        i, j = np.triu_indices(32, 1)
        assert np.array_equal(pairs.tip_i, i) and np.array_equal(pairs.tip_j, j)
        initially = original[target[i]] == original[target[j]]
        np.testing.assert_array_equal(initially, pairs.retained)
        common_info = dict(
            cell=row.cell,
            replicate=row.replicate,
            beta=row.beta,
            mean_pw_distance=row.mean_pw_distance,
        )
        rows.append(
            dict(
                **common_info,
                eligible=len(eligible) > 0,
                candidates=len(eligible),
                random_disconnect_probability=len(eligible) / 32,
            )
        )
        for v in eligible:
            for r in target:
                common, lost_v, lost_r = matched_masks(original, deleted, target, v, int(r))
                survivors = [x for x in target if x not in (v, r)]
                assert len(survivors) == (31 if v == r else 30)
                # Reconstruct new disconnections pair by pair, independent of masks.
                for lost, removed in [(lost_v, v), (lost_r, int(r))]:
                    check = np.array(
                        [
                            a in survivors
                            and b in survivors
                            and original[a] == original[b]
                            and independent[removed][a] != independent[removed][b]
                            for a, b in zip(target[i], target[j], strict=True)
                        ]
                    )
                    np.testing.assert_array_equal(lost, check)
                n = int(common.sum())
                metadata = dict(
                    **common_info,
                    target_tip=tip_for_vertex[v],
                    random_tip=tip_for_vertex[int(r)],
                    common_pairs=n,
                )
                comparisons.append(
                    dict(
                        **metadata,
                        targeted_loss=lost_v.sum() / n,
                        random_loss=lost_r.sum() / n,
                        extra_loss=(lost_v.sum() - lost_r.sum()) / n,
                    )
                )
                for h in [0.1, 3.981071705534973, 100.0]:
                    response = 0.6 * (1 - np.exp(-np.log(2) * pairs.true_distance.to_numpy() / h))
                    values = response[common]
                    shifted = values - values[0]
                    square = (shifted - shifted.mean()) ** 2
                    total = float(square.mean())
                    losses = []
                    for label, lost in [("targeted", lost_v), ("random", lost_r)]:
                        amount = float(square[lost[common]].sum() / n)
                        remaining = float(square[~lost[common]].sum() / n)
                        assert np.isclose(amount + remaining, total, rtol=1e-12, atol=1e-16)
                        direct = ((values - values.mean()) ** 2)[lost[common]].sum() / n
                        assert np.isclose(amount, direct, rtol=1e-12, atol=1e-16)
                        losses.append(
                            dict(
                                arm=label,
                                V_lost=amount,
                                lost_share=amount / total if total > 0 else np.nan,
                                newly_separated_pairs=int(lost.sum()),
                                separation_sum=float(response[lost].sum()),
                            )
                        )
                    if v == r:
                        assert losses[0]["V_lost"] == losses[1]["V_lost"]
                    for loss in losses:
                        budgets.append(dict(**metadata, half_distance=h, V_common=total, **loss))
        if len(rows) % 50 == 0:
            print(
                f"{len(rows)}/{planned} checked; "
                f"eligible so far {sum(r['eligible'] for r in rows)}",
                flush=True,
            )
    families = pd.DataFrame(rows)
    families.to_csv(DEST / "eligibility.csv", index=False)
    keys = ["cell", "beta", "mean_pw_distance"]
    summary = (
        families.groupby(keys)
        .agg(
            families=("replicate", "size"),
            eligible_families=("eligible", "sum"),
            eligible_fraction=("eligible", "mean"),
            mean_candidates=("candidates", "mean"),
            random_disconnect_probability=("random_disconnect_probability", "mean"),
        )
        .reset_index()
    )
    if comparisons:
        frame = pd.DataFrame(comparisons)
        frame.to_parquet(DEST / "comparisons.parquet", index=False)
        per_family = (
            frame.groupby(keys + ["replicate"])[["targeted_loss", "random_loss", "extra_loss"]]
            .mean()
            .reset_index()
        )
        per_family.to_csv(DEST / "family_effects.csv", index=False)
        summary = summary.merge(
            per_family.groupby(keys)[["targeted_loss", "random_loss", "extra_loss"]]
            .mean()
            .reset_index(),
            on=keys,
            how="left",
        )
        budget = pd.DataFrame(budgets)
        budget.to_parquet(DEST / "budgets.parquet", index=False)
        group = keys + ["replicate", "half_distance", "arm"]
        per_budget = (
            budget.groupby(group)
            .agg(
                V_common=("V_common", "mean"),
                V_lost=("V_lost", "mean"),
                lost_share=("lost_share", "mean"),
                defined_shares=("lost_share", "count"),
                separation_sum=("separation_sum", "sum"),
                newly_separated_pairs=("newly_separated_pairs", "sum"),
            )
            .reset_index()
        )
        per_budget["mean_newly_separated_difference"] = (
            per_budget.separation_sum / per_budget.newly_separated_pairs.replace(0, np.nan)
        )
        per_budget.to_csv(DEST / "family_budgets.csv", index=False)
        per_budget.groupby(keys + ["half_distance", "arm"])[
            ["V_common", "V_lost", "lost_share", "mean_newly_separated_difference"]
        ].mean().reset_index().to_csv(DEST / "budget_summary.csv", index=False)
    summary.to_csv(DEST / "summary.csv", index=False)
    (DEST / "audit.json").write_text(
        json.dumps(
            dict(
                status="passed",
                families=planned,
                deletion_partitions=planned * 32,
                eligible_families=int(families.eligible.sum()),
                comparisons=len(comparisons),
                budget_records=len(budgets),
                output_hashes={
                    p.name: digest(p)
                    for p in DEST.iterdir()
                    if p.is_file() and p.name != "audit.json"
                },
            ),
            indent=2,
        )
        + "\n"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

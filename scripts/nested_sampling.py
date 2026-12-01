"""Prespecified nested thinning of saved sequence graphs."""

import json
import platform

import numpy as np
import pandas as pd
from matched_removal import ROOT, digest, traversal

from twilight_zone_explorer.grouping_paths import NESTED, SOURCE, design_counts
from twilight_zone_explorer.sampling import partition
from twilight_zone_explorer.sequence_grouping import search_components

DEST = NESTED
CATEGORIES = ["missing", "already_separated", "newly_separated", "retained"]


def main():
    cells, replicates, planned = design_counts()
    assert json.loads((SOURCE / "audit.json").read_text())["status"] == "passed"
    DEST.mkdir(exist_ok=False)
    files = [
        ROOT / "scripts/nested_sampling.py",
        ROOT / "scripts/matched_removal.py",
        ROOT / "src/twilight_zone_explorer/sampling.py",
        ROOT / "src/twilight_zone_explorer/sequence_grouping.py",
        ROOT / "docs/focal-family-grouping.md",
        SOURCE / "manifest.json",
        SOURCE / "audit.json",
        SOURCE / "scores.csv",
    ]
    (DEST / "manifest.json").write_text(
        json.dumps(
            dict(
                protocol="nested-sampling/v1",
                draws=20,
                sizes=[8, 16, 24, 32],
                seed="SeedSequence([20260915, cell, replicate, draw]); PCG64",
                python=platform.python_version(),
                numpy=np.__version__,
                pandas=pd.__version__,
                sources={str(p.relative_to(ROOT)): digest(p) for p in files},
            ),
            indent=2,
        )
    )
    records = []
    i, j = np.triu_indices(32, 1)
    for count, row in enumerate(pd.read_csv(SOURCE / "scores.csv").itertuples(), 1):
        folder = SOURCE / f"cell{row.cell}_rep{row.replicate}"
        status = json.loads((folder / "status.json").read_text())
        for name, expected in status["hashes"].items():
            assert digest(folder / name) == expected
        truth = pd.read_csv(folder / "truth.csv")
        target = truth[truth.family == 0].sort_values("tip").index.to_numpy()
        original, edges = search_components(truth.id.tolist(), (folder / "hits.tsv").read_text())
        edges = np.asarray(edges, dtype=int).reshape(-1, 2)
        pairs = pd.read_parquet(folder / "target_pairs.parquet")
        np.testing.assert_array_equal(pairs.tip_i, i)
        np.testing.assert_array_equal(pairs.tip_j, j)
        before = original[target[i]] == original[target[j]]
        np.testing.assert_array_equal(before, pairs.retained)
        responses = {}
        for h in [0.1, 3.981071705534973, 100.0]:
            response = 0.6 * (1 - np.exp(-np.log(2) * pairs.true_distance.to_numpy() / h))
            shifted = response - response[0]
            square = (shifted - shifted.mean()) ** 2
            responses[h] = (square, square.mean(), np.finfo(float).eps * max(abs(response)) ** 2)
        for draw in range(20):
            order = np.random.Generator(
                np.random.PCG64(
                    np.random.SeedSequence([20260915, int(row.cell), int(row.replicate), draw])
                )
            ).permutation(32)
            previous = np.zeros(496, dtype=bool)
            for size in [8, 16, 24, 32]:
                present = np.zeros(32, dtype=bool)
                present[order[:size]] = True
                sampled = present[i] & present[j]
                assert sampled.sum() == size * (size - 1) // 2
                keep = np.ones(len(truth), dtype=bool)
                keep[target[~present]] = False
                filtered = edges[keep[edges].all(axis=1)]
                groups = partition(len(truth), filtered)
                independent = traversal(len(truth), filtered)
                np.testing.assert_array_equal(
                    groups[:, None] == groups, independent[:, None] == independent
                )
                after = sampled & (groups[target[i]] == groups[target[j]])
                assert not np.any(after & ~before)
                assert not np.any(previous & ~after)
                previous = after
                masks = [~sampled, sampled & ~before, sampled & before & ~after, after]
                np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones(496))
                if size == 32:
                    np.testing.assert_array_equal(after, before)
                base = dict(
                    cell=row.cell,
                    replicate=row.replicate,
                    beta=row.beta,
                    mean_pw_distance=row.mean_pw_distance,
                    draw=draw,
                    size=size,
                    newly_separated_of_sampled=masks[2].sum() / sampled.sum(),
                )
                for h, (square, total, guard) in responses.items():
                    amounts = [square[m].sum() / 496 for m in masks]
                    assert np.isclose(sum(amounts), total, rtol=1e-12, atol=1e-16)
                    for category, mask, amount in zip(CATEGORIES, masks, amounts, strict=True):
                        records.append(
                            dict(
                                **base,
                                half_distance=h,
                                category=category,
                                pairs=int(mask.sum()),
                                pair_fraction=mask.mean(),
                                V_total=total,
                                V_contribution=amount,
                                variance_share=amount / total if total > guard else np.nan,
                            )
                        )
        if count % 50 == 0:
            print(f"{count}/{planned} families checked", flush=True)
    frame = pd.DataFrame(records)
    frame.to_parquet(DEST / "draws.parquet", index=False)
    keys = ["cell", "beta", "mean_pw_distance", "size", "half_distance", "category"]
    metrics = [
        "pair_fraction",
        "V_total",
        "V_contribution",
        "variance_share",
        "newly_separated_of_sampled",
    ]
    family = frame.groupby(keys + ["replicate"])[metrics].mean().reset_index()
    family.to_csv(DEST / "families.csv", index=False)
    family.groupby(keys)[metrics].mean().reset_index().to_csv(DEST / "summary.csv", index=False)
    (DEST / "audit.json").write_text(
        json.dumps(
            dict(
                status="passed",
                families=planned,
                nested_draws=planned * 20,
                checked_partitions=planned * 80,
                records=len(frame),
                output_hashes={
                    p.name: digest(p)
                    for p in DEST.iterdir()
                    if p.is_file() and p.name != "audit.json"
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Reuse old fit checkpoints only after exact focal-input and nested-partition checks.

Optional migration optimization, never required for a fresh focal-only replay.
Changed families are left for the ordinary fit runners to recompute.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.fit_identity import (
    family_input_hashes,
    fit_identity,
    require_fit_identity,
)
from twilight_zone_explorer.grouping_paths import BASE, ROOT, SOURCE
from twilight_zone_explorer.mixed_families import digest
from twilight_zone_explorer.sampling_recovery import nested_masks
from twilight_zone_explorer.sequence_grouping import search_components


def graph(folder):
    truth = pd.read_csv(folder / "truth.csv")
    target = truth[truth.family == 0].sort_values("tip").index.to_numpy()
    _, edges = search_components(truth.id.tolist(), (folder / "hits.tsv").read_text())
    return edges, target, len(truth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    previous = args.previous.resolve()
    identity = fit_identity(ROOT)
    assert json.loads((SOURCE / "audit.json").read_text())["status"] == "passed"
    # Cached fits must use exactly the current mathematical fitting implementation.
    for stage in ["sampling_recovery", "separate_group_recovery"]:
        old = json.loads((previous / stage / "manifest.json").read_text())
        require_fit_identity(old, identity)
        for name, checksum in old["sources"].items():
            if name.startswith("src/") and any(
                term in name
                for term in [
                    "inference.py",
                    "substitution.py",
                    "sampling_recovery.py",
                    "separate_group_recovery.py",
                    "sampling.py",
                ]
            ):
                assert digest(ROOT / name) == checksum, name
        (BASE / stage).mkdir(exist_ok=True)
    records = []
    for row in pd.read_csv(SOURCE / "scores.csv").itertuples():
        name = f"cell{row.cell}_rep{row.replicate}"
        old_folder = previous / "mixed_family_confirmation" / name
        new_folder = SOURCE / name
        old_pairs = pd.read_parquet(old_folder / "target_pairs.parquet")
        new_pairs = pd.read_parquet(new_folder / "target_pairs.parquet")
        # Includes true distances, identities, noise and full-family retained masks.
        equivalent = old_pairs.equals(new_pairs)
        checked = 0
        if equivalent:
            old_edges, old_target, old_n = graph(old_folder)
            new_edges, new_target, new_n = graph(new_folder)
            for draw in range(20):
                order = np.random.Generator(
                    np.random.PCG64(
                        np.random.SeedSequence([20260915, row.cell, row.replicate, draw])
                    )
                ).permutation(32)
                old_masks = nested_masks(old_edges, old_target, order, n_vertices=old_n)
                new_masks = nested_masks(new_edges, new_target, order, n_vertices=new_n)
                for old, new in zip(old_masks, new_masks, strict=True):
                    checked += 1
                    if not (np.array_equal(old[1], new[1]) and np.array_equal(old[2], new[2])):
                        equivalent = False
        entry = dict(
            cell=row.cell,
            replicate=row.replicate,
            equivalent=equivalent,
            checked_nested_partitions=checked,
            old_pair_sha256=digest(old_folder / "target_pairs.parquet"),
            new_pair_sha256=digest(new_folder / "target_pairs.parquet"),
            old_hits_sha256=digest(old_folder / "hits.tsv"),
            new_hits_sha256=digest(new_folder / "hits.tsv"),
        )
        if equivalent:
            for stage in ["sampling_recovery", "separate_group_recovery"]:
                source = previous / stage / f"{name}.parquet"
                stamp = json.loads(source.with_suffix(".json").read_text())
                assert digest(source) == stamp["sha256"]
                dest = BASE / stage / source.name
                assert not dest.exists(), dest
                shutil.copy2(source, dest)
                stamp["reuse"] = dict(
                    fit_identity=identity,
                    input_hashes=family_input_hashes(new_folder),
                    source=str(source.relative_to(ROOT)),
                    justification=(
                        "Exact pair data and all 80 nested pair partitions "
                        "match focal-only searches"
                    ),
                )
                dest.with_suffix(".json").write_text(json.dumps(stamp, indent=2) + "\n")
                entry[stage + "_sha256"] = stamp["sha256"]
        records.append(entry)
    audit = dict(
        script_sha256=digest(Path(__file__)),
        families=len(records),
        reusable=sum(r["equivalent"] for r in records),
        records=records,
    )
    (BASE / "fit-reuse-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Proved fit-input equivalence for {audit['reusable']}/{len(records)} families.")


if __name__ == "__main__":
    main()

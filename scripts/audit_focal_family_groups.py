"""Reconstruct focal-family partitions from saved pair masks; preserve search provenance."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.grouping_paths import BASE, SOURCE, design_counts


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    _, _, planned = design_counts()
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    if manifest.get("protocol") == "focal-family-grouping/v1":
        assert manifest["proteins_per_search"] == 32
        assert json.loads((SOURCE / "audit.json").read_text())["status"] == "passed"
    scores_path = SOURCE / "scores.csv"
    scores = pd.read_csv(scores_path)
    assert len(scores) == planned
    rows, inputs = [], {str(scores_path): digest(scores_path)}
    i, j = np.triu_indices(32, 1)
    for row in scores.itertuples():
        path = SOURCE / f"cell{row.cell}_rep{row.replicate}" / "target_pairs.parquet"
        pairs = pd.read_parquet(path)
        inputs[str(path)] = digest(path)
        np.testing.assert_array_equal(pairs.tip_i, i)
        np.testing.assert_array_equal(pairs.tip_j, j)
        retained = pairs.retained.to_numpy(bool)
        parent = list(range(32))

        def root(tip, parent=parent):
            while parent[tip] != tip:
                tip = parent[tip]
            return tip

        for a, b in zip(i[retained], j[retained], strict=True):
            parent[root(b)] = root(a)
        labels = np.array([root(tip) for tip in range(32)])
        np.testing.assert_array_equal(labels[i] == labels[j], retained)
        np.testing.assert_allclose(retained.mean(), row.target_pair_retention)
        assert len(set(labels)) == row.target_fragment_count
        for group in sorted(set(labels), key=lambda label: np.flatnonzero(labels == label)[0]):
            tips = np.flatnonzero(labels == group)
            rows.append(
                dict(
                    cell=row.cell,
                    replicate=row.replicate,
                    beta=row.beta,
                    mean_pw_distance=row.mean_pw_distance,
                    group_id=sum(1 << int(tip) for tip in tips),
                    proteins=len(tips),
                    within_group_pairs=len(tips) * (len(tips) - 1) // 2,
                )
            )
    out = BASE / "focal_family_partitions"
    out.mkdir(exist_ok=True)
    table = out / "groups.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    (out / "audit.json").write_text(
        json.dumps(
            dict(
                status="passed",
                focal_families=planned,
                groups=len(rows),
                proteins_per_search=32,
                analysis_unit="one 32-protein focal family",
                search_scope="single focal family",
                note=(
                    "Partitions reconstructed from saved co-grouping masks; "
                    "focal-only searches audited separately."
                ),
                script_sha256=digest(Path(__file__)),
                inputs=inputs,
                output_sha256=digest(table),
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Verified {planned} within-family partitions ({len(rows)} groups).")


if __name__ == "__main__":
    main()

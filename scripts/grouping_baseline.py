"""Measure diversity retained by known-alignment grouping; no new simulated families."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.grouping import VERSION, identity_components, retention_budget

DEST = Path("results/grouping_baseline")
THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
SOURCES = [
    ("core", 0.0),
    ("minus1p9", -1.9),
    ("minus1p5", -1.5),
    ("minus0p75", -0.75),
    ("plus2", 2.0),
    ("plus10", 10.0),
]


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    summaries, group_rows, partitions, inputs = [], [], [], []
    checked = 0
    i, j = np.triu_indices(32, 1)
    for source, beta in SOURCES:
        root = (
            Path("results/dense_core")
            if source == "core"
            else Path("results/dense_topology") / source
        )
        paths = [root / "pairs.parquet", root / "budgets.parquet"]
        for path in paths:
            inputs.append(
                {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            )
        pairs, budgets = (pd.read_parquet(path) for path in paths)
        rows = []
        by_parent = {
            parent: b.sort_values("half_index") for parent, b in budgets.groupby("parent_id")
        }
        for parent, p in pairs.groupby("parent_id", sort=True):
            np.testing.assert_array_equal(p.tip_i, i)
            np.testing.assert_array_equal(p.tip_j, j)
            d, q, noise = (
                p[c].to_numpy() for c in ["true_distance", "observed_identity", "standard_noise"]
            )
            b = by_parent[parent]
            assert hashlib.sha256(q.tobytes()).hexdigest() == b.identity_hash.iloc[0]
            masks = []
            for threshold in THRESHOLDS:
                labels = identity_components(q, 32, threshold)
                retained = labels[i] == labels[j]
                masks.append(retained)
                group_rows.append(
                    dict(
                        source=source,
                        beta=beta,
                        parent_id=parent,
                        depth_index=int(b.depth_index.iloc[0]),
                        mean_pw_distance=b.mean_pw_distance.iloc[0],
                        threshold=threshold,
                        group_count=len(set(labels)),
                        pair_retention=float(retained.mean()),
                        direct_edge_fraction=float((q >= threshold).mean()),
                        indirect_pair_fraction=float((retained & (q < threshold)).mean()),
                        anchor_recall=float((labels == labels[0]).mean()),
                    )
                )
                partitions.append(
                    dict(
                        source=source,
                        parent_id=parent,
                        threshold=threshold,
                        labels=json.dumps(labels.tolist()),
                    )
                )
            for previous, current in zip(masks, masks[1:], strict=False):
                assert np.all(~current | previous)
            for row in b.itertuples():
                clean = 0.6 * (1 - np.exp(-row.k * d))
                observed = np.clip(clean + 0.02 * noise, 0, 1)
                assert hashlib.sha256(observed.tobytes()).hexdigest() == row.response_hash
                checked += 1
                previous_share = 1.0
                for threshold, retained in zip(THRESHOLDS, masks, strict=True):
                    values = retention_budget(clean, retained)
                    np.testing.assert_allclose(
                        values["V_all"], row.identity__observed__V_total, atol=1e-16
                    )
                    np.testing.assert_allclose(
                        values["V_all"], values["V_retained"] + values["V_lost"], atol=1e-16
                    )
                    share = values["retained_variance_share"]
                    if np.isfinite(share):
                        assert share <= previous_share + 1e-12
                        previous_share = share
                    record = dict(
                        source=source,
                        beta=beta,
                        parent_id=parent,
                        cell_id=row.cell_id,
                        depth_index=row.depth_index,
                        half_index=row.half_index,
                        mean_pw_distance=row.mean_pw_distance,
                        half_distance=row.half_distance,
                        threshold=threshold,
                        **values,
                    )
                    record["observed_mean_separation_all"] = float(observed.mean())
                    record["observed_mean_separation_retained"] = (
                        float(observed[retained].mean()) if retained.any() else np.nan
                    )
                    for band, mask in [
                        ("daylight", q > 0.35),
                        ("twilight", (q >= 0.2) & (q <= 0.35)),
                        ("midnight", q < 0.2),
                    ]:
                        record[band + "_pairs_all"] = int(mask.sum())
                        record[band + "_pairs_retained"] = int((mask & retained).sum())
                    rows.append(record)
        frame = pd.DataFrame(rows)
        frame.to_parquet(DEST / f"budgets_{source}.parquet", index=False)
        keys = [
            "source",
            "beta",
            "cell_id",
            "depth_index",
            "half_index",
            "mean_pw_distance",
            "half_distance",
            "threshold",
        ]
        numeric = [c for c in frame.select_dtypes("number") if c not in keys + ["parent_id"]]
        summary = frame.groupby(keys)[numeric].mean().reset_index()
        summary["n_families"] = 50
        summary["n_defined_share"] = frame.groupby(keys).retained_variance_share.count().to_numpy()
        summaries.append(summary)
        print(f"Completed {source}: {len(rows)} retention budgets", flush=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(DEST / "summary.csv", index=False)
    groups = pd.DataFrame(group_rows)
    groups.to_parquet(DEST / "grouping.parquet", index=False)
    pd.DataFrame(partitions).to_parquet(DEST / "partitions.parquet", index=False)
    gs = (
        groups.groupby(["source", "beta", "depth_index", "mean_pw_distance", "threshold"])
        .mean(numeric_only=True)
        .reset_index()
    )
    gs.to_csv(DEST / "grouping_summary.csv", index=False)
    meta = dict(
        version=VERSION,
        baseline="known-alignment identity connected components",
        new_simulations=0,
        background_families=False,
        false_join_performance="not assessed",
        verified_response_hashes=checked,
        independent_parents=len(groups) // len(THRESHOLDS),
        partitions=len(groups),
        retention_budgets=len(summary) * 50,
        thresholds=THRESHOLDS,
        inputs=inputs,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        grouping_sha256=hashlib.sha256(
            Path("src/twilight_zone_explorer/grouping.py").read_bytes()
        ).hexdigest(),
    )
    (DEST / "validation.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()

"""Summarize saved pair distances and export the comparisons used in Figure 5."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/distance_spread"
SOURCES = {
    -1.9: "dense_topology/minus1p9",
    -1.5: "dense_topology/minus1p5",
    -0.75: "dense_topology/minus0p75",
    0: "dense_core",
    2: "dense_topology/plus2",
    10: "dense_topology/plus10",
}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], {}
    selected_depths = [0, 8, 11, 15]
    pair_records = []
    for beta, directory in SOURCES.items():
        base = ROOT / "results" / directory
        pairs = pd.read_parquet(
            base / "pairs.parquet", columns=["parent_id", "tip_i", "tip_j", "true_distance"]
        )
        meta = pd.read_parquet(
            base / "fits.parquet", columns=["parent_id", "depth_index", "mean_pw_distance"]
        ).drop_duplicates()
        assert len(meta) == 800 and meta.parent_id.is_unique
        meta = meta.set_index("parent_id")
        for parent, group in pairs.groupby("parent_id"):
            d = group.true_distance.to_numpy()
            assert len(d) == 496 and np.isfinite(d).all() and (d >= 0).all()
            depth = int(meta.loc[parent, "depth_index"])
            if depth in selected_depths:
                pair_records.append(group.assign(beta=beta, depth_index=depth))
            mean = d.mean()
            np.testing.assert_allclose(mean, meta.loc[parent, "mean_pw_distance"], rtol=1e-6)
            p10, p90 = np.quantile(d, [0.1, 0.9], method="linear")
            rows.append(
                dict(
                    beta=beta,
                    family=f"{directory}:{parent}",
                    parent_id=parent,
                    depth_index=int(meta.loc[parent, "depth_index"]),
                    mean_distance=mean,
                    pair_count=len(d),
                    sd_distance=d.std(ddof=0),
                    p10=p10,
                    p90=p90,
                    cv=d.std(ddof=0) / mean,
                    central80_relative=(p90 - p10) / mean,
                )
            )
        for name in ["pairs.parquet", "fits.parquet"]:
            path = base / name
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = pd.DataFrame(rows)
    assert len(data) == 4800 and data.family.is_unique
    assert (data.groupby(["beta", "depth_index"]).size() == 50).all()
    data.to_csv(DEST / "families.csv", index=False)
    summary = []
    for beta, group in data.groupby("beta"):
        for metric in ["cv", "central80_relative"]:
            q = group[metric].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
            summary.append(
                dict(
                    beta=beta,
                    metric=metric,
                    families=len(group),
                    mean=group[metric].mean(),
                    p10=q.loc[0.1],
                    p25=q.loc[0.25],
                    median=q.loc[0.5],
                    p75=q.loc[0.75],
                    p90=q.loc[0.9],
                )
            )
    pd.DataFrame(summary).to_csv(DEST / "summary.csv", index=False)
    data.groupby(["beta", "depth_index"])[["cv", "central80_relative"]].median().to_csv(
        DEST / "depth_medians.csv"
    )
    (DEST / "provenance.json").write_text(
        json.dumps(
            dict(
                source_sha256=hashes,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                metrics={
                    "cv": "Population SD (ddof=0) / mean of all 496 true pair distances",
                    "central80_relative": "(P90 - P10) / mean; NumPy linear quantiles",
                },
                families=4800,
                families_per_beta=800,
                families_per_beta_depth=50,
                note=(
                    "Each saved parent counted once; no repetition across structural timings. "
                    "Descriptive distributions, no pair-level significance tests."
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    plotted_pairs = pd.concat(pair_records, ignore_index=True)
    plotted_pairs.to_parquet(DEST / "plotted_pair_distances.parquet", index=False)
    shown = data[data.depth_index.isin(selected_depths)]
    shown.to_csv(DEST / "plotted_families.csv", index=False)
    print(pd.DataFrame(summary)[["beta", "metric", "median"]].to_string(index=False))


if __name__ == "__main__":
    main()

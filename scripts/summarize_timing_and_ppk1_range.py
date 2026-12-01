"""Re-tabulate saved subsampling fits and PPK1 distances without simulations or refitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.sampling_recovery import HALF_DISTANCES, SIZES

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["initial_success", "whole_success"]
RECOVERY = ["initial_rate_recovery_pct", "whole_curve_recovery_pct"]
PAIR_KEYS = ["protein_a", "protein_b"]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def timing_summary(raw, design, replicates=50, draws=20):
    """Average draws, then families within cells, then equally weighted design cells."""
    design = design[["cell", "beta", "mean_pw_distance"]].drop_duplicates()
    if (
        design.empty
        or design.cell.duplicated().any()
        or design.duplicated(["beta", "mean_pw_distance"]).any()
    ):
        raise ValueError("Expected one design cell per beta-by-distance condition")
    selected = raw.loc[raw.stage.eq("sampled") & raw.predictor.eq("inferred")].copy()
    keys = ["cell", "replicate", "half_distance", "size"]
    if selected.duplicated([*keys, "draw"]).any():
        raise ValueError("Duplicate family/timing/size/draw record")
    if not selected[TARGETS].isin([0, 1]).all().all():
        raise ValueError("Recovery flags must be nonmissing zero/one values, including failed fits")
    actual_design = selected[["cell", "beta", "mean_pw_distance"]].drop_duplicates()
    pd.testing.assert_frame_equal(
        actual_design.sort_values("cell").reset_index(drop=True),
        design.sort_values("cell").reset_index(drop=True),
        check_dtype=False,
    )
    expected = pd.MultiIndex.from_product(
        [design.cell, range(replicates), HALF_DISTANCES, SIZES], names=keys
    )
    groups = selected.groupby(keys, observed=True)
    counts = groups.size()
    if len(counts.index.difference(expected)) or len(expected.difference(counts.index)):
        raise ValueError("Incomplete family/timing/size grid; do not drop unsuccessful fits")
    if not np.array_equal(
        counts.to_numpy(), np.where(counts.index.get_level_values("size") == 32, 1, draws)
    ):
        raise ValueError("Expected every nested draw, with one reused full-family fit at size 32")
    valid_draw = np.where(
        selected["size"].eq(32), selected.draw.eq(-1), selected.draw.isin(range(draws))
    )
    if not valid_draw.all():
        raise ValueError("Unexpected nested draw identifiers")
    families = groups[TARGETS].mean().reset_index()
    conditions = families.groupby(["cell", "half_distance", "size"])[TARGETS].mean()
    summary = conditions.groupby(["half_distance", "size"])[TARGETS].mean().mul(100)
    summary.columns = RECOVERY
    losses = summary.xs(32, level="size") - summary.xs(8, level="size")
    losses.columns = ["initial_rate_loss_pp", "whole_curve_loss_pp"]
    summary = summary.reset_index().assign(
        conditions=len(design), families=len(design) * replicates
    )
    return summary, losses.reset_index()


def distance_summary(distances, scores, benchmark, expected_proteins=1519):
    """Describe all unique pairs; interpolate only inside the saved benchmark grid."""
    for name, frame in [("distances", distances), ("scores", scores)]:
        if frame[PAIR_KEYS].isna().any().any() or frame.duplicated(PAIR_KEYS).any():
            raise ValueError(f"Missing or duplicate pair identifiers in {name}")
        if not frame.protein_a.lt(frame.protein_b).all():
            raise ValueError(f"Expected canonical nonself pairs in {name}")
    ids = set(distances.protein_a) | set(distances.protein_b)
    if len(ids) != expected_proteins or len(distances) != len(ids) * (len(ids) - 1) // 2:
        raise ValueError("Expected complete tree-distance matrix for the specified protein cohort")
    pairs = distances.merge(
        scores, on=PAIR_KEYS, how="outer", validate="one_to_one", indicator=True
    )
    if not pairs["_merge"].eq("both").all():
        raise ValueError("Score and tree-distance pair sets differ")
    x = pairs.distance.to_numpy()
    y = pairs.symmetric_full_length_tm.to_numpy()
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Tree distances must be finite and nonnegative")
    if not np.isfinite(y).all() or not ((y >= 0) & (y <= 1)).all():
        raise ValueError("TM-scores must be finite and between zero and one")
    bx, by = benchmark.distance.to_numpy(), benchmark.score.to_numpy()
    if len(bx) < 2 or not np.isfinite(bx).all() or not (np.diff(bx) > 0).all():
        raise ValueError("Expected an increasing benchmark distance grid")
    q95 = float(np.quantile(x, 0.95, method="linear"))
    if not bx[0] <= q95 <= bx[-1] or not np.isfinite(by).all():
        raise ValueError(
            "The saved benchmark must support the 95th percentile without extrapolation"
        )
    minimum = int(np.argmin(y))
    curve_minimum = int(np.argmin(by))
    return pd.DataFrame(
        [
            dict(
                proteins=len(ids),
                unique_pairs=len(pairs),
                distance_min=float(x.min()),
                distance_p95=q95,
                distance_max=float(x.max()),
                observed_tm_min=float(y[minimum]),
                observed_tm_min_distance=float(x[minimum]),
                observed_tm_at_max_distance_min=float(y[x == x.max()].min()),
                observed_tm_upper_5pct_min=float(y[x >= q95].min()),
                benchmark_tm_at_p95=float(np.interp(q95, bx, by)),
                benchmark_tm_min=float(by[curve_minimum]),
                benchmark_tm_min_distance=float(bx[curve_minimum]),
                benchmark_last_distance=float(bx[-1]),
                benchmark_last_tm=float(by[-1]),
            )
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/summary_stats")
    args = parser.parse_args()
    inputs = {}

    def record(path, expected=None):
        path = ROOT / path
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Input checksum differs: {path}")
        inputs[str(path.relative_to(ROOT))] = actual
        return path

    selection = json.loads(record("publication/grouping-dataset.json").read_text())
    base = Path(selection["results_directory"])
    source = base / "focal_family_grouping/manifest.json"
    manifest = json.loads(record(source).read_text())
    axes = manifest["config"]["tree_axes"]
    replicates = manifest["config"]["runtime"]["replicates"]
    if len(axes["beta"]) != 3 or len(axes["mean_pw_distance"]) != 6 or replicates != 50:
        raise ValueError("This re-tabulation requires the 18-condition, 900-family study")
    folder = base / "sampling_recovery"
    audit = json.loads(record(folder / "audit.json").read_text())
    if not audit["complete"] or audit["status"] != "passed" or audit["families"] != 900:
        raise ValueError("Restore the completed, audited 900-family sampling checkpoints")
    entries = audit["families_audited"]
    if len(entries) != 900 or len({(r["cell"], r["replicate"]) for r in entries}) != 900:
        raise ValueError("Expected 900 distinct audited fit checkpoints")
    columns = [
        "cell",
        "replicate",
        "beta",
        "mean_pw_distance",
        "half_distance",
        "size",
        "draw",
        "stage",
        "predictor",
        *TARGETS,
    ]
    frames = []
    for row in entries:
        path = record(folder / f"cell{row['cell']}_rep{row['replicate']}.parquet", row["sha256"])
        frames.append(pd.read_parquet(path, columns=columns))
    raw = pd.concat(frames, ignore_index=True)
    design = raw[["cell", "beta", "mean_pw_distance"]].drop_duplicates()
    expected_conditions = sorted((b, d) for b in axes["beta"] for d in axes["mean_pw_distance"])
    if len(design) != 18:
        raise ValueError("Fit checkpoints do not cover the selected beta-by-distance design")
    # Saved CSV-derived condition labels can differ by one float rounding unit from JSON.
    np.testing.assert_allclose(
        design.sort_values(["beta", "mean_pw_distance"])[["beta", "mean_pw_distance"]],
        expected_conditions,
        rtol=1e-14,
        atol=0,
    )
    recovery, losses = timing_summary(raw, design, replicates=replicates)
    # Confirm equal averaging over h reconstructs the published SUBSAMPLING means.
    published = pd.read_csv(
        record("reports/publication-assets/tables/sampling-recovery-summary.csv")
    )
    for flag, column in zip(TARGETS, RECOVERY, strict=True):
        reference = (
            published.loc[
                published.stage.eq("sampled")
                & published.predictor.eq("inferred")
                & published.metric.eq(flag)
            ]
            .set_index("size")["mean"]
            .sort_index()
        )
        averaged = recovery.groupby("size")[column].mean().div(100)
        np.testing.assert_allclose(averaged, reference, rtol=0, atol=1e-12)

    provenance = json.loads(record("results/ppk1_empirical_sampling/provenance.json").read_text())
    frames = []
    for relative in [
        "results/ppk1_all_pairs_preflight/tree_distances.parquet",
        "results/ppk1_all_pairs/scores.parquet",
    ]:
        frames.append(pd.read_parquet(record(relative, provenance["sha256"][relative])))
    frozen = json.loads(record("publication/input-manifest.json").read_text())
    benchmark_path = "results/ppk1_empirical_sampling/benchmark_curve.csv"
    expected_hash = next(row["sha256"] for row in frozen["files"] if row["path"] == benchmark_path)
    benchmark = pd.read_csv(record(benchmark_path, expected_hash))
    distances = distance_summary(*frames, benchmark)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("subsampling_recovery_by_h", recovery),
        ("subsampling_loss_by_h", losses),
        ("ppk1_distance_range", distances),
    ]:
        frame.to_csv(output / f"{name}.csv", index=False)
        print(f"\n{name}\n{frame.to_string(index=False)}")
    (output / "provenance.json").write_text(
        json.dumps(
            dict(
                inputs_sha256=inputs,
                script_sha256=digest(Path(__file__)),
                sampling=(
                    "Sequence-estimated distances, all sampled pairs; average draws within "
                    "families, families within conditions, then 18 conditions equally. "
                    "Retain failed fits. Loss is recovery at 32 minus recovery at 8, "
                    "in percentage points."
                ),
                ppk1=(
                    "All 1,152,921 canonical pairs. Distance quantile uses linear interpolation "
                    "of order statistics; benchmark score at p95 uses linear interpolation "
                    "between saved grid points, without refitting or extrapolation."
                ),
                interpretation=(
                    "Raw pair minima and the smoothed benchmark are distinct. The saved "
                    "benchmark grid stops short of the maximum distance. High scores over "
                    "this finite range do not identify or bound h without assumptions about "
                    "total decline and the curve model."
                ),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

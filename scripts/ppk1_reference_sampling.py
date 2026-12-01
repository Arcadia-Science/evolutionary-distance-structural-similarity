"""Reproduce PPK1 reference observations and measure nested subsampling effects."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arcadia_plot_style import BARK, apply, finish
from audit_ppk1_inputs import PREFIX, accession, audit, table
from Bio import Phylo

from twilight_zone_explorer.viz.style import save_figure

ROOT = Path(__file__).resolve().parents[1]
BLUE = "#5088C5"
PURPLE = "#7A77AB"
ORANGE = "#F28360"


def local_curve(x, y, grid, bandwidth, minimum=3):
    """Fixed-bandwidth local linear fit, with unsupported estimates left missing."""
    x, y, grid = np.asarray(x), np.asarray(y), np.asarray(grid)
    delta = x[None, :] - grid[:, None]
    distance = np.abs(delta) / bandwidth
    weights = np.maximum(1 - distance**3, 0) ** 3
    local = weights > 0
    s0 = weights.sum(axis=1)
    s1 = (weights * delta).sum(axis=1)
    s2 = (weights * delta**2).sum(axis=1)
    t0 = (weights * y).sum(axis=1)
    t1 = (weights * delta * y).sum(axis=1)
    determinant = s0 * s2 - s1**2
    valid = (
        (local.sum(axis=1) >= minimum)
        & (local & (delta < 0)).any(axis=1)
        & (local & (delta > 0)).any(axis=1)
        & (determinant > 1e-12 * np.maximum(s0 * s2, 1e-30))
    )
    result = np.full(len(grid), np.nan)
    result[valid] = (s2[valid] * t0[valid] - s1[valid] * t1[valid]) / determinant[valid]
    return result


def reference_table(source, manifest):
    reference, outgroup = manifest["reference_accession"], manifest["outgroup_accession"]
    tree = Phylo.read(source / f"{PREFIX}.tre", "newick")
    metadata = table(source / "all-filtered-ppk1-accessions.tsv", "Entry")
    scores = {}
    for kind, column in [("sequence", 2), ("structure", 4)]:
        with (source / f"{reference}_CAP_ppk1_{kind}s_search.m8").open() as handle:
            scores[kind] = {
                accession(row[1]): float(row[column]) for row in csv.reader(handle, delimiter="\t")
            }
    rows = []
    for tip in sorted(tree.get_terminals(), key=lambda node: node.name):
        if tip.name != outgroup:
            rows.append(
                dict(
                    accession=tip.name,
                    is_reference=tip.name == reference,
                    distance=tree.distance(reference, tip),
                    sequence_identity=scores["sequence"][tip.name],
                    structural_similarity=scores["structure"][tip.name],
                    organism=metadata[tip.name]["Organism"],
                )
            )
    return pd.DataFrame(rows)


def quantiles(frame, keys, metrics):
    rows = []
    for group, values in frame.groupby(keys):
        for metric in metrics:
            finite = values[metric].dropna()
            rows.append(
                dict(
                    **dict(zip(keys, group, strict=True)),
                    metric=metric,
                    eligible_draws=len(finite),
                    total_draws=len(values),
                    q05=finite.quantile(0.05),
                    median=finite.median(),
                    q95=finite.quantile(0.95),
                )
            )
    return pd.DataFrame(rows)


def sampling(frame, config):
    x = frame.distance.to_numpy()
    y = frame.structural_similarity.to_numpy()
    sizes = config["sample_sizes_excluding_fixed_reference"]
    if max(sizes) != len(frame) or min(sizes) < 3:
        raise ValueError("Sampling ladder must include this full cohort and at least three targets")
    edges = np.linspace(x.min(), x.max(), config["distance_bins"] + 1)
    full_bins = np.histogram(x, edges)[0] > 0
    boundaries = np.linspace(x.min(), x.max(), config["grid_points"] + 1)
    grid = (boundaries[:-1] + boundaries[1:]) / 2
    rng = np.random.default_rng(config["seed"])
    orderings = [rng.permutation(len(frame)) for _ in range(config["repeats"])]
    membership = []
    for draw, ordering in enumerate(orderings):
        for rank, index in enumerate(ordering):
            membership.append(dict(draw=draw, rank=rank, accession=frame.accession.iloc[index]))
    rows, curves, baselines = [], {}, {}
    for fraction in config["bandwidth_fractions_of_full_distance_range"]:
        bandwidth = fraction * np.ptp(x)
        baseline = local_curve(x, y, grid, bandwidth, config["minimum_local_points"])
        baselines[fraction] = baseline
        domain = np.isfinite(baseline)
        for n in sizes:
            n_draws = 1 if n == len(frame) else config["repeats"]
            predictions = []
            for draw in range(n_draws):
                indices = orderings[draw][:n]
                predicted = local_curve(
                    x[indices], y[indices], grid, bandwidth, config["minimum_local_points"]
                )
                predictions.append(predicted)
                support = domain & np.isfinite(predicted)
                error = predicted[support] - baseline[support]
                rows.append(
                    dict(
                        bandwidth_fraction=fraction,
                        n_targets=n,
                        n_proteins_including_reference=n + 1,
                        draw=draw,
                        supported_grid_fraction=support.sum() / domain.sum(),
                        occupied_bin_fraction=(np.histogram(x[indices], edges)[0] > 0).sum()
                        / full_bins.sum(),
                        sampled_distance_span_fraction=np.ptp(x[indices]) / np.ptp(x),
                        supported_curve_rmse=np.sqrt(np.mean(error**2)) if len(error) else np.nan,
                        supported_curve_signed_error=np.mean(error) if len(error) else np.nan,
                        supported_estimates_outside_unit_interval_fraction=(
                            np.mean((predicted[support] < 0) | (predicted[support] > 1))
                            if len(error)
                            else np.nan
                        ),
                    )
                )
            curves[fraction, n] = np.array(predictions)
    bins = frame.assign(bin=np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2))
    binned = bins.groupby("bin").agg(
        n=("distance", "size"),
        mean_distance=("distance", "mean"),
        mean_sequence_identity=("sequence_identity", "mean"),
        mean_structural_similarity=("structural_similarity", "mean"),
        min_structure=("structural_similarity", "min"),
        max_structure=("structural_similarity", "max"),
    )
    binned["distance_left"] = edges[binned.index]
    binned["distance_right"] = edges[binned.index + 1]
    return pd.DataFrame(rows), grid, baselines, curves, binned, pd.DataFrame(membership)


def figures(published, config, grid, baselines, curves, summary, binned, membership, output):
    apply()
    cohort = published[~published.is_reference].reset_index(drop=True)
    fraction = config["primary_bandwidth_fraction"]
    bandwidth = fraction * np.ptp(cohort.distance)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    for ax, field, title in zip(
        axes,
        ["sequence_identity", "structural_similarity"],
        ["Sequence similarity", "Structural similarity"],
        strict=True,
    ):
        ax.scatter(cohort.distance, cohort[field], s=9, color=BARK, alpha=0.35)
        ref = published[published.is_reference]
        ax.scatter(
            ref.distance,
            ref[field],
            s=45,
            marker="*",
            color=ORANGE,
            label="Reference self-comparison (not fitted)",
        )
        ax.plot(
            grid,
            local_curve(cohort.distance, cohort[field], grid, bandwidth),
            color=BLUE,
            lw=2,
            label="Full-data local curve",
        )
        ax.scatter(
            binned.mean_distance,
            binned[f"mean_{field}"],
            s=24,
            marker="s",
            facecolor="none",
            edgecolor="black",
            label="Equal-width bin means",
        )
        ax.set(
            xlabel="Distance to Accumulibacter PPK1 (substitutions/site)",
            ylabel="Sequence identity" if field == "sequence_identity" else "Foldseek alntmscore",
            title=title,
        )
    axes[0].legend(fontsize=8, loc="upper right")
    finish(fig)
    save_figure(fig, output / "reference_reproduction.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.13, top=0.88, hspace=0.58, wspace=0.32)
    fixed = membership[membership.draw == config["display_draw"]].sort_values("rank")
    for ax, n in zip(axes[0], [152, 32, 8], strict=True):
        ax.scatter(cohort.distance, cohort.structural_similarity, s=4, color=BARK, alpha=0.14)
        for curve in curves[fraction, n]:
            ax.plot(grid, curve, color=PURPLE, alpha=0.08, lw=0.8)
            for limit, marker, outside in [(1.005, "^", curve > 1.005), (0.83, "v", curve < 0.83)]:
                ax.scatter(
                    grid[outside],
                    np.full(outside.sum(), limit),
                    marker=marker,
                    s=14,
                    color=PURPLE,
                    alpha=0.5,
                    clip_on=False,
                )
        ax.plot(grid, baselines[fraction], color=BLUE, lw=2, label="Full-data curve")
        chosen = cohort[cohort.accession.isin(fixed.head(n).accession)]
        ax.scatter(
            chosen.distance,
            chosen.structural_similarity,
            s=14,
            color=ORANGE,
            label="One fixed draw (draw 0)",
            zorder=4,
        )
        ax.set(
            xlim=(0, 3.35),
            ylim=(0.83, 1.005),
            title=f"{n} targets + fixed reference",
            xlabel="Distance to reference",
            ylabel="Foldseek alntmscore",
        )
    axes[0, 0].legend(fontsize=8, loc="lower left")
    axes[0, 1].text(
        0.04,
        0.08,
        "Purple: 100 random subsets\nGaps: insufficient local coverage",
        transform=axes[0, 1].transAxes,
        fontsize=8,
    )
    for ax, metric, ylabel in zip(
        axes[1],
        ["supported_curve_rmse", "supported_grid_fraction", "occupied_bin_fraction"],
        [
            "Curve RMSE where supported",
            "Reference curve domain supported (%)",
            "Occupied reference distance bins (%)",
        ],
        strict=True,
    ):
        values = summary[(summary.bandwidth_fraction == fraction) & (summary.metric == metric)]
        values = values.sort_values("n_targets")
        factor = 1 if metric == "supported_curve_rmse" else 100
        ax.fill_between(
            values.n_targets, factor * values.q05, factor * values.q95, color=PURPLE, alpha=0.2
        )
        ax.plot(values.n_targets, factor * values["median"], color=PURPLE, marker="o", ms=4)
        ax.set(xscale="log", xlabel="Sampled targets (reference always retained)", ylabel=ylabel)
        ax.set_xticks([8, 32, 152, 759, 1518], ["8", "32", "152", "759", "1,518"])
        if factor == 100:
            ax.set_ylim(0, 105)
    fig.text(
        0.5,
        0.025,
        "Bands: 5th–95th percentiles across subsets, not confidence intervals. "
        "Curve agreement is relative to this observed cohort.\n"
        "Triangles mark off-scale fitted values; these remain included in RMSE.",
        ha="center",
        fontsize=9,
    )
    finish(fig)
    save_figure(fig, output / "reference_subsampling.png", dpi=160)
    plt.close(fig)


def smoothing_figure(published, config, grid, baselines, summary, output):
    """Show how smoothing scale changes both the baseline and sampling diagnostic."""
    apply()
    cohort = published[~published.is_reference]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    axes[0].scatter(cohort.distance, cohort.structural_similarity, s=6, color=BARK, alpha=0.15)
    for fraction, color in zip(
        config["bandwidth_fractions_of_full_distance_range"],
        [PURPLE, BLUE, ORANGE],
        strict=True,
    ):
        label = f"{fraction:.0%} radius"
        axes[0].plot(grid, baselines[fraction], color=color, lw=2, label=label)
        for ax, metric, scale in [
            (axes[1], "supported_curve_rmse", 1),
            (axes[2], "supported_grid_fraction", 100),
        ]:
            values = summary[
                summary.bandwidth_fraction.eq(fraction) & summary.metric.eq(metric)
            ].sort_values("n_targets")
            ax.plot(values.n_targets, scale * values["median"], color=color, lw=2)
    axes[0].set(
        xlabel="Distance to reference", ylabel="Foldseek alntmscore", title="Full-cohort curves"
    )
    axes[0].legend(fontsize=9)
    axes[1].set(ylabel="Median supported curve RMSE", title="Agreement with each baseline")
    axes[2].set(ylabel="Median supported domain (%)", title="Support depends on smoothing")
    for ax in axes[1:]:
        ax.set(xscale="log", xlabel="Targets + fixed reference")
        ax.invert_xaxis()
    fig.suptitle("Same observations and nested subsets; three smoothing scales", fontsize=13)
    finish(fig)
    save_figure(fig, output / "smoothing_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/ppk1_reference_sampling.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/ppk1_reference_sampling")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    manifest_path = ROOT / "docs/evidence/ppk1/input-manifest.json"
    source = ROOT / "data/experimental/ppk1/source"
    audit(source, manifest_path)
    published = reference_table(source, json.loads(manifest_path.read_text()))
    cohort = published[~published.is_reference].reset_index(drop=True)
    results, grid, baselines, curves, binned, membership = sampling(cohort, config)
    metrics = [
        "supported_grid_fraction",
        "occupied_bin_fraction",
        "sampled_distance_span_fraction",
        "supported_curve_rmse",
        "supported_curve_signed_error",
        "supported_estimates_outside_unit_interval_fraction",
    ]
    summary = quantiles(results, ["bandwidth_fraction", "n_targets"], metrics)
    args.output.mkdir(parents=True, exist_ok=True)
    published.to_csv(args.output / "reference_comparisons.csv", index=False)
    results.to_csv(args.output / "sampling_draws.csv", index=False)
    summary.to_csv(args.output / "sampling_summary.csv", index=False)
    binned.to_csv(args.output / "distance_bins.csv")
    membership.to_csv(args.output / "nested_orderings.csv", index=False)
    curve_rows = []
    for (fraction, n), predictions in curves.items():
        for draw, prediction in enumerate(predictions):
            for distance, value, baseline in zip(
                grid, prediction, baselines[fraction], strict=True
            ):
                curve_rows.append(
                    dict(
                        bandwidth_fraction=fraction,
                        n_targets=n,
                        draw=draw,
                        distance=distance,
                        estimate=value,
                        baseline=baseline,
                    )
                )
    pd.DataFrame(curve_rows).to_parquet(args.output / "curves.parquet", index=False)
    figures(published, config, grid, baselines, curves, summary, binned, membership, args.output)
    smoothing_figure(published, config, grid, baselines, summary, args.output)
    provenance = dict(
        config=config,
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        audit_script_sha256=hashlib.sha256(
            (ROOT / "scripts/audit_ppk1_inputs.py").read_bytes()
        ).hexdigest(),
        numpy_version=np.__version__,
        n_targets=len(cohort),
        full_sample_draws=1,
        bands="5th–95th percentiles across subsets, not confidence intervals",
        limitations=[
            "One fixed reference; not all-pairs or independent families",
            "Full-data curve is an empirical comparator, not known truth",
            "RMSE excludes unsupported grid positions; read with coverage",
            "Sampling variability alone does not establish systematic directional bias",
            "No sequence grouping has been applied",
        ],
    )
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        summary[summary.bandwidth_fraction == config["primary_bandwidth_fraction"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()

"""PPK1 comparison: full cohort versus paired nested protein subsets."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
from arcadia_plot_style import AEGEAN, AMBER, CHARCOAL

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arcadia_plot_style import apply, finish
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from ppk1_curve_explorer import write_explorer
from ppk1_reference_sampling import local_curve, quantiles
from publication_figures import figure_path
from standardize_report_figures import EXPORT_DPI, record_dimensions, reflow

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"all_pairs": AEGEAN, "within_groups": AMBER}
METRICS = [
    "supported_curve_rmse",
    "supported_grid_fraction",
    "supported_curve_signed_error",
    "early_slope",
    "early_slope_signed_error",
    "early_slope_absolute_error",
    "early_slope_available",
    "supported_distance_min",
    "supported_distance_max",
]


def early_interval(grid, baseline, bounds):
    """Fix the same supported interval before evaluating any subset."""
    mask = (grid >= bounds[0]) & (grid <= bounds[1])
    if mask.sum() < 3 or not np.isfinite(baseline[mask]).all():
        raise ValueError("Early interval needs at least three supported benchmark grid points")
    return mask


def early_slope(grid, fitted, mask):
    """Slope per tree-distance unit; never shorten the interval for a sparse fit."""
    values = fitted[mask]
    if not np.isfinite(values).all():
        return np.nan
    centered = grid[mask] - grid[mask].mean()
    return np.dot(centered, values - values.mean()) / np.dot(centered, centered)


def curve_diagnostics(grid, fitted, baseline, early_mask):
    support = np.isfinite(baseline) & np.isfinite(fitted)
    error = fitted[support] - baseline[support]
    slope = early_slope(grid, fitted, early_mask)
    slope_error = slope - early_slope(grid, baseline, early_mask)
    return dict(
        supported_grid_fraction=support.sum() / np.isfinite(baseline).sum(),
        supported_curve_rmse=np.sqrt(np.mean(error**2)) if len(error) else np.nan,
        supported_curve_signed_error=np.mean(error) if len(error) else np.nan,
        early_slope=slope,
        early_slope_signed_error=slope_error,
        early_slope_absolute_error=abs(slope_error),
        early_slope_available=int(np.isfinite(slope)),
        supported_distance_min=grid[support].min() if support.any() else np.nan,
        supported_distance_max=grid[support].max() if support.any() else np.nan,
    )


def summarize(draws):
    summary = quantiles(draws, ["arm", "n_proteins"], METRICS)
    # Availability is a fraction of all draws, not a median of zero/one indicators.
    summary["available_fraction"] = summary.eligible_draws / summary.total_draws
    return summary


def curve(x, y, grid, bandwidth, minimum):
    """Evaluate the same smoother in bounded memory, including the full matrix."""
    chunks = min(len(grid), max(1, int(np.ceil(len(x) * len(grid) / 2_000_000))))
    return np.concatenate(
        [local_curve(x, y, chunk, bandwidth, minimum) for chunk in np.array_split(grid, chunks)]
    )


def validate_pairs(pairs, accessions):
    """Require every unique nonself pair; missing comparisons must not disappear silently."""
    ids = set(accessions)
    if (
        len(pairs) != len(ids) * (len(ids) - 1) // 2
        or pairs.duplicated(["protein_a", "protein_b"]).any()
        or not (pairs.protein_a < pairs.protein_b).all()
        or set(pairs.protein_a) | set(pairs.protein_b) != ids
    ):
        raise ValueError("Expected a complete canonical nonself pair matrix")
    if not np.isfinite(pairs.distance).all() or not pairs.distance.ge(0).all():
        raise ValueError("Invalid tree distances")
    if not pairs.symmetric_full_length_tm.between(0, 1).all():
        raise ValueError("Invalid full-length structural scores")


def analyze(pairs, memberships, config):
    ids = np.sort(memberships.accession.unique())
    validate_pairs(pairs, ids)
    if max(config["sample_sizes"]) > len(ids):
        raise ValueError("Requested sample exceeds cohort")
    lookup = {name: i for i, name in enumerate(ids)}
    ia = pairs.protein_a.map(lookup).to_numpy()
    ib = pairs.protein_b.map(lookup).to_numpy()
    x = pairs.distance.to_numpy()
    y = pairs.symmetric_full_length_tm.to_numpy()
    edges = np.linspace(x.min(), x.max(), config["grid_points"] + 1)
    grid = (edges[:-1] + edges[1:]) / 2
    bandwidth = np.ptp(x) * config["bandwidth_fraction"]
    minimum = config["minimum_local_points"]
    baseline = curve(x, y, grid, bandwidth, minimum)
    domain = np.isfinite(baseline)
    if not domain.any():
        raise ValueError("Full-data benchmark has no supported curve")
    fractions = np.asarray(config["early_interval_fractions"])
    if fractions.shape != (2,) or not 0 <= fractions[0] < fractions[1] <= 1:
        raise ValueError("Early interval fractions must satisfy 0 <= low < high <= 1")
    early_mask = early_interval(grid, baseline, x.min() + np.ptp(x) * fractions)
    arms = {"all_pairs": np.ones(len(pairs), dtype=bool)}
    for threshold in config["identity_thresholds"]:
        labels = memberships[memberships.identity_threshold.eq(threshold)]
        if labels.accession.duplicated().any() or set(labels.accession) != set(ids):
            raise ValueError("Group membership must contain every protein once per threshold")
        labels = labels.set_index("accession").group.reindex(ids).to_numpy()
        arms[f"within_groups_{threshold:g}"] = labels[ia] == labels[ib]
    # Dense index lookup makes each subset O(N^2), rather than scanning 1.15m rows.
    index = np.full((len(ids), len(ids)), -1, dtype=np.int32)
    index[ia, ib] = np.arange(len(pairs))
    index[ib, ia] = np.arange(len(pairs))
    rows, predictions, orders = [], [], []

    def evaluate(indices, n, draw):
        for arm, retained in arms.items():
            chosen = indices[retained[indices]]
            fitted = curve(x[chosen], y[chosen], grid, bandwidth, minimum)
            rows.append(
                dict(
                    arm=arm,
                    n_proteins=n,
                    draw=draw,
                    n_pairs=len(chosen),
                    **curve_diagnostics(grid, fitted, baseline, early_mask),
                )
            )
            predictions.append(
                pd.DataFrame(dict(arm=arm, n_proteins=n, draw=draw, distance=grid, score=fitted))
            )

    evaluate(np.arange(len(pairs)), len(ids), -1)
    rng = np.random.default_rng(config["seed"])
    for draw in range(config["repeats"]):
        ordering = rng.permutation(len(ids))
        orders.extend(
            dict(draw=draw, rank=rank, accession=ids[i]) for rank, i in enumerate(ordering)
        )
        for n in config["sample_sizes"]:
            a, b = np.triu_indices(n, 1)
            selected = index[ordering[:n][a], ordering[:n][b]]
            assert (selected >= 0).all()
            evaluate(selected, n, draw)
        print(f"Sampling draw {draw + 1}/{config['repeats']} complete", flush=True)
    return (
        pd.DataFrame(rows),
        pd.concat(predictions, ignore_index=True),
        pd.DataFrame(orders),
        pd.DataFrame(dict(distance=grid, score=baseline)),
    )


def example_support(pairs, memberships, orders, config):
    """Describe pair-distance tails; these are display flags, not confidence limits."""
    fraction = config["display_tail_fraction"]
    if not 0 < fraction < 0.5:
        raise ValueError("Display tail fraction must be between zero and one half")
    threshold = config["primary_identity_threshold"]
    labels = memberships[memberships.identity_threshold.eq(threshold)].set_index("accession").group
    within = pairs.protein_a.map(labels).eq(pairs.protein_b.map(labels))
    ordering = orders[orders.draw.eq(config["display_draw"])].sort_values("rank")
    selections = [("all_pairs", memberships.accession.nunique(), -1, pairs)]
    for n in config["sample_sizes"]:
        ids = ordering.head(n).accession
        selected = pairs.protein_a.isin(ids) & pairs.protein_b.isin(ids)
        selections.extend(
            [
                ("all_pairs", n, config["display_draw"], pairs[selected]),
                (
                    f"within_groups_{threshold:g}",
                    n,
                    config["display_draw"],
                    pairs[selected & within],
                ),
            ]
        )
    rows = []
    for arm, n, draw, chosen in selections:
        low, high = chosen.distance.quantile([fraction, 1 - fraction])
        far_tail = chosen[chosen.distance > high]
        rows.append(
            dict(
                arm=arm,
                n_proteins=n,
                draw=draw,
                n_pairs=len(chosen),
                distance_q_low=low,
                distance_q_high=high,
                far_tail_pairs=len(far_tail),
                far_tail_proteins=len(set(far_tail.protein_a) | set(far_tail.protein_b)),
                score_min=chosen.symmetric_full_length_tm.min(),
                score_max=chosen.symmetric_full_length_tm.max(),
            )
        )
    return pd.DataFrame(rows)


def save_empirical_figure(fig, width=650, *, output_dir=None):
    """Use a standard Float or Full_wide canvas with matching PNG pixel dimensions."""
    reflow(fig, figure_path("ppk_recovery").stem, canvas_width=width)
    canonical = figure_path("ppk_recovery").parent.resolve()
    dimensions = (
        None
        if output_dir is None or Path(output_dir).resolve() == canonical
        else Path(output_dir) / "figure-dimensions.json"
    )
    record_dimensions(fig, figure_path("ppk_recovery").stem, path=dimensions)
    for extension in ["png", "svg", "pdf"]:
        path = figure_path("ppk_recovery", extension)
        if output_dir is not None:
            path = Path(output_dir) / path.name
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=EXPORT_DPI, bbox_inches=None)


def group_representation(memberships, orders, config):
    """Count occupied and pair-contributing groups against all fixed cohort groups."""
    ids = set(memberships.accession)
    if set(orders.draw.unique()) != set(range(config["repeats"])):
        raise ValueError("Saved orderings do not match repeat count")
    samples = [(-1, len(ids), sorted(ids))]
    for draw, order in orders.groupby("draw", sort=True):
        order = order.sort_values("rank")
        if (
            list(order["rank"]) != list(range(len(ids)))
            or order.accession.duplicated().any()
            or set(order.accession) != ids
        ):
            raise ValueError("Each saved ordering must contain every protein once")
        for n in config["sample_sizes"]:
            if n > len(ids):
                raise ValueError("Requested sample exceeds cohort")
            samples.append((draw, n, order.accession.iloc[:n]))
    rows = []
    for threshold in config["identity_thresholds"]:
        membership = memberships[memberships.identity_threshold.eq(threshold)]
        if (
            membership.accession.duplicated().any()
            or set(membership.accession) != ids
            or membership.group.isna().any()
        ):
            raise ValueError("Each threshold must assign every protein to one group")
        labels = membership.set_index("accession").group
        total = labels.nunique()
        for draw, n, selected in samples:
            sizes = labels.loc[selected].value_counts()
            rows.append(
                dict(
                    identity_threshold=threshold,
                    n_proteins=n,
                    draw=draw,
                    total_groups=total,
                    represented_groups=len(sizes),
                    pair_contributing_groups=int(sizes.ge(2).sum()),
                    within_group_pairs=int((sizes * (sizes - 1) // 2).sum()),
                    represented_group_fraction=len(sizes) / total,
                    pair_contributing_group_fraction=sizes.ge(2).sum() / total,
                )
            )
    counts = pd.DataFrame(rows)
    return counts, quantiles(
        counts,
        ["identity_threshold", "n_proteins"],
        ["represented_group_fraction", "pair_contributing_group_fraction"],
    )


def figures(predictions, baseline, summary, config, support, *, output_dir=None):
    apply()
    grouped = f"within_groups_{config['primary_identity_threshold']:g}"
    arms = [
        ("all_pairs", "All pairs", "-"),
        (grouped, "50% sequence-based grouping", "--"),
        ("within_groups_0.7", "70% sequence-based grouping", "--"),
    ]
    write_explorer(predictions, baseline, support, config, output_dir=output_dir)
    fig, axes = plt.subplots(2, 2, figsize=(1000 / 96, 950 / 96))
    axes = axes.ravel()
    for ax, metric, title, label in zip(
        axes,
        [
            "early_slope_absolute_error",
            "early_slope_available",
            "supported_curve_rmse",
            "supported_grid_fraction",
        ],
        [
            "Early slope: error",
            "Early slope: interval coverage",
            "Broader curve: error",
            "Broader curve: coverage",
        ],
        [
            "Absolute slope error",
            "Samples supporting the\nfull early interval",
            "Supported RMSE",
            "Distance range covered",
        ],
        strict=True,
    ):
        for arm, legend, linestyle in arms:
            availability = metric == "early_slope_available"
            selected_metric = "early_slope" if availability else metric
            subset = summary[
                summary.arm.eq(arm)
                & summary.metric.eq(selected_metric)
                & summary.n_proteins.isin(config["sample_sizes"])
            ].sort_values("n_proteins")
            color = COLORS["all_pairs" if arm == "all_pairs" else "within_groups"]
            values = subset.available_fraction if availability else subset["median"]
            all_pairs = arm == "all_pairs"
            exploratory = arm == "within_groups_0.7"
            # Use equal square sizes for both thresholds; coincident values overlap.
            ax.plot(
                subset.n_proteins,
                values,
                color=color,
                ls=linestyle,
                marker="o" if all_pairs else "s",
                mfc="none" if exploratory else color,
                ms=3 if all_pairs else 5,
                zorder=5 if exploratory else 4 if all_pairs else 3,
                label=legend,
            )
            if not availability:
                exploratory = arm == "within_groups_0.7"
                ax.fill_between(
                    subset.n_proteins,
                    subset.q05,
                    subset.q95,
                    facecolor="none" if exploratory else color,
                    edgecolor=color if exploratory else "none",
                    hatch="///" if exploratory else None,
                    linewidth=0,
                    alpha=0.35 if exploratory else 0.18,
                    zorder=1,
                )
        cohort_size = int(summary.n_proteins.max())
        full = summary[summary.metric.eq(metric) & summary.n_proteins.eq(cohort_size)].set_index(
            "arm"
        )["median"]
        references = [("50%", full[grouped]), ("70%", full["within_groups_0.7"])]
        if metric == "early_slope_available":
            assert (full.loc[["all_pairs", grouped, "within_groups_0.7"]] == 1).all()
            references = [("All\napproaches", 1.0)]
        elif metric == "supported_grid_fraction":
            references.insert(0, ("All pairs", full["all_pairs"]))
        for reference_label, value in references:
            # Extend each reference across the panel to its direct label.
            ax.plot(
                [0, 1.04],
                [value, value],
                transform=ax.get_yaxis_transform(),
                color=CHARCOAL,
                lw=1.5,
                clip_on=False,
                zorder=2,
            )
            ax.text(
                1.07,
                value,
                reference_label,
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=10,
                fontfamily=(
                    "Atkinson Hyperlegible Mono"
                    if reference_label.endswith("%")
                    else "Atkinson Hyperlegible Next"
                ),
                color=CHARCOAL,
                clip_on=False,
            )
        ax.set(title=title, xlabel="Number of sampled proteins", ylabel=label)
        ax.set_xticks([10, 50, 100, 150])
        ax.set_ylim(bottom=0)
    for ax in [axes[1], axes[3]]:
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[3].set_yticks(np.linspace(0, 1, 6))
    handles = []
    for arm, _, linestyle in arms:
        all_pairs = arm == "all_pairs"
        exploratory = arm == "within_groups_0.7"
        color = COLORS["all_pairs" if all_pairs else "within_groups"]
        handles.append(
            (
                Patch(
                    facecolor="none" if exploratory else color,
                    edgecolor=color if exploratory else "none",
                    hatch="///" if exploratory else None,
                    alpha=0.35 if exploratory else 0.18,
                    linewidth=0,
                ),
                Line2D(
                    [],
                    [],
                    color=color,
                    ls=linestyle,
                    lw=2,
                    marker="o" if all_pairs else "s",
                    markersize=6,
                    markerfacecolor="none" if exploratory else color,
                ),
            )
        )
    handles.append(Line2D([], [], color=CHARCOAL, lw=1.5))
    fig.legend(
        handles,
        [
            "All sampled pairs",
            "Within-group pairs\n50% sequence identity",
            "Within-group pairs\n70% sequence identity",
            "All 1,519 proteins",
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=False,
        fontsize=11,
        handlelength=3.2,
        borderpad=0.2,
        labelspacing=0.3,
        handler_map={tuple: HandlerTuple(ndivide=1)},
    )
    finish(fig)
    fig.subplots_adjust(left=0.105, right=0.85, bottom=0.10, top=0.78, wspace=0.65, hspace=0.60)
    save_empirical_figure(fig, width=1000, output_dir=output_dir)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores", type=Path, default=ROOT / "results/ppk1_all_pairs/scores.parquet"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config/ppk1_empirical_sampling.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/ppk1_empirical_sampling")
    parser.add_argument(
        "--figure-output", type=Path, help="Figure directory; custom runs default to OUTPUT/figures"
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Redraw saved curves and summaries without refitting",
    )
    args = parser.parse_args()
    figure_output = args.figure_output
    if (
        figure_output is None
        and args.output.resolve() != (ROOT / "results/ppk1_empirical_sampling").resolve()
    ):
        figure_output = args.output / "figures"
    config = json.loads(args.config.read_text())
    if args.figures_only:
        figures(
            pd.read_parquet(args.output / "curves.parquet"),
            pd.read_csv(args.output / "benchmark_curve.csv"),
            pd.read_csv(args.output / "sampling_summary.csv"),
            config,
            pd.read_csv(args.output / "example_support.csv"),
            output_dir=figure_output,
        )
        return
    preflight = ROOT / "results/ppk1_all_pairs_preflight"
    distance_path = preflight / "tree_distances.parquet"
    membership_path = preflight / "sequence_group_membership.csv"
    scores = pd.read_parquet(args.scores)
    distances = pd.read_parquet(distance_path)
    pairs = distances.merge(scores, on=["protein_a", "protein_b"], validate="one_to_one")
    memberships = pd.read_csv(membership_path)
    if len(scores) != len(pairs):
        raise ValueError("Scores contain pairs outside the fixed tree cohort")
    draws, predictions, orders, baseline = analyze(pairs, memberships, config)
    summary = summarize(draws)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in dict(
        sampling_draws=draws,
        sampling_summary=summary,
        nested_orderings=orders,
        benchmark_curve=baseline,
    ).items():
        frame.to_csv(args.output / f"{name}.csv", index=False)
    predictions.to_parquet(args.output / "curves.parquet", index=False)
    support = example_support(pairs, memberships, orders, config)
    support.to_csv(args.output / "example_support.csv", index=False)
    counts, representation = group_representation(memberships, orders, config)
    counts.to_csv(args.output / "group_representation_draws.csv", index=False)
    representation.to_csv(args.output / "group_representation_summary.csv", index=False)
    figures(predictions, baseline, summary, config, support, output_dir=figure_output)
    provenance = dict(config=config, n_proteins=memberships.accession.nunique(), n_pairs=len(pairs))
    bounds = pairs.distance.min() + np.ptp(pairs.distance) * np.asarray(
        config["early_interval_fractions"]
    )
    early_mask = early_interval(baseline.distance.to_numpy(), baseline.score.to_numpy(), bounds)
    provenance["early_slope"] = dict(
        requested_distance_bounds=bounds.tolist(),
        evaluated_distance_bounds=baseline.distance[early_mask].iloc[[0, -1]].tolist(),
        grid_points=int(early_mask.sum()),
        benchmark_slope=early_slope(
            baseline.distance.to_numpy(), baseline.score.to_numpy(), early_mask
        ),
        units="full-length structural similarity per tree-distance unit",
        interpretation=(
            "Descriptive early slope, not the derivative at zero or a fitted decay parameter"
        ),
    )
    provenance["sha256"] = {}
    for path in [
        args.scores,
        distance_path,
        membership_path,
        args.config,
        Path(__file__),
        ROOT / "scripts/ppk1_reference_sampling.py",
        ROOT / "scripts/ppk1_curve_explorer.py",
        ROOT / "scripts/standardize_report_figures.py",
        ROOT / "scripts/figure_templates/ppk1-curve-explorer.html",
        ROOT / "src/twilight_zone_explorer/relationships.py",
        ROOT / "src/twilight_zone_explorer/focal_families.py",
    ]:
        with path.open("rb") as handle:
            path = path.resolve()
            key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            provenance["sha256"][key] = hashlib.file_digest(handle, "sha256").hexdigest()
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()

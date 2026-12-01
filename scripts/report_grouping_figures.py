"""Arcadia-styled grouping figures from frozen result tables only."""

import os
from pathlib import Path

import matplotlib
from publication_figures import figure_path

from twilight_zone_explorer.grouping_paths import (
    BASE,
    SOURCE,
    design_counts,
)
from twilight_zone_explorer.viz.style import save_figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arcadia_plot_style import (
    BETA_COLORS,
    apply,
    finish,
)
from matplotlib.colors import to_rgb
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
from scipy.stats import t

apply()
DEST = Path(os.environ.get("TZE_GROUPING_FIGURES", str(figure_path("raw_grouping").parent)))


def raw_grouping():
    scores = pd.read_csv(SOURCE / "scores.csv")
    import hashlib
    import json

    output = BASE / "raw_grouping_figure"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for (beta, distance), group in scores.groupby(["beta", "mean_pw_distance"]):
        for metric in ["target_pair_retention", "target_fragment_count"]:
            scale = 100 if metric == "target_pair_retention" else 1
            values = scale * group[metric]
            mean, se = values.mean(), values.std(ddof=1) / np.sqrt(len(values))
            records.append(
                dict(
                    beta=beta,
                    mean_pw_distance=distance,
                    metric=metric,
                    collections=len(values),
                    mean=mean,
                    standard_error=se,
                    ci_low=mean - t.ppf(0.975, len(values) - 1) * se,
                    ci_high=mean + t.ppf(0.975, len(values) - 1) * se,
                )
            )
    pd.DataFrame(records).to_csv(output / "summary.csv", index=False)
    scores.to_csv(output / "collections.csv", index=False)
    source = SOURCE / "scores.csv"
    (output / "provenance.json").write_text(
        json.dumps(
            dict(
                source=str(source),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                interval="mean +/- t(0.975, n-1) sample-SD/sqrt(n)",
                note="Retention is percent; fragmentation is number of target-containing groups.",
            ),
            indent=2,
        )
        + "\n"
    )
    DEST.mkdir(parents=True, exist_ok=True)
    expanded = len(scores.mean_pw_distance.unique()) > 3
    fig = plt.figure(figsize=(10, 9), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[1.1, 1])
    top_grid = grid[0].subgridspec(1, 2)
    lower_grid = grid[1].subgridspec(1, 3)
    axes = [fig.add_subplot(top_grid[0, k]) for k in range(2)]
    structural_axes = [fig.add_subplot(lower_grid[0, 0])]
    structural_axes.extend(
        fig.add_subplot(lower_grid[0, k], sharey=structural_axes[0]) for k in (1, 2)
    )
    distances = sorted(scores.mean_pw_distance.unique())
    for ax, metric, factor, ylabel in zip(
        axes,
        ["target_pair_retention", "target_fragment_count"],
        [100, 1],
        ["Pairs retained (%)", "Groups per focal family"],
        strict=True,
    ):
        for beta, group in scores.groupby("beta"):
            color = BETA_COLORS[beta]
            g = group.groupby("mean_pw_distance")[metric].agg(["mean", "std", "count"])
            assert (g["count"] == design_counts()[1]).all()
            ax.errorbar(
                g.index,
                factor * g["mean"],
                yerr=factor * t.ppf(0.975, g["count"] - 1) * g["std"] / np.sqrt(g["count"]),
                marker="o",
                color=color,
                label=rf"$\beta$ = {beta:g}",
                capsize=3,
                lw=1.3,
            )
        ax.set(
            ylabel=ylabel,
            xlabel="Mean evolutionary distance\n(substitutions/site)",
            xticks=distances,
        )
        if expanded:
            ax.set_xscale("log")
            ax.set_xlabel("Mean evolutionary distance\n(substitutions/site)")
        if expanded:
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="x", which="major", length=5, pad=3, direction="out")
            ax.tick_params(axis="x", which="minor", length=3, direction="out")
            for distance in distances:
                top = max(
                    row["ci_high"]
                    for row in records
                    if row["metric"] == metric and row["mean_pw_distance"] == distance
                )
                ax.annotate(
                    f"{distance:.2f}",
                    xy=(distance, top),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    color="black",
                    fontsize=10,
                    fontfamily="Atkinson Hyperlegible Mono",
                )
            ax.xaxis.labelpad = 20
        else:
            ax.set_xticks(distances, [f"{d:.2f}" for d in distances])
    axes[0].set_ylim(-3, 118)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_ylim(0, 36)
    axes[1].set_yticks([1, 8, 16, 24, 32])
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="lower left", fontsize=9)
    zone = pd.read_csv(BASE / "identity_zone_retention/summary.csv")
    zone = zone[
        (zone.beta == 0) & (zone.response == "clean") & (zone.zone == "twilight")
    ].sort_values(["half_distance", "mean_pw_distance"])
    assert len(zone) == 3 * len(distances)
    zone.to_csv(output / "structural_variation.csv", index=False)
    excluded_color = BETA_COLORS[0.0]
    # An opaque tint of the same beta colour distinguishes retained variance.
    retained_color = tuple(0.35 * channel + 0.65 for channel in to_rgb(excluded_color))
    for ax, (half_distance, group) in zip(
        structural_axes, zone.groupby("half_distance"), strict=True
    ):
        excluded = 100 * group.lost_total_share_mean.to_numpy()
        retained = 100 * (group.zone_share_mean - group.lost_total_share_mean).to_numpy()
        y = np.arange(len(group))
        ax.barh(y, excluded, height=0.68, color=excluded_color, label="Excluded twilight variance")
        ax.barh(
            y,
            retained,
            left=excluded,
            height=0.68,
            color=retained_color,
            label="Retained twilight variance",
        )
        margin = (
            100
            * t.ppf(0.975, group.lost_total_share_count - 1)
            * group.lost_total_share_std
            / np.sqrt(group.lost_total_share_count)
        )
        ax.errorbar(excluded, y, xerr=margin, fmt="none", ecolor="black", capsize=2, lw=1)
        ax.set(
            yticks=y,
            yticklabels=[f"{d:.2f}" for d in group.mean_pw_distance],
            ylim=(len(group) - 0.5, -0.5),
            xlim=(0, 50),
            xticks=[0, 10, 20, 30, 40, 50],
            xlabel="Contribution to total\nfamily variance (%)",
            title=rf"h = {half_distance:.2f}    $\beta$ = 0",
        )
        if ax is not structural_axes[0]:
            ax.tick_params(axis="y", labelleft=False)
    structural_axes[0].set_ylabel("Mean evolutionary distance\n(substitutions/site)")
    handles, labels = structural_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    assert scores.target_fragment_count.between(1, 32).all()
    finish(fig)
    # C identifies all three structural-timing plots in the lower row.
    for ax in structural_axes[1:]:
        for text in list(ax.texts):
            if text.get_text() in {"D", "E"}:
                text.remove()
    save_figure(fig, DEST / figure_path("raw_grouping").name, dpi=160)
    plt.close(fig)


def main():
    raw_grouping()


if __name__ == "__main__":
    main()

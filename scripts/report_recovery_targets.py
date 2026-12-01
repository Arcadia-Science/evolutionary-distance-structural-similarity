"""Illustrate recovery targets using the fastest main-grid structural curve."""

from pathlib import Path

import matplotlib
from publication_figures import figure_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arcadia_plot_style import BARK, CHATEAU, LIME, RECOVERY_COLORS, apply
from matplotlib.patches import FancyArrowPatch, Rectangle
from report_sequence_structure_context import draw_context

ROOT = Path(__file__).resolve().parents[1]


def main():
    apply()
    amplitude, half_distance = 0.6, 0.1
    k = np.log(2) / half_distance
    rate = amplitude * k
    fits = pd.read_parquet(ROOT / "results/dense_core/fits.parquet")
    fit = fits[
        (fits.depth_index == 0)
        & (fits.half_index == 0)
        & (fits.replicate == 0)
        & (fits.predictor == "inferred")
    ].iloc[0]
    pairs = pd.read_parquet(ROOT / "results/dense_core/pairs.parquet")
    good = (
        fits[
            (fits.depth_index == 0)
            & (fits.half_index == 0)
            & (fits.predictor == "inferred")
            & fits.converged
            & fits.both_parameters_25pct
        ]
        .sort_values("replicate")
        .iloc[0]
    )
    good_pairs = pairs[pairs.parent_id == good.parent_id]
    good_a, good_k = good["target__S_inf__estimate"], good["target__k__estimate"]
    assert abs(good_a / amplitude - 1) <= 0.25 and abs(good_k / k - 1) <= 0.25
    assert not fit.both_parameters_25pct
    good_clean = amplitude * (-np.expm1(-k * good_pairs.true_distance.to_numpy()))
    good_observations = 1 - np.clip(good_clean + 0.02 * good_pairs.standard_noise.to_numpy(), 0, 1)
    pairs = pairs[pairs.parent_id == fit.parent_id]
    assert len(pairs) == 496
    assert np.isclose(fit["target__k__truth"], k)
    a_hat, k_hat = fit["target__S_inf__estimate"], fit["target__k__estimate"]
    clean = amplitude * (-np.expm1(-k * pairs.true_distance.to_numpy()))
    observations = 1 - np.clip(clean + 0.02 * pairs.standard_noise.to_numpy(), 0, 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 14.16), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.17, top=0.44, wspace=0.25)
    for index, ax in enumerate(axes):
        d = np.linspace(0, 0.8, 401) if index == 0 else np.geomspace(0.001, 0.8, 401)
        ax.scatter(
            pairs.inferred_distance,
            observations,
            s=7,
            color=BARK,
            alpha=0.15,
            edgecolors="none",
            label="Grey-fit family observations",
            zorder=2,
        )
        ax.plot(
            d,
            1 - amplitude * (-np.expm1(-k * d)),
            color="black",
            lw=2,
            ls="--",
            label="True curve",
            zorder=4,
        )
        ax.plot(
            d,
            1 - a_hat * (-np.expm1(-k_hat * d)),
            color=BARK,
            lw=2,
            label="Fails whole-curve criterion",
            zorder=3,
        )
        ax.scatter(
            good_pairs.inferred_distance,
            good_observations,
            s=7,
            color=LIME,
            alpha=0.15,
            edgecolors="none",
            label="Green-fit family observations",
            zorder=2,
        )
        ax.plot(
            d,
            1 - good_a * (-np.expm1(-good_k * d)),
            color=LIME,
            lw=2,
            label="Passes whole-curve criterion",
            zorder=3,
        )
        ax.axhline(0.4, color=BARK, lw=0.8, ls=":")
        ax.plot([0.1, 0.1, d[0]], [0.35, 0.7, 0.7], ":", color=BARK, lw=0.8)
        ax.plot(0.1, 0.7, "o", color=BARK, ms=5)
        ax.set(ylim=(0.35, 1.04), yticks=[0.4, 0.7, 1.0])
        ax.set_xlabel("Evolutionary distance\n(substitutions/site)", fontsize=10)
        ax.tick_params(labelleft=True)
    axes[0].set(xlim=(0, 0.8), xticks=[0, 0.2, 0.4, 0.6, 0.8], ylabel="Assigned TM-score")
    tangent_d = np.array([0, 0.06])
    axes[0].plot(tangent_d, 1 - rate * tangent_d, "--", color=RECOVERY_COLORS["slope"], lw=2)
    axes[0].annotate(
        "Initial-rate test\nAk within 25% of truth\nTangent at zero",
        (0.045, 1 - rate * 0.045),
        (0.25, 0.91),
        color=RECOVERY_COLORS["slope"],
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": RECOVERY_COLORS["slope"]},
    )
    axes[0].set_title("Linear distance", fontsize=11, pad=14)
    axes[1].set(xscale="log", xlim=(0.001, 0.8))
    axes[1].set_xticks([0.001, 0.01, 0.1, 0.8], ["0.001", "0.01", "0.1", "0.8"])
    axes[1].set_title("Log distance", fontsize=11, pad=14)

    context = fig.add_axes([0.05, 0.72, 0.93, 0.25])
    draw_context(context)
    context.set_ylim(650, 75)
    fig.text(0.03, 0.95, "A", color=CHATEAU, fontsize=23, va="bottom")
    fig.text(0.03, 0.68, "B", color=CHATEAU, fontsize=23, va="bottom")
    for label, ax in zip(("C", "D"), axes, strict=True):
        ax.text(
            -0.12,
            1.10,
            label,
            transform=ax.transAxes,
            color=CHATEAU,
            fontsize=23,
            ha="left",
            va="bottom",
        )
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontfamily("Atkinson Hyperlegible Mono")
            tick.set_fontsize(10)

    def node(x, y, width, height, text):
        fig.add_artist(
            Rectangle(
                (x, y), width, height, transform=fig.transFigure, fill=False, edgecolor=BARK, lw=0.8
            )
        )
        fig.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=15,
            linespacing=1.2,
        )

    def arrow(start, end):
        fig.add_artist(
            FancyArrowPatch(
                start,
                end,
                transform=fig.transFigure,
                arrowstyle="->",
                mutation_scale=12,
                color=BARK,
                lw=0.9,
            )
        )

    node(0.04, 0.57, 0.19, 0.09, "True evolutionary\ndistances from the\nsimulated family\ntree")
    node(0.28, 0.62, 0.23, 0.075, "Evolve sequences\nEstimate distances\nfrom identity")
    node(0.28, 0.52, 0.23, 0.075, "Assign expected\nTM-scores\nAdd measurement noise")
    node(0.56, 0.57, 0.18, 0.09, "Fit total decline (A)\nand decay rate\nconstant (k)")
    node(0.79, 0.57, 0.18, 0.09, "Draw fitted curve\nCompare estimates\nwith known truth")
    arrow((0.23, 0.64), (0.28, 0.6575))
    arrow((0.23, 0.59), (0.28, 0.5575))
    arrow((0.51, 0.6575), (0.56, 0.64))
    arrow((0.51, 0.5575), (0.56, 0.59))
    arrow((0.74, 0.615), (0.79, 0.615))
    fig.text(
        0.56,
        0.545,
        "Control: use true distances\nwith the same noisy scores.",
        va="top",
        fontsize=15,
        linespacing=1.2,
    )
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.10, 0.09),
        ncol=2,
        fontsize=8,
        borderaxespad=0,
        columnspacing=1.5,
        markerscale=2.5,
    )
    axes[1].text(
        0.04,
        0.29,
        "Whole-curve test\nA and k each within\n25% of truth",
        transform=axes[1].transAxes,
        color=LIME,
        fontsize=9,
        linespacing=1.5,
    )
    axes[1].plot(
        [0, 0, 1, 1],
        [0.045, 0.025, 0.025, 0.045],
        transform=axes[1].transAxes,
        color=LIME,
        lw=0.9,
    )
    axes[1].annotate(
        "Whole curve",
        xy=(0.5, 0.025),
        xytext=(0.22, 0.12),
        xycoords="axes fraction",
        textcoords="axes fraction",
        color=LIME,
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": LIME, "lw": 0.8},
    )
    for suffix in ("svg", "pdf", "png"):
        destination = figure_path("recovery_targets", suffix)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=180)
    svg = figure_path("recovery_targets", "svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()

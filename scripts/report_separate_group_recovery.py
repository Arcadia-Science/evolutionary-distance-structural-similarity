"""Figure 9 examples, matched error statistics and Figure 10 recovery panels."""

import json
import os
from pathlib import Path

import matplotlib
from publication_figures import figure_path

from twilight_zone_explorer.grouping_paths import POOLED, SEPARATE, SOURCE

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arcadia_plot_style import (
    BACKGROUND,
    BARK,
    BETA_COLORS,
    INK,
    LIME,
    RECOVERY_COLORS,
    apply,
    finish,
)
from Bio import Phylo
from matplotlib.lines import Line2D
from study_tree_figures import draw, layout

from twilight_zone_explorer.viz.style import save_figure

ROOT = Path(__file__).resolve().parents[1]
DATA = SEPARATE
DEST = Path(
    os.environ.get("TZE_GROUPING_FIGURES", str(figure_path("separate_group_examples").parent))
)
H = 3.981071705534973


def save(fig, name):
    finish(fig)
    if name == "separate_group_examples":
        # A and B identify the two complete example columns.
        for ax in fig.axes[:2]:
            for text in ax.texts:
                if text.get_text() in {"A", "B"}:
                    text.set_transform(fig.transFigure)
                    text.set_position((ax.get_position().x0 - 0.065, 0.975))
                    text.set_verticalalignment("top")
        for ax in fig.axes[2:]:
            for text in list(ax.texts):
                if text.get_text() in {"C", "D", "E", "F"}:
                    text.remove()
        # Keep finish()'s fixed-width tick font so group IDs and counts align.
    save_figure(fig, DEST / figure_path(name).name, dpi=160)
    p = DEST / figure_path(name, "svg").name
    # The publication save hook can omit figures outside the current catalog.
    if p.exists():
        p.write_text("\n".join(x.rstrip() for x in p.read_text().splitlines()) + "\n")
    plt.close(fig)


def members(identifier):
    return [i for i in range(32) if int(identifier) & (1 << i)]


def curve(x, a, k):
    return 1 - a * (-np.expm1(-k * x))


def paired_family_errors(full):
    """Compare both errors for the same fitted groups, then weight families equally."""
    selected = full[
        full.beta.eq(0)
        & full["size"].eq(32)
        & full.predictor.eq("inferred")
        & np.isclose(full.half_distance, H)
        & full.status.eq("fitted")
    ]
    metrics = ["local_clean_rmse", "between_clean_rmse"]
    eligible = selected[np.isfinite(selected[metrics]).all(axis=1)]
    return eligible.groupby(["cell", "replicate"])[metrics].mean()


def examples(full):
    choices = json.loads((DATA / "examples.json").read_text())
    choices = [choices[0], choices[-1]]  # Shallow and deep illustrative families.
    fig, axes = plt.subplots(3, 2, figsize=(13, 13), gridspec_kw={"height_ratios": [1.25, 1, 1.1]})
    fig.subplots_adjust(left=0.13, right=0.95, top=0.925, bottom=0.08, hspace=0.45, wspace=0.36)
    group_linewidth = 2.7
    curve_linewidth = 3.2
    group_fit_linewidth = 4.5
    marker_size = 36
    tree_spans = []
    rangeax = axes[2, 1]
    range_labels = []
    range_max = 100.0
    axes[2, 0].set_axis_off()
    for col, choice in enumerate(choices):
        cell, rep = choice["cell"], choice["replicate"]
        g = full[
            (full.cell == cell)
            & (full.replicate == rep)
            & (full.predictor == "inferred")
            & np.isclose(full.half_distance, H)
        ].copy()
        g["first_tip"] = g.group_id.map(lambda n: min(members(n)))
        g = g.sort_values("first_tip")
        folder = SOURCE / f"cell{cell}_rep{rep}"
        tree = Phylo.read(folder / "truth_tree_0.nwk", "newick")
        tips, x, y = layout(tree)
        tree_max = max(x.values())
        tree_spans.append(tree_max - x[tree.root])
        xmax = tree_max * 1.24
        draw(axes[0, col], tree, xmax, color=INK)
        for line in axes[0, col].lines:
            line.set_linewidth(1.4)
            line.set_color(INK)
        for collection in list(axes[0, col].collections):
            collection.remove()
        axes[0, col].scatter(
            [x[tip] for tip in tips],
            [y[tip] for tip in tips],
            s=marker_size,
            marker="o",
            facecolors=INK,
            edgecolors=INK,
            linewidths=0,
            zorder=4,
        )
        for j, r in enumerate(g.itertuples()):
            group_members = set(members(r.group_id))
            group_tips = [tip for tip in tips if int(tip.name[1:]) in group_members]
            positions = sorted(y[tip] for tip in group_tips)
            assert positions == list(
                np.arange(positions[0], positions[-1] + 1)
            ), "A single bracket requires contiguous group tips"
            low, high = positions[0] - 0.3, positions[-1] + 0.3
            bracket_x = tree_max * 1.06
            cap = tree_max * 0.025
            axes[0, col].plot(
                [bracket_x - cap, bracket_x, bracket_x, bracket_x - cap],
                [low, low, high, high],
                color=INK,
                lw=1,
            )
            axes[0, col].text(
                bracket_x + cap,
                (low + high) / 2,
                f"G{j+1}",
                va="center",
                fontsize=15,
                color=INK,
            )
        axes[0, col].set_title(f"Mean distance {g.mean_pw_distance.iloc[0]:.2f}")
        treeax = axes[0, col]
        position = treeax.get_position()
        treeax.set_position([position.x0, position.y0 + 0.01, position.width, position.height])
        # Reserve a small strip beneath the tips for matching scale bars.
        treeax.set_ylim(-3, 32)
        start, level = 0, 0.035
        end = start + tree_spans[0]
        transform = treeax.get_xaxis_transform()
        treeax.plot(
            [start, end],
            [level, level],
            transform=transform,
            color=BETA_COLORS[0.0],
            lw=2,
            solid_capstyle="butt",
            clip_on=False,
        )
        for position in [start, end]:
            treeax.plot(
                [position, position],
                [level - 0.012, level + 0.012],
                transform=transform,
                color=BETA_COLORS[0.0],
                lw=1,
                clip_on=False,
            )
        ax = axes[1, col]
        xmaxfit = max(100.0, g.predictor_max.max() * 1.3)
        range_max = max(range_max, xmaxfit)
        gx = np.geomspace(0.001, xmaxfit, 400)
        ax.plot(gx, curve(gx, 0.6, np.log(2) / H), "k--", lw=curve_linewidth, zorder=6)
        pooled = pd.read_parquet(POOLED / f"cell{cell}_rep{rep}.parquet")
        controls = pooled[
            (pooled["size"] == 32)
            & (pooled.predictor == "inferred")
            & np.isclose(pooled.half_distance, H)
        ]
        for stage, style in [("sampled", "-"), ("grouped", "--")]:
            r = controls[controls.stage == stage].iloc[0]
            ax.plot(
                gx,
                curve(gx, r.amplitude, r.rate),
                color=BARK,
                ls=style,
                lw=curve_linewidth,
                alpha=0.8,
            )
        fitted_groups = g[g.status == "fitted"].copy()
        fitted_groups["end_y"] = curve(xmaxfit, fitted_groups.amplitude, fitted_groups.rate)
        ordered = fitted_groups.sort_values("end_y")
        label_y = np.maximum(0.04, ordered.end_y.to_numpy() / 1.03)
        for k in range(1, len(label_y)):
            label_y[k] = max(label_y[k], label_y[k - 1] + 0.15)
        if len(label_y) and label_y[-1] > 0.97:
            label_y -= label_y[-1] - 0.97
        label_positions = dict(zip(ordered.group_id, label_y, strict=True))
        for j, r in enumerate(g.itertuples()):
            valid = r.status == "fitted"
            color = LIME if r.whole_success else BARK
            range_row = len(range_labels)
            range_labels.append(f"G{j+1}({'AB'[col]})")
            if r.n_pairs:
                rangeax.plot(
                    [max(0.001, r.predictor_min), r.predictor_max],
                    [range_row, range_row],
                    color=color,
                    lw=group_linewidth,
                )
                rangeax.scatter(
                    [max(0.001, r.predictor_min), r.predictor_max],
                    [range_row, range_row],
                    edgecolors=INK,
                    linewidths=0,
                    facecolors=INK,
                    s=marker_size,
                    marker="o",
                    zorder=4,
                )
                rangeax.annotate(
                    f"n={r.n_proteins}",
                    (0, range_row),
                    xycoords=rangeax.get_yaxis_transform(),
                    xytext=(8, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=15,
                    color=INK,
                )
            else:
                rangeax.text(
                    0.04,
                    range_row,
                    "No pairs",
                    transform=rangeax.get_yaxis_transform(),
                    va="center",
                    fontsize=8,
                )
            if not valid and r.n_pairs:
                rangeax.text(
                    0.98,
                    range_row,
                    "Cannot fit",
                    transform=rangeax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=8,
                )
            if valid:
                ax.plot(
                    gx,
                    curve(gx, r.amplitude, r.rate),
                    color=color,
                    ls=":",
                    alpha=0.5,
                    lw=3,
                    dash_capstyle="round",
                )
                local = np.geomspace(
                    max(0.001, r.predictor_min), max(0.00101, r.predictor_max), 150
                )
                ax.plot(
                    local,
                    curve(local, r.amplitude, r.rate),
                    color=color,
                    lw=group_fit_linewidth,
                    ls=":",
                    dash_capstyle="round",
                )
                anchor = xmaxfit
                height = curve(anchor, r.amplitude, r.rate)
                ax.scatter(
                    [anchor],
                    [height],
                    marker="o",
                    s=marker_size,
                    facecolors=INK,
                    edgecolors=INK,
                    linewidths=0,
                    zorder=8,
                    clip_on=False,
                )
                ax.annotate(
                    f"G{j+1}",
                    (anchor, height),
                    xytext=(1.10, label_positions[int(r.group_id)]),
                    textcoords="axes fraction",
                    fontsize=9,
                    va="center",
                    annotation_clip=False,
                    color=INK,
                    bbox=dict(facecolor=BACKGROUND, edgecolor="none", pad=2),
                    arrowprops=dict(arrowstyle="-", color=color, lw=3, shrinkB=5),
                    zorder=9,
                )
        ax.set(
            xscale="log",
            xlim=(0.001, xmaxfit),
            ylim=(0, 1.03),
            yticks=[0, 0.4, 0.7, 1],
            xlabel="Sequence-estimated distance (subs/site)",
        )
        ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    rangeax.set(
        xscale="log",
        # Leave room inside the axes for counts left of the shortest range.
        xlim=(0.0001, range_max),
        ylim=(len(range_labels) - 0.5, -0.5),
        yticks=range(len(range_labels)),
        yticklabels=range_labels,
        xlabel="Sequence-estimated distance (subs/site)",
    )
    rangeax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    # Reserve a right-hand label gutter for each curve panel.
    for ax in axes[1]:
        position = ax.get_position()
        ax.set_position([position.x0, position.y0, position.width * 0.86, position.height])
    axes[1, 0].set_ylabel("Assigned TM-score")
    handles = [
        Line2D([], [], color="black", ls="--", lw=curve_linewidth, label="Generating curve"),
        Line2D([], [], color=BARK, ls="-", lw=curve_linewidth, alpha=0.8, label="All-pair fit"),
        Line2D(
            [],
            [],
            color=BARK,
            ls="--",
            lw=curve_linewidth,
            alpha=0.8,
            label="Pooled within-group fit",
        ),
        Line2D(
            [],
            [],
            color=LIME,
            ls=":",
            lw=group_fit_linewidth,
            dash_capstyle="round",
            label="Group passes\nwhole-curve criterion",
        ),
        Line2D(
            [],
            [],
            color=BARK,
            ls=":",
            lw=group_fit_linewidth,
            dash_capstyle="round",
            label="Group fails\nwhole-curve criterion",
        ),
    ]
    legend_position = axes[2, 0].get_position()
    legend = fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(legend_position.x0, legend_position.y0 + legend_position.height / 2),
        ncol=1,
        title="Key for A and B",
        title_fontsize=14,
        fontsize=12,
        handlelength=3.2,
        labelspacing=0.8,
        columnspacing=1.6,
    )
    legend.get_title().set_fontweight("semibold")
    save(fig, "separate_group_examples")


def recovery_summary(fig, axes):
    old = pd.read_csv(POOLED / "summary.csv")
    new = pd.read_csv(DATA / "summary.csv")
    for row, target in enumerate(["initial", "whole"]):
        for col, predictor in enumerate(["true", "inferred"]):
            ax = axes[row, col]
            color = RECOVERY_COLORS["slope" if row == 0 else "both"]
            for shift, (stage, metric, marker, ls, label) in enumerate(
                [
                    ("sampled", target + "_success", "o", "-", "All sampled pairs"),
                    ("grouped", target + "_success", "s", "--", "Pooled within-group pairs"),
                    (
                        "new",
                        target + "_group_success",
                        "^",
                        ":",
                        "Separate groups: each group counts equally",
                    ),
                    (
                        "new",
                        target + "_protein_success",
                        "D",
                        "-.",
                        "Separate groups: weighted by protein count",
                    ),
                ]
            ):
                frame = new if stage == "new" else old[old.stage == stage]
                g = frame[(frame.metric == metric) & (frame.predictor == predictor)].sort_values(
                    "size"
                )
                ax.errorbar(
                    g["size"] + (shift - 1.5) * 0.14,
                    100 * g["mean"],
                    yerr=100 * np.maximum(0, np.array([g["mean"] - g.low, g.high - g["mean"]])),
                    color=color,
                    marker=marker,
                    ls=ls,
                    capsize=2,
                    lw=1.6,
                    markersize=5,
                    markerfacecolor=color if stage == "sampled" else BACKGROUND,
                    label=label,
                )
            ax.set(
                title=("Initial rate" if row == 0 else "Whole curve")
                + "\n"
                + ("True distances" if col == 0 else "Sequence-estimated distances"),
                xticks=[8, 16, 24, 32],
                ylim=(0, 100),
                yticks=[0, 25, 50, 75, 100],
            )
            ax.tick_params(labelbottom=True)


def main():
    assert json.loads((DATA / "summary-audit.json").read_text())["status"] == "passed"
    apply()
    DEST.mkdir(parents=True, exist_ok=True)
    full = pd.read_csv(DATA / "full_groups.csv")
    paired_family_errors(full).to_csv(DATA / "paired_family_errors.csv")
    examples(full)


if __name__ == "__main__":
    main()

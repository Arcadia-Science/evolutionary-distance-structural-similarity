"""Eight-panel recovery comparison across distance inputs and recovery targets."""

import hashlib
import json
from pathlib import Path

import matplotlib
from arcadia_plot_style import AEGEAN, CINNABAR, LAPIS
from publication_figures import figure_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arcadia_plot_style import (
    BACKGROUND,
    BARK,
    CHATEAU,
    RECOVERY_CMAPS,
    RECOVERY_COLORS,
    apply,
)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import LogLocator, NullFormatter
from twilight_plot_context import TWILIGHT_COLOR, write_core_coverage

from twilight_zone_explorer.viz.style import save_figure

ROOT = Path(__file__).resolve().parents[1]


def edges(values):
    values = np.asarray(values)
    mids = np.sqrt(values[:-1] * values[1:])
    return np.r_[values[0] ** 2 / mids[0], mids, values[-1] ** 2 / mids[-1]]


def main():
    folder = ROOT / "results/paired_recovery_comparison"
    provenance = json.loads((folder / "provenance.json").read_text())
    assert (
        provenance["source_sha256"]
        == hashlib.sha256((ROOT / "results/dense_core/fits.parquet").read_bytes()).hexdigest()
    )
    data = pd.read_csv(folder / "cells.csv")
    assert len(data) == 512 and data.beta.eq(0).all()
    target_folder = ROOT / "results/paired_target_comparison"
    target_provenance = json.loads((target_folder / "provenance.json").read_text())
    for path, digest in target_provenance["sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    targets = pd.read_csv(target_folder / "cells.csv")
    assert len(targets) == 512 and targets.beta.eq(0).all()
    coverage = write_core_coverage().sort_values("mean_pw_distance")
    apply()
    fig = plt.figure(figsize=(15, 14.65))
    layout = fig.add_gridspec(
        3,
        5,
        height_ratios=[1, 1, 1],
        width_ratios=[1, 1, 0.045, 1, 0.045],
        left=0.12,
        right=0.94,
        bottom=0.11,
        top=0.926,
        wspace=0.48,
        hspace=0.42,
    )
    heatmap_axes = []
    cmap = LinearSegmentedColormap.from_list(
        "paired_loss",
        [
            (0, CINNABAR),
            (0.125, "#CB5A5B"),
            (0.25, "#DC8C8D"),
            (0.375, "#EDC0C1"),
            (0.499, "#FDF1F1"),
            (0.501, "#F3FAFF"),
            (0.625, "#BED5EC"),
            (0.75, "#87AFD9"),
            (0.875, AEGEAN),
            (1, LAPIS),
        ],
        N=257,
    )
    for row, target in enumerate(["initial_rate", "whole_curve"]):
        frame = data[data.target == target]
        target_name = "Initial rate" if row == 0 else "Whole curve"
        recovery_cmap = RECOVERY_CMAPS["slope" if row == 0 else "both"]
        for col, (field, title) in enumerate(
            [
                ("true_recovery_pct", "(true)"),
                ("sequence_recovery_pct", "(sequence)"),
                ("loss_pp", "(A − B)" if row == 0 else "(D − E)"),
            ]
        ):
            ax = fig.add_subplot(layout[row, [0, 1, 3][col]])
            heatmap_axes.append(ax)
            grid = frame.pivot(index="half_distance", columns="mean_pw_distance", values=field)
            assert grid.shape == (16, 16) and grid.notna().all().all()
            mesh = ax.pcolormesh(
                edges(grid.columns),
                edges(grid.index),
                grid,
                cmap=cmap if col == 2 else recovery_cmap,
                vmin=-100 if col == 2 else 0,
                vmax=100,
                shading="flat",
            )
            if col == 2:
                significant = frame[frame.p_holm < 0.05]
                ax.scatter(
                    significant.mean_pw_distance,
                    significant.half_distance,
                    s=12,
                    facecolors=BACKGROUND,
                    edgecolors=BARK,
                    linewidths=0.5,
                )
                loss_mesh = mesh
            if col == 1:
                cb = fig.colorbar(mesh, cax=fig.add_subplot(layout[row, 2]), ticks=[0, 50, 100])
                cb.ax.set_title("Recovery\n(%)", fontsize=9, pad=10)
                cb.ax.yaxis.set_ticks_position("left")
            ax.set(
                xscale="log",
                yscale="log",
                title=title if field == "loss_pp" else f"{target_name} {title}",
            )
            ax.set_xticks([0.1, 1, 10, 100], labels=["0.1", "1", "10", "100"])
            ax.set_yticks([0.1, 1, 10, 100], labels=["0.1", "1", "10", "100"])
            if col > 0:
                ax.tick_params(labelleft=False)
            for axis in [ax.xaxis, ax.yaxis]:
                axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
                axis.set_minor_formatter(NullFormatter())
            ax.text(
                -0.07 if col == 2 else -0.12,
                1.16,
                "ABCDEF"[row * 3 + col],
                transform=ax.transAxes,
                fontsize=23,
                color=CHATEAU,
            )
            for tick in ax.get_xticklabels() + ax.get_yticklabels():
                tick.set_fontfamily("Atkinson Hyperlegible Mono")
                tick.set_fontsize(10)
    cb = fig.colorbar(loss_mesh, cax=fig.add_subplot(layout[:2, 4]), ticks=[-100, -50, 0, 50, 100])
    cb.set_label("True − sequence recovery (percentage points)")
    target_cmap = LinearSegmentedColormap.from_list(
        "target_difference", [RECOVERY_COLORS["both"], BACKGROUND, RECOVERY_COLORS["slope"]], N=257
    )
    for col, predictor in enumerate(["true", "sequence"]):
        frame = targets[targets.predictor == predictor]
        grid = frame.pivot(
            index="half_distance", columns="mean_pw_distance", values="difference_pp"
        )
        assert grid.shape == (16, 16) and grid.notna().all().all()
        # Verify that the saved paired contrasts match the displayed recovery panels.
        recovery = data.pivot(
            index=["half_distance", "mean_pw_distance"],
            columns="target",
            values=f"{predictor}_recovery_pct",
        )
        expected = recovery.initial_rate - recovery.whole_curve
        np.testing.assert_allclose(grid.stack().sort_index(), expected.sort_index(), atol=1e-12)
        ax = fig.add_subplot(layout[2, col])
        heatmap_axes.append(ax)
        mesh = ax.pcolormesh(
            edges(grid.columns),
            edges(grid.index),
            grid,
            cmap=target_cmap,
            vmin=-100,
            vmax=100,
            shading="flat",
        )
        significant = frame[frame.p_holm < 0.05]
        ax.scatter(
            significant.mean_pw_distance,
            significant.half_distance,
            s=12,
            facecolors=BACKGROUND,
            edgecolors=BARK,
            linewidths=0.5,
        )
        ax.set(
            xscale="log",
            yscale="log",
            title=["(A − D)", "(B − E)"][col],
        )
        ax.set_xticks([0.1, 1, 10, 100], labels=["0.1", "1", "10", "100"])
        ax.set_yticks([0.1, 1, 10, 100], labels=["0.1", "1", "10", "100"])
        if col > 0:
            ax.tick_params(labelleft=False)
        for axis in [ax.xaxis, ax.yaxis]:
            axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            axis.set_minor_formatter(NullFormatter())
        ax.text(-0.12, 1.16, "GH"[col], transform=ax.transAxes, fontsize=23, color=CHATEAU)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontfamily("Atkinson Hyperlegible Mono")
            tick.set_fontsize(10)
    cb = fig.colorbar(mesh, cax=fig.add_subplot(layout[2, 2]), ticks=[-100, -50, 0, 50, 100])
    cb.set_label("Initial − whole recovery (percentage points)")
    strip_cmap = LinearSegmentedColormap.from_list(
        "twilight_pair_fraction", [BACKGROUND, TWILIGHT_COLOR]
    )
    for ax in heatmap_axes:
        # An aligned marginal bar keeps pair composition separate from recovery cells.
        strip = ax.inset_axes([0, -0.032, 1, 0.025])
        strip_mesh = strip.pcolormesh(
            edges(coverage.mean_pw_distance),
            [0, 1],
            [100 * coverage.mean_twilight_fraction.to_numpy()],
            cmap=strip_cmap,
            vmin=0,
            vmax=100,
            shading="flat",
        )
        strip.set(xscale="log", xlim=ax.get_xlim())
        strip.set_axis_off()
        ax.tick_params(axis="x", which="major", pad=8)
    # One key occupies the unused third-column space beside G/H.
    legend_box = layout[2, 3].get_position(fig)
    # Include the unused right-hand colour-scale slot in the legend area.
    legend_center_x = (legend_box.x0 + 0.99) / 2
    legend_center_y = legend_box.y0 + legend_box.height / 2
    legend_ax = fig.add_axes(
        [
            legend_center_x - (legend_box.width - 0.04) / 2,
            legend_center_y + 0.027,
            legend_box.width - 0.04,
            0.012,
        ]
    )
    cb = fig.colorbar(strip_mesh, cax=legend_ax, orientation="horizontal", ticks=[0, 50, 100])
    cb.ax.set_title("Pairs with 20–35% identity (%)", fontsize=11, pad=12)
    cb.ax.tick_params(labelsize=10)
    fig.supylabel("Evolutionary distance to expected TM-score 0.7 (substitutions/site)", x=0.025)
    fig.supxlabel("Known mean pairwise evolutionary distance (substitutions/site)", y=0.035)
    save_figure(fig, figure_path("dense_recovery"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

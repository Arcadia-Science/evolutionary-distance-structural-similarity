"""Compare saved sampling recovery across fitting strategies."""

import os
from pathlib import Path

import matplotlib
from publication_figures import figure_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from arcadia_plot_style import BACKGROUND, BARK, apply, finish
from matplotlib.lines import Line2D
from report_separate_group_recovery import recovery_summary

from twilight_zone_explorer.viz.style import save_figure


def main():
    apply()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.91, bottom=0.23, top=0.91, hspace=0.48, wspace=0.42)
    recovery_summary(fig, axes)
    for row in range(2):
        for col in range(2):
            ax = axes[row, col]
            for text in list(ax.texts):
                if text.get_text() in "ABCD" and len(text.get_text()) == 1:
                    text.remove()
            target = "Initial rate" if row % 2 == 0 else "Whole curve"
            ax.set_title(
                f"{target} " + ("(true)" if col == 0 else "(sequence)"),
                fontsize=11,
            )
            ax.set(xlim=(6, 34), ylim=(0, 100), xticks=[8, 16, 24, 32], yticks=[0, 50, 100])
            ax.tick_params(labelbottom=True)
    finish(fig)
    fig.supylabel("Recovery (%)", x=0.025)
    fig.supxlabel("Proteins sampled from each 32-member reference family", y=0.145)
    handles = [
        Line2D(
            [],
            [],
            color=BARK,
            marker=marker,
            ls=style,
            markerfacecolor=BARK if marker == "o" else BACKGROUND,
            lw=1.6,
            label=label,
        )
        for marker, style, label in [
            ("o", "-", "All sampled pairs"),
            ("s", "--", "Pooled within-group pairs"),
            ("^", ":", "Separate groups: equal weight"),
            ("D", "-.", "Separate groups: protein weight"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=2,
        fontsize=10,
        frameon=False,
        handlelength=4.5,
    )
    save_figure(
        fig,
        Path(os.environ.get("TZE_GROUPING_FIGURES", str(figure_path("sampling_recovery").parent)))
        / figure_path("sampling_recovery").name,
        dpi=180,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

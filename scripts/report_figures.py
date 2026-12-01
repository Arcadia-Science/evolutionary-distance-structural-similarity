"""Shared heatmap layout helpers for the retained recovery figures."""

import matplotlib

matplotlib.use("Agg")
from arcadia_plot_style import (
    BLUES,
    apply,
    finish,
    structural_speed_labels,
    style_publication_text,
)

apply()

BETAS = [-1.9, -1.5, -0.75, 0, 2, 10]
NAMES = [
    "Most uneven",
    "More uneven",
    "Intermediate",
    "Original regime",
    "More even",
    "Most even tested",
]


def heat(ax, df, metric, title, percentage=True, maximum=100, cmap=BLUES, show_speed=True):
    p = df.pivot(index="half_distance", columns="mean_pw_distance", values=metric).sort_index()
    im = ax.pcolormesh(
        p.columns.to_numpy(),
        p.index.to_numpy(),
        p.to_numpy() * (100 if percentage else 1),
        shading="nearest",
        vmin=0,
        vmax=maximum,
        cmap=cmap,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.1, 1, 10, 100], labels=["0.1", "1", "10", "100"])
    ax.tick_params(axis="y", which="major", left=True, labelleft=True)
    ax.set_xlabel("Mean pairwise evolutionary distance\n(substitutions/site)")
    ax.set_ylabel("Evolutionary distance to\nexpected TM-score 0.7\n(substitutions/site)")
    ax.set_title(title, fontsize=12)
    if show_speed:
        structural_speed_labels(ax)
    elif not ax.get_subplotspec().is_first_col():
        ax.set_ylabel("")
    return im


def finish_recovery_axes(fig, axes):
    """Use explicit decade ticks and one closely spaced label for recovery grids."""
    for ax in axes.flat:
        ax.set_xlabel("")
        ax.set_xticks([0.1, 1, 10, 100], labels=["0.1", "1", "10", "100"])
        ax.tick_params(axis="x", which="major", bottom=True, labelbottom=True)
    fig.supxlabel("Mean pairwise evolutionary distance (substitutions/site)", fontsize=15)
    finish(fig)
    for ax in axes.flat:
        for text in ax.texts:
            if len(text.get_text()) == 1 and text.get_text().isupper():
                text.set_position((-0.16, 1.20))
        if not ax.get_subplotspec().is_first_col():
            ax.tick_params(labelleft=False)
    style_publication_text(fig)

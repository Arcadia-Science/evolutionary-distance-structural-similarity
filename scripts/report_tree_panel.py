"""Static tree examples and matched pair-distance distributions from saved trees."""

from pathlib import Path

import matplotlib
from publication_figures import figure_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arcadia_plot_style import BETA_COLORS, INK, apply, finish
from Bio import Phylo
from study_tree_figures import draw, layout

from twilight_zone_explorer.viz.style import save_figure

ROOT = Path(__file__).resolve().parents[1]


def main():
    apply()
    names = ["minus1p9", "minus1p5", "minus0p75", "core", "plus2", "plus10"]
    betas = [-1.9, -1.5, -0.75, 0, 2, 10]
    trees = [
        (
            beta,
            Phylo.read(
                ROOT
                / "results/study_consolidation"
                / f'example_{name}{"" if rep == 0 else f"_rep{rep}"}.nwk',
                "newick",
            ),
        )
        for beta, name in zip(betas, names, strict=True)
        for rep in [1 if beta == 0 else 0]
    ]
    maximum = max(max(layout(t)[1].values()) for _, t in trees) * 1.05
    fig = plt.figure(figsize=(1000 / 96, 850 / 96), layout="constrained")
    fig.get_layout_engine().set(rect=(0.05, 0, 0.95, 1))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    tops = [fig.add_subplot(grid[0, col]) for col in range(3)]
    for ax, index in zip(tops, [0, 3, 5], strict=True):
        beta, tree = trees[index]
        draw(ax, tree, maximum, color=BETA_COLORS[beta])
        ax.set_title(rf"$\beta$ = {beta:g}")
        ax.set_xlabel("Evolutionary distance\n(substitutions/site)")
    bottom = fig.add_subplot(grid[1, :2])
    spread = fig.add_subplot(grid[1, 2])
    pair_maximum = 0
    for beta, tree in trees:
        tips = tree.get_terminals()
        distances = np.sort(
            [tree.distance(a, b) for i, a in enumerate(tips) for b in tips[i + 1 :]]
        )
        pair_maximum = max(pair_maximum, distances[-1])
        bottom.step(
            distances,
            np.arange(1, 497) / 496,
            where="post",
            color=BETA_COLORS[beta],
            lw=1.3,
            alpha=1,
        )
    bottom.set_xlim(0, np.ceil(pair_maximum))
    bottom.set_xticks(np.arange(0, np.ceil(pair_maximum) + 1, 2))
    bottom.axvline(2.5, color="black", ls=":", lw=1)
    bottom.annotate(
        "Shared\nmean",
        (2.5, 0.03),
        xycoords=("data", "axes fraction"),
        xytext=(7, 42),
        textcoords="offset points",
        va="bottom",
        fontsize=9,
    )
    bottom.set(
        xlabel="Pairwise evolutionary distance (substitutions/site)",
        ylabel="Fraction of pairs at or below this distance",
    )
    from matplotlib.lines import Line2D

    bottom.legend(
        handles=[
            Line2D([], [], color=BETA_COLORS[b], lw=2.6, label=rf"$\beta$ = {b:g}")
            for b in reversed(betas)
        ],
        ncol=2,
        loc="lower right",
        fontsize=9,
    )
    # Reuse Figure 8's absolute pair distances at mean distance 2.5 (panel B).
    pairs = pd.read_parquet(ROOT / "results/distance_spread/plotted_pair_distances.parquet")
    subset = pairs[pairs.depth_index.eq(8)]
    assert set(subset.beta) == set(betas)
    families = subset.groupby(["beta", "parent_id"]).true_distance
    assert len(families) == 300 and families.size().eq(496).all()
    means = families.mean()
    np.testing.assert_allclose(means, means.iloc[0], rtol=1e-6)
    assert f"{means.iloc[0]:.2f}" == "2.50"
    for i, beta in enumerate(betas):
        values = subset.loc[subset.beta.eq(beta), "true_distance"].to_numpy()
        assert len(values) == 50 * 496 and np.isfinite(values).all()
        color = BETA_COLORS[beta]
        spread.boxplot(
            [values],
            positions=[i],
            widths=0.42,
            whis=(0, 100),
            showfliers=False,
            patch_artist=True,
            manage_ticks=False,
            boxprops=dict(facecolor=color, alpha=0.65, edgecolor=INK, linewidth=0.8),
            medianprops=dict(color=INK, linewidth=1.4),
            whiskerprops=dict(color=INK, linewidth=0.8),
            capprops=dict(color=INK, linewidth=0.8),
        )
    spread.axhline(means.iloc[0], color=INK, ls=":", lw=0.8)
    spread.set_xticks(range(6), [f"{b:g}" for b in betas])
    spread.tick_params(axis="x", labelrotation=90)
    spread.set(
        xlabel=r"Tree-generation $\beta$",
        ylabel="Pairwise evolutionary distance\n(substitutions/site)",
        title="50 families per regime",
        xlim=(-0.55, 5.55),
        ylim=(0, subset.true_distance.max() * 1.06),
    )
    finish(fig)
    for ax in tops[1:]:
        ax.texts[-1].remove()
    bottom.texts[-1].set_text("B")
    spread.texts[-1].set_text("C")
    from matplotlib.transforms import Bbox, blended_transform_factory

    for ax in [tops[0], bottom]:
        label = ax.texts[-1]
        label.set_transform(blended_transform_factory(fig.transFigure, ax.transAxes))
        label.set_x(0.03)
        label.set_y(1.02)
        label.set_in_layout(False)

    # Preserve the same physical evolutionary-distance scale in A and B.
    def distance_scaled_position(ax, renderer):
        top = tops[0].get_position()
        original = ax.get_position(original=True)
        width = top.width * np.diff(ax.get_xlim())[0] / maximum
        return Bbox.from_bounds(original.x0, original.y0, width, original.height)

    bottom.set_axes_locator(distance_scaled_position)
    save_figure(fig, figure_path("six_trees"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

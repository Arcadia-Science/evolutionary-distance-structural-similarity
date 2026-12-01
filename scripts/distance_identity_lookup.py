"""Tabulate model-expected pair identity at the 16 dense-grid distance values.

These are q(d) values for individual pairs, not mean identities of trees whose
mean pairwise distance equals d. No trees or sequences are simulated.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from arcadia_plot_style import BARK, INK, TAUPE, apply
from publication_figures import figure_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from twilight_plot_context import mark_expected_twilight

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.substitution import MODEL_VERSION, expected_identity, q_floor
from twilight_zone_explorer.viz.style import save_figure

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg = load_config(ROOT / "config/dense_core.yaml")
    model = dict(
        matrix=cfg.substitution.matrix,
        alpha=cfg.substitution.gamma_alpha[0],
        p_inv=cfg.substitution.p_inv[0],
    )
    distances = cfg.tree_axes.mean_pw_distance
    table = pd.DataFrame(
        {
            "pairwise_distance": distances,
            "expected_identity": expected_identity(distances, **model),
        }
    )
    dest = ROOT / "results/distance_identity_lookup"
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest / "lookup.csv", index=False)
    (dest / "method.json").write_text(
        json.dumps(
            dict(
                model_version=MODEL_VERSION,
                config_hash=cfg.config_hash,
                **model,
                identity_floor=q_floor(model["matrix"], model["p_inv"]),
                interpretation="Expected identity for a single pair at d, not mean family identity",
            ),
            indent=2,
        )
        + "\n"
    )
    apply()
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    dense = np.geomspace(distances[0], distances[-1], 600)
    ax.plot(dense, 100 * expected_identity(dense, **model), color=BARK, linewidth=2)
    ax.scatter(distances, 100 * table.expected_identity, color=BARK, s=28, zorder=3)
    for index, row in enumerate(table.itertuples()):
        ax.annotate(
            f"{100 * row.expected_identity:.1f}%",
            (row.pairwise_distance, 100 * row.expected_identity),
            xytext=(0, 19 if index % 2 == 0 else (-27 if row.expected_identity >= 0.20 else 43)),
            textcoords="offset points",
            ha="left" if index == 0 else "center",
            fontsize=9,
            arrowprops={
                "arrowstyle": "-",
                "linestyle": "-",
                "linewidth": 0.9,
                "color": INK,
                "shrinkA": 3,
                "shrinkB": 4,
            },
        )
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10, 100], labels=["0.1", "1", "10", "100"])
    ax.xaxis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_ylim(-3, 109)
    ax.set_xlim(distances[0] / 1.2, distances[-1] * 1.2)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(100))
    ax.set_xlabel("Pairwise evolutionary distance (substitutions/site)")
    ax.set_ylabel("Expected sequence identity")
    ax.grid(axis="y", color=TAUPE, linewidth=0.5, zorder=0)
    mark_expected_twilight(ax, y=0.55)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily("Atkinson Hyperlegible Mono")
        tick.set_fontsize(10)
    output_path = figure_path("distance_identity")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path, dpi=160)
    plt.close(fig)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

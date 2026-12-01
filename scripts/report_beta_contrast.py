"""Independent-family beta endpoint contrasts from saved sequence-distance fits."""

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
from arcadia_plot_style import BACKGROUND, BARK, apply
from matplotlib.colors import LinearSegmentedColormap
from paired_recovery_comparison import prepare_pairs
from report_figures import finish_recovery_axes, heat
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

from twilight_zone_explorer.viz.style import save_figure

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/beta_endpoint_comparison"


def main():
    apply()
    DEST.mkdir(exist_ok=True)
    cohorts, sources = {}, {}
    for beta, folder in [(-1.9, "minus1p9"), (10, "plus10")]:
        path = ROOT / f"results/dense_topology/{folder}/fits.parquet"
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        fits = pd.read_parquet(path)
        assert fits.beta.eq(beta).all()
        cohorts[beta] = prepare_pairs(fits)
    rows = []
    for (depth, half), low in cohorts[-1.9].groupby(["depth_index", "half_index"]):
        high = cohorts[10].query("depth_index == @depth and half_index == @half")
        assert len(low) == len(high) == 50
        assert low.replicate.nunique() == high.replicate.nunique() == 50
        for field in ["mean_pw_distance", "half_distance"]:
            assert low[field].nunique() == high[field].nunique() == 1
            assert np.isclose(low[field].iloc[0], high[field].iloc[0])
        for target in ["initial_rate", "whole_curve"]:
            a, b = int(low[target + "_sequence"].sum()), int(high[target + "_sequence"].sum())
            table = [[a, 50 - a], [b, 50 - b]]
            p = float(fisher_exact(table, alternative="two-sided").pvalue)
            rows.append(
                dict(
                    depth_index=depth,
                    half_index=half,
                    target=target,
                    mean_pw_distance=low.mean_pw_distance.iloc[0],
                    half_distance=low.half_distance.iloc[0],
                    beta_low=-1.9,
                    beta_high=10,
                    n_low=50,
                    n_high=50,
                    successes_low=a,
                    successes_high=b,
                    recovery_low_pct=2 * a,
                    recovery_high_pct=2 * b,
                    difference_pp=2 * (a - b),
                    p_exact=p,
                )
            )
    cells = pd.DataFrame(rows)
    assert len(cells) == 512
    cells["p_holm"] = multipletests(cells.p_exact, method="holm")[1]
    summary = pd.read_csv(ROOT / "results/dense_topology/summary.csv")
    for target, metric in [
        ("initial_rate", "slope__accuracy_25pct"),
        ("whole_curve", "both__accuracy_25pct"),
    ]:
        for beta, column in [(-1.9, "recovery_low_pct"), (10, "recovery_high_pct")]:
            check = cells[cells.target == target].merge(
                summary[(summary.beta == beta) & (summary.predictor == "inferred")],
                on=["mean_pw_distance", "half_distance"],
                validate="one_to_one",
            )
            np.testing.assert_allclose(check[column], 100 * check[metric], atol=1e-10)
    cells.to_csv(DEST / "cells.csv", index=False)
    (DEST / "provenance.json").write_text(
        json.dumps(
            dict(
                sources=sources,
                tests=512,
                test="two-sided Fisher exact test of independent proportions",
                correction="Holm jointly over 256 cells x 2 targets",
                predictor="sequence-estimated",
                sign="beta -1.9 minus beta 10",
                dependence=(
                    "Families independent across beta; structural timings and recovery "
                    "targets reuse families within each beta and mean distance."
                ),
            ),
            indent=2,
        )
        + "\n"
    )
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
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 5.8), layout="constrained", sharex=True, sharey=True
    )
    for ax, target, title in zip(
        axes, ["initial_rate", "whole_curve"], ["Initial rate", "Whole curve"], strict=True
    ):
        frame = cells[cells.target == target]
        mesh = heat(
            ax, frame, "difference_pp", title, percentage=False, cmap=cmap, show_speed=False
        )
        mesh.set_clim(-100, 100)
        sig = frame[frame.p_holm < 0.05]
        ax.scatter(
            sig.mean_pw_distance,
            sig.half_distance,
            s=18,
            facecolors=BACKGROUND,
            edgecolors=BARK,
            linewidths=0.6,
        )
    fig.colorbar(
        mesh,
        ax=axes,
        ticks=[-100, -50, 0, 50, 100],
        label=r"Recovery: $\beta$ −1.9 minus $\beta$ 10 (percentage points)",
    )
    finish_recovery_axes(fig, axes.reshape(1, 2))
    save_figure(fig, figure_path("beta_contrast"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Three matched recovery views and paired tests from saved sequence-distance fits."""

import hashlib
import json
from pathlib import Path

import matplotlib
from publication_figures import figure_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arcadia_plot_style import (
    BACKGROUND,
    BARK,
    BETA_COLORS,
    RECOVERY_CMAPS,
    RECOVERY_COLORS,
    apply,
    render_figure_colors,
)
from matplotlib.colors import LinearSegmentedColormap
from paired_recovery_comparison import prepare_pairs
from paired_target_comparison import target_statistics
from report_figures import BETAS, NAMES, finish_recovery_axes, heat
from statsmodels.stats.multitest import multipletests

from twilight_zone_explorer.viz.style import save_figure

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/topology_target_comparison"


def main():
    apply()
    DEST.mkdir(exist_ok=True)
    rows, sources = [], {}
    folders = [
        "dense_topology/minus1p9",
        "dense_topology/minus1p5",
        "dense_topology/minus0p75",
        "dense_core",
        "dense_topology/plus2",
        "dense_topology/plus10",
    ]
    for beta, folder in zip(BETAS, folders, strict=True):
        source = ROOT / "results" / folder / "fits.parquet"
        sources[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
        fits = pd.read_parquet(source)
        assert fits.beta.eq(beta).all()
        paired = prepare_pairs(fits)
        for (depth, half), cell in paired.groupby(["depth_index", "half_index"]):
            assert len(cell) == 50 and cell.replicate.nunique() == 50
            rows.append(
                dict(
                    beta=beta,
                    depth_index=depth,
                    half_index=half,
                    mean_pw_distance=cell.mean_pw_distance.iloc[0],
                    half_distance=cell.half_distance.iloc[0],
                    **target_statistics(cell.initial_rate_sequence, cell.whole_curve_sequence),
                )
            )
    cells = pd.DataFrame(rows)
    assert len(cells) == 1536
    cells["p_holm"] = multipletests(cells.p_exact, method="holm")[1]
    summary = pd.read_csv(ROOT / "results/dense_topology/summary.csv")
    for target, metric in [
        ("initial_recovery_pct", "slope__accuracy_25pct"),
        ("whole_recovery_pct", "both__accuracy_25pct"),
    ]:
        check = cells.merge(
            summary[summary.predictor == "inferred"],
            on=["beta", "mean_pw_distance", "half_distance"],
            validate="one_to_one",
        )
        np.testing.assert_allclose(check[target], 100 * check[metric], atol=1e-10)
    cells.to_csv(DEST / "cells.csv", index=False)
    (DEST / "provenance.json").write_text(
        json.dumps(
            dict(
                sources=sources,
                tests=1536,
                predictor="sequence-estimated",
                correction="Holm across all six regimes and 256 cells per regime",
                test="two-sided exact McNemar",
                sign="initial-rate minus whole-curve recovery",
            ),
            indent=2,
        )
        + "\n"
    )
    cmap = LinearSegmentedColormap.from_list(
        "target_difference", [RECOVERY_COLORS["both"], BACKGROUND, RECOVERY_COLORS["slope"]]
    )
    for metric, name, color, label in [
        (
            "difference_pp",
            "target_difference",
            cmap,
            "Initial − whole recovery (percentage points)",
        ),
        (
            "initial_recovery_pct",
            None,
            RECOVERY_CMAPS["slope"],
            "Initial-rate recovery (%)",
        ),
        ("whole_recovery_pct", "whole_curve", RECOVERY_CMAPS["both"], "Whole-curve recovery (%)"),
    ]:
        fig, axes = plt.subplots(
            2, 3, figsize=(10, 9.5), layout="constrained", sharex=True, sharey=True
        )
        for ax, beta, title in zip(axes.flat, BETAS, NAMES, strict=True):
            frame = cells[cells.beta == beta]
            im = heat(ax, frame, metric, title, percentage=False, cmap=color, show_speed=False)
            if metric == "difference_pp":
                im.set_clim(-100, 100)
                significant = frame[frame.p_holm < 0.05]
                ax.scatter(
                    significant.mean_pw_distance,
                    significant.half_distance,
                    s=12,
                    facecolors=BACKGROUND,
                    edgecolors=BARK,
                    linewidths=0.5,
                )
            ax.set_title(f"{title}\n$\\beta$ = {beta:g}", fontsize=10, pad=15)
            ax.plot(
                [0.1, 0.9],
                [1.025, 1.025],
                transform=ax.transAxes,
                color=BETA_COLORS[beta],
                lw=4,
                clip_on=False,
            )
        fig.colorbar(
            im,
            ax=axes,
            ticks=[-100, -50, 0, 50, 100] if metric == "difference_pp" else [0, 25, 50, 75, 100],
            label=label,
        )
        fig._publication_layout_group = "topology_recovery_views"
        finish_recovery_axes(fig, axes)
        save_figure(fig, figure_path("topology_slope", view=name), dpi=180)
        plt.close(fig)


def component(root=ROOT):
    """Interactive BETAHEATMAPS, drawn from the same cell table as the static views."""
    cells = pd.read_csv(root / "results/topology_target_comparison/cells.csv")
    assert len(cells) == 1536
    first = cells[cells.beta == BETAS[0]]
    d = first.groupby("depth_index").mean_pw_distance.first().sort_index()
    h = first.groupby("half_index").half_distance.first().sort_index()
    assert list(d.index) == list(range(16)) and list(h.index) == list(range(16))

    def grid(frame, column, convert):
        table = frame.pivot(index="half_index", columns="depth_index", values=column)
        return [[convert(v) for v in row] for row in table.sort_index().to_numpy()]

    def integer(value):
        assert abs(value - round(value)) < 1e-9, value
        return int(round(value))

    panels = []
    for beta, name in zip(BETAS, NAMES, strict=True):
        frame = cells[cells.beta == beta]
        assert len(frame) == 256
        for index, column, shared in [
            ("depth_index", "mean_pw_distance", d),
            ("half_index", "half_distance", h),
        ]:
            values = frame.groupby(index)[column].agg(["min", "max"]).sort_index()
            np.testing.assert_allclose(values["min"], shared, rtol=1e-12)
            np.testing.assert_allclose(values["max"], shared, rtol=1e-12)
        panels.append(
            dict(
                name=name,
                beta=f"{beta:g}",
                color=BETA_COLORS[beta],
                initial=grid(frame, "initial_recovery_pct", integer),
                whole=grid(frame, "whole_recovery_pct", integer),
                difference=grid(frame, "difference_pp", integer),
                ci_low=grid(frame, "ci_low_pp", lambda v: round(float(v), 1)),
                ci_high=grid(frame, "ci_high_pp", lambda v: round(float(v), 1)),
                p_holm=grid(frame, "p_holm", float),
                significant=grid(frame, "p_holm", lambda v: bool(v < 0.05)),
            )
        )
    summary = {
        "initial": "Accurate initial-rate recovery spans a broader range of tested conditions "
        "at β = −1.9 than at β = 10.",
        "whole": "Whole-curve recovery varies less across regimes than initial-rate recovery.",
        "difference": "Initial-rate minus whole-curve recovery in percentage points; circles "
        "mark significant paired differences after correction for multiple comparisons.",
    }
    views = {}
    for key, title, label, ticks, description in [
        (
            "initial",
            "Initial rate",
            "Initial-rate recovery (%)",
            [0, 25, 50, 75, 100],
            "Initial-rate recovery across six tree regimes using sequence-estimated distances.",
        ),
        (
            "whole",
            "Whole curve",
            "Whole-curve recovery (%)",
            [0, 25, 50, 75, 100],
            "Whole-curve recovery across six tree regimes using sequence-estimated distances.",
        ),
        (
            "difference",
            "Difference test",
            "Initial − whole recovery (percentage points)",
            [-100, -50, 0, 50, 100],
            "Initial-rate minus whole-curve recovery in percentage points. Circles mark "
            "significant paired differences after correction for multiple comparisons.",
        ),
    ]:
        views[key] = dict(
            label=label,
            ticks=ticks,
            description=description,
            aria=f"{title} across six β regimes, one panel per regime. {summary[key]} "
            "Mean pairwise evolutionary distance is on the horizontal axis; halfway distance is "
            "on the vertical axis, both logarithmic and in substitutions per site. Each cell "
            "uses 50 families. The six regimes range from beta minus 1.9 to beta 10.",
        )
    payload = dict(d=d.tolist(), h=h.tolist(), panels=panels, views=views)
    template = (root / "scripts/figure_templates/topology-recovery.html").read_text()
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return render_figure_colors(template.replace("@@DATA@@", data))


if __name__ == "__main__":
    main()

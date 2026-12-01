"""Plot all saved matched noise controls without simulations or refitting."""

from pathlib import Path

import matplotlib
from arcadia_plot_style import BACKGROUND, INK
from publication_figures import figure_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arcadia_plot_style import CHATEAU, RECOVERY_COLORS, apply
from matplotlib.lines import Line2D
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]


def main():
    fits = pd.read_parquet(ROOT / "results/matched_controls/fits.parquet")
    assert not fits.duplicated(["cell_id", "replicate", "predictor", "response"]).any()
    assert fits.groupby(["cell_id", "replicate"]).size().eq(9).all()
    assert fits.groupby("cell_id").replicate.nunique().eq(150).all()
    fits["initial"] = fits.converged & fits.target__slope__relative_error.abs().le(0.25)
    fits["whole"] = fits.both_parameters_25pct.astype(bool)
    rows, contrasts = [], []
    rng = np.random.default_rng(20261006)
    for (cell, predictor), group in fits.groupby(["cell_id", "predictor"]):
        base = dict(
            cell_id=int(cell),
            predictor=predictor,
            mean_distance=float(group.mean_pw_distance.iloc[0]),
            h=float(np.log(2) / group.k.iloc[0]),
            n=150,
        )
        for target in ["initial", "whole"]:
            table = group.pivot(index="replicate", columns="response", values=target)
            assert not table.isna().any().any()
            for response in table:
                count = int(table[response].sum())
                p = count / 150
                z = norm.ppf(0.975)
                den = 1 + z * z / 150
                centre = (p + z * z / 300) / den
                half = z * np.sqrt(p * (1 - p) / 150 + z * z / (4 * 150**2)) / den
                rows.append(
                    dict(
                        **base,
                        target=target,
                        response=response,
                        successes=count,
                        recovery_pct=100 * p,
                        low=100 * (centre - half),
                        high=100 * (centre + half),
                    )
                )
            for reference, treatment in [
                ("clean", "noisy_unclipped"),
                ("noisy_unclipped", "noisy_clipped"),
                ("clean", "noisy_clipped"),
            ]:
                delta = (
                    table[reference].astype(float).to_numpy()
                    - table[treatment].astype(float).to_numpy()
                )
                boot = delta[rng.integers(0, 150, (10000, 150))].mean(axis=1) * 100
                contrasts.append(
                    dict(
                        **base,
                        target=target,
                        reference=reference,
                        treatment=treatment,
                        loss_pp=100 * delta.mean(),
                        low=float(np.quantile(boot, 0.025)),
                        high=float(np.quantile(boot, 0.975)),
                    )
                )
    summary = pd.DataFrame(rows)
    dest = ROOT / "results/noise_sensitivity"
    dest.mkdir(exist_ok=True)
    summary.to_csv(dest / "recovery.csv", index=False)
    pd.DataFrame(contrasts).to_csv(dest / "paired_changes.csv", index=False)
    apply()
    fig, axes = plt.subplots(2, 3, figsize=(1000 / 96, 820 / 96), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.88, bottom=0.24, wspace=0.22, hspace=0.55)
    responses = ["clean", "noisy_unclipped", "noisy_clipped"]
    for row, h in enumerate(sorted(summary.h.unique())):
        for col, d in enumerate([5.0, 20.0, 40.0]):
            ax = axes[row, col]
            for pi, predictor in enumerate(["true", "sampled_inverse"]):
                for ti, target in enumerate(["initial", "whole"]):
                    g = (
                        summary[
                            (summary.h == h)
                            & (summary.mean_distance == d)
                            & (summary.predictor == predictor)
                            & (summary.target == target)
                        ]
                        .set_index("response")
                        .loc[responses]
                    )
                    offset = (pi * 2 + ti - 1.5) * 0.055
                    x = np.arange(3) + offset
                    y = g.recovery_pct.to_numpy()
                    color = RECOVERY_COLORS["slope" if target == "initial" else "both"]
                    ax.errorbar(
                        x,
                        y,
                        yerr=np.maximum(
                            0, np.vstack([y - g.low.to_numpy(), g.high.to_numpy() - y])
                        ),
                        color=color,
                        linestyle="-" if pi == 0 else "--",
                        marker="o" if ti == 0 else "s",
                        markerfacecolor=color if pi == 0 else BACKGROUND,
                        linewidth=1.6,
                        markersize=5,
                        capsize=2,
                    )
            ax.set_title(f"D = {d:g}    h = {h:.2f}", pad=12)
            ax.text(
                -0.16,
                1.08,
                chr(65 + row * 3 + col),
                transform=ax.transAxes,
                fontsize=23,
                color=CHATEAU,
            )
            ax.set_xticks(range(3), ["No noise", "Noise", "Noise\n+ clipping"])
            ax.tick_params(axis="x", labelsize=10)
            ax.set_xlim(-0.28, 2.28)
            ax.set_ylim(-4, 104)
            ax.set_yticks(range(0, 101, 25))
            ax.grid(axis="y", alpha=0.15)
            if col == 0:
                ax.set_ylabel("Recovery (%)")
    handles = [
        Line2D([], [], color=RECOVERY_COLORS["slope"], marker="o", label="Initial rate"),
        Line2D([], [], color=RECOVERY_COLORS["both"], marker="s", label="Whole curve"),
        Line2D(
            [],
            [],
            color=INK,
            marker="o",
            markerfacecolor=INK,
            label="True distances",
        ),
        Line2D(
            [],
            [],
            color=INK,
            linestyle="--",
            marker="o",
            markerfacecolor=BACKGROUND,
            label="Sequence-estimated distances",
        ),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=2)
    from standardize_report_figures import EXPORT_DPI, record_dimensions, reflow

    reflow(fig, figure_path("noise_sensitivity").stem)
    record_dimensions(fig, figure_path("noise_sensitivity").stem)
    out = figure_path("noise_sensitivity").with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ["svg", "pdf", "png"]:
        fig.savefig(out.with_suffix("." + suffix), dpi=EXPORT_DPI, bbox_inches=None)
    plt.close(fig)
    print("Saved six-condition noise figure and recovery/paired-change tables.")


if __name__ == "__main__":
    main()

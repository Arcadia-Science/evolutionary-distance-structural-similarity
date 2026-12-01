"""Power-surface figures: the heatmap, the attenuation curve, and the horizon scatter."""

import textwrap
from pathlib import Path

import matplotlib

from twilight_zone_explorer.viz.style import save_figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import style  # noqa: E402


def _wrap(text: str, width: int = 72) -> str:
    """Wrap a long title instead of letting it stretch the figure.

    ``bbox_inches="tight"`` grows the canvas to fit the title, so a long one silently
    squashes the plot it is describing.
    """
    return "\n".join(textwrap.wrap(text, width)) or text


def _fmt_key(key) -> str:
    return ", ".join(str(k) for k in key) if isinstance(key, tuple) else str(key)


def _spread_labels(
    ys: list[float], min_gap: float, limits: tuple[float, float] | None = None
) -> list[float]:
    """Nudge label positions apart so direct labels stay legible when series converge.

    Direct labels are not decoration here: three of the categorical slots fall below 3:1
    contrast against the chart surface, so the palette's contrast check obliges visible
    labels. Overlapping labels would forfeit that -- and so would labels pushed off the
    top of the axes, which is why the spread is translated back inside ``limits``. Series
    that converge near 1.0 are the common case, and spreading upward alone would push
    most of them out of frame.
    """
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for prev, cur in zip(order, order[1:], strict=False):
        if out[cur] - out[prev] < min_gap:
            out[cur] = out[prev] + min_gap
    if limits is not None and out:
        lo, hi = limits
        if max(out) - min(out) <= hi - lo:
            if max(out) > hi:
                out = [y - (max(out) - hi) for y in out]
            if min(out) < lo:
                out = [y + (lo - min(out)) for y in out]
    return out


def plot_power_heatmap(surface: dict, horizons: dict, title: str, out_path: Path) -> Path:
    """Power over (mean pairwise distance x beta), with the iso-power horizons marked.

    Magnitude on a small grid, so: one-hue sequential ramp plus a value in every cell.
    The cell labels are not decoration -- they are the relief that lets the figure be read
    without relying on colour discrimination, and with a small grid there is room.
    """
    with plt.rc_context(style.RC):
        depths, betas, power = surface["depths"], surface["betas"], surface["power"]
        fig, ax = plt.subplots(figsize=(1.35 * len(betas) + 3.2, 0.62 * len(depths) + 2.4))
        im = ax.imshow(
            power, cmap=style.SEQUENTIAL, vmin=0.0, vmax=1.0, aspect="auto", origin="lower"
        )
        ax.set_xticks(range(len(betas)), [f"{b:g}" for b in betas])
        ax.set_yticks(range(len(depths)), [f"{d:g}" for d in depths])
        ax.set_xlabel("tree shape  β    (comb ← → balanced)")
        ax.set_ylabel("mean pairwise distance (subs/site)")
        ax.set_title(_wrap(title), loc="left", pad=10, fontsize=10)
        ax.grid(False)

        for i in range(len(depths)):
            for j in range(len(betas)):
                v = power[i, j]
                if not np.isfinite(v):
                    continue
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#ffffff" if v > 0.55 else style.TEXT_PRIMARY,
                )

        def to_row(d: float) -> float:
            return float(np.interp(d, depths, np.arange(len(depths))))

        notes = []
        if np.any(horizons.get("disconnected", False)):
            notes.append("disconnected successful ranges: no single horizon reported")
        if np.any(horizons.get("incomplete", False)):
            notes.append("missing cells: horizon unavailable")
        for name, ls in (("inner", ":"), ("outer", "-")):
            ys = [to_row(v) if np.isfinite(v) else np.nan for v in horizons[name]]
            if np.any(np.isfinite(ys)):
                ax.plot(
                    range(len(betas)),
                    ys,
                    ls,
                    color=style.STATUS_CRITICAL,
                    lw=2.0,
                    marker="o",
                    ms=5.0,
                    label=f"{name} horizon (power = {horizons['threshold']:g})",
                )
            n_cens = int(np.sum(horizons.get(f"censored_{name}", np.zeros(len(betas)))))
            if n_cens:
                notes.append(f"no {name} boundary within this grid for {n_cens}/{len(betas)} β")
        if notes:
            # An absent boundary is a result, so say it on the figure rather than leaving
            # the reader to infer it from a missing line.
            ax.annotate(
                "  •  ".join(notes),
                xy=(0, 0),
                xycoords="axes fraction",
                xytext=(0, -58),
                textcoords="offset points",
                color=style.STATUS_CRITICAL,
                fontsize=8.5,
            )
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, fontsize=9)

        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(surface.get("value", "power"), color=style.TEXT_SECONDARY)
        cb.outline.set_visible(False)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path, bbox_inches="tight")
        plt.close(fig)
    return out_path


def plot_power_vs_depth(surface: dict, threshold: float, title: str, out_path: Path) -> Path:
    """Power against depth, one line per beta. The boundary structure lives here."""
    with plt.rc_context(style.RC):
        depths, betas, power = surface["depths"], surface["betas"], surface["power"]
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ends: list[tuple[int, float, float]] = []
        for j, beta in enumerate(betas):
            col = power[:, j]
            ax.plot(depths, col, marker="o", color=style.series_color(j), label=f"β = {beta:g}")
            ok = np.flatnonzero(np.isfinite(col))
            if ok.size:
                ends.append((j, float(depths[ok[-1]]), float(col[ok[-1]])))
        ax.axhline(threshold, color=style.TEXT_MUTED, lw=1.0, ls="--")
        ax.annotate(
            f"power = {threshold:g}",
            (depths[0], threshold),
            textcoords="offset points",
            xytext=(2, 4),
            color=style.TEXT_MUTED,
            fontsize=8.5,
        )
        ax.set_xscale("log")
        ax.set_xlabel("mean pairwise distance (subs/site)")
        ax.set_ylabel(surface.get("value", "power"))
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(_wrap(title), loc="left", pad=10, fontsize=10)
        if ends:
            spread = _spread_labels([e[2] for e in ends], 0.06, limits=(0.0, 1.02))
            for (j, x, _), y in zip(ends, spread, strict=True):
                ax.annotate(
                    f"β = {betas[j]:g}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(8, 0),
                    color=style.series_color(j),
                    fontsize=9,
                    va="center",
                )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, -0.34),
            ncol=min(len(betas), 5),
            fontsize=9,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path, bbox_inches="tight")
        plt.close(fig)
    return out_path


def plot_attenuation(depths_by_beta: dict, truth: float, title: str, out_path: Path) -> Path:
    """Recovered coupling against depth, with the true value as a reference line."""
    with plt.rc_context(style.RC):
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ends = []
        d = np.array([np.nan])
        for j, (beta, (d, mean, sd)) in enumerate(sorted(depths_by_beta.items())):
            c = style.series_color(j)
            ax.plot(d, mean, marker="o", color=c, label=f"β = {beta:g}")
            ax.fill_between(
                d,
                np.asarray(mean) - np.asarray(sd),
                np.asarray(mean) + np.asarray(sd),
                color=c,
                alpha=0.14,
                linewidth=0,
            )
            ends.append((j, beta, float(d[-1]), float(mean[-1])))
        ax.axhline(truth, color=style.TEXT_MUTED, lw=1.0, ls="--")
        ax.annotate(
            "true coupling",
            (d[0], truth),
            textcoords="offset points",
            xytext=(2, 4),
            color=style.TEXT_MUTED,
            fontsize=8.5,
        )
        if ends:
            lo = min(e[3] for e in ends)
            hi = max(e[3] for e in ends)
            gap = max((hi - lo) * 0.12, 1e-6)
            spread = _spread_labels([e[3] for e in ends], gap)
            for (j, beta, x, _), y in zip(ends, spread, strict=True):
                ax.annotate(
                    f"β = {beta:g}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(8, 0),
                    color=style.series_color(j),
                    fontsize=9,
                    va="center",
                )
        ax.set_xscale("log")
        ax.set_xlabel("mean pairwise distance (subs/site)")
        ax.set_ylabel("recovered coupling  dS/dx at x = 0")
        ax.set_title(_wrap(title), loc="left", pad=10, fontsize=10)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=5, fontsize=9)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path, bbox_inches="tight")
        plt.close(fig)
    return out_path


def plot_horizon_scatter(panels: list[dict], title: str, out_path: Path) -> Path:
    """S_obs against d_hat as small multiples over depth -- the horizon, directly.

    Small multiples rather than one overlaid scatter: the point is how the *cloud shape*
    changes with depth, and overlaying three depths in three colours would hide exactly
    that. Each panel shows the generating curve for reference and marks the censoring
    ceiling, where saturated pairs pile up.
    """
    with plt.rc_context(style.RC):
        fig, axes = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 3.5), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, p in zip(axes, panels, strict=True):
            ax.scatter(
                p["x"],
                p["y"],
                s=7,
                color=style.CATEGORICAL[0],
                alpha=0.30,
                linewidths=0,
                rasterized=True,
            )
            if p.get("curve") is not None:
                cx, cy = p["curve"]
                ax.plot(cx, cy, color=style.TEXT_PRIMARY, lw=1.8, label="true relationship")
            if p.get("ceiling") is not None and np.isfinite(p["ceiling"]):
                ax.axvline(p["ceiling"], color=style.STATUS_CRITICAL, lw=1.4, ls="--")
                ax.annotate(
                    "censoring ceiling",
                    (p["ceiling"], 0.02),
                    rotation=90,
                    textcoords="offset points",
                    xytext=(-11, 0),
                    color=style.STATUS_CRITICAL,
                    fontsize=8,
                    va="bottom",
                )
            ax.set_title(p["label"], loc="left", fontsize=10)
            ax.set_xlabel("estimated distance  d̂")
        axes[0].set_ylabel("structural divergence  S_obs")
        axes[0].set_ylim(-0.03, 1.03)
        if axes[0].get_legend_handles_labels()[0]:
            axes[0].legend(loc="upper left", fontsize=9)
        fig.suptitle(title, x=0.005, y=1.06, ha="left", fontsize=11)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path, bbox_inches="tight")
        plt.close(fig)
    return out_path


def plot_power_by_series(
    depths: np.ndarray,
    series: dict,
    series_name: str,
    threshold: float,
    title: str,
    out_path: Path,
    ylabel: str = "power_param_recovery",
    fmt: str = "g",
) -> Path:
    """Power against depth with one line per arbitrary series key.

    ``build_surfaces`` groups *by* n_taxa, producing a separate heatmap each, which is the
    right default but hides the cross-cut that matters for the outer boundary: the same
    depth axis with one line per taxon count. Same conventions as
    :func:`plot_power_vs_depth` -- fixed-order categorical colours, direct labels, a
    threshold rule -- so the two read as one family.
    """
    with plt.rc_context(style.RC):
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ends: list[tuple[int, float, float]] = []
        keys = sorted(series)
        for j, key in enumerate(keys):
            vals = np.asarray(series[key], dtype=float)
            ax.plot(
                depths,
                vals,
                marker="o",
                color=style.series_color(j),
                label=f"{series_name} = {key:{fmt}}",
            )
            ok = np.flatnonzero(np.isfinite(vals))
            if ok.size:
                ends.append((j, float(depths[ok[-1]]), float(vals[ok[-1]])))
        ax.axhline(threshold, color=style.TEXT_MUTED, lw=1.0, ls="--")
        ax.annotate(
            f"power = {threshold:g}",
            (depths[0], threshold),
            textcoords="offset points",
            xytext=(2, 4),
            color=style.TEXT_MUTED,
            fontsize=8.5,
        )
        ax.set_xscale("log")
        ax.set_xlabel("mean pairwise distance (subs/site)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(_wrap(title), loc="left", pad=10, fontsize=10)
        if ends:
            spread = _spread_labels([e[2] for e in ends], 0.06, limits=(0.0, 1.02))
            for (j, x, _), y in zip(ends, spread, strict=True):
                ax.annotate(
                    f"{series_name} = {keys[j]:{fmt}}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(8, 0),
                    color=style.series_color(j),
                    fontsize=9,
                    va="center",
                )
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=min(len(keys), 5), fontsize=9
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path, bbox_inches="tight")
        plt.close(fig)
    return out_path

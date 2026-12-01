"""Shared plotting conventions from the user-supplied Arcadia 2026 style guide."""

import re
from pathlib import Path

import arcadia_pycolor as apc
import matplotlib as mpl
from cycler import cycler
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[1]
# Keep the supplied 2026 guide's values where they differ from arcadia-pycolor 0.6.5
# (Parchment, Lapis, Chateau and Tangerine). Fonts/layout are also set explicitly.
BACKGROUND = "#FEF7F1"  # Parchment, Arcadia style guide page 6.
INK = apc.pitch.hex_code
BARK = apc.bark.hex_code
LIME = apc.lime.hex_code  # Whole-curve recovery.
ASTER = apc.aster.hex_code
LAPIS = "#2B66A2"
CHARCOAL = apc.charcoal.hex_code
DRAGON = apc.dragon.hex_code
CHATEAU = "#B9AFA7"
TANGERINE = "#FFB883"
AEGEAN = apc.aegean.hex_code
AMBER = apc.amber.hex_code
CANARY = apc.canary.hex_code
CINNABAR = apc.cinnabar.hex_code
REDWOOD = apc.redwood.hex_code
LILAC = apc.lilac.hex_code
TERRACOTTA = apc.terracotta.hex_code
TAUPE = apc.taupe.hex_code
WISH = apc.wish.hex_code
WHITE = apc.white.hex_code
SHELL = apc.shell.hex_code  # #EDE0D6, Arcadia style guide page 6.
PALETTE = [
    CANARY,
    TANGERINE,
    AMBER,
    DRAGON,
    CINNABAR,
    REDWOOD,
]
BETA_COLORS = dict(zip([-1.9, -1.5, -0.75, 0.0, 2.0, 10.0], PALETTE, strict=True))
BLUES = LinearSegmentedColormap.from_list("arcadia_blues", [BACKGROUND, AEGEAN, LAPIS])
RECOVERY_COLORS = {"slope": ASTER, "both": LIME}
RECOVERY_CMAPS = {
    target: LinearSegmentedColormap.from_list(f"arcadia_recovery_{target}", [BACKGROUND, color])
    for target, color in RECOVERY_COLORS.items()
}


FIGURE_COLORS = {
    "BACKGROUND": BACKGROUND,
    "INK": INK,
    "BARK": BARK,
    "LIME": LIME,
    "ASTER": ASTER,
    "LAPIS": LAPIS,
    "CHARCOAL": CHARCOAL,
    "DRAGON": DRAGON,
    "CHATEAU": CHATEAU,
    "TANGERINE": TANGERINE,
    "AEGEAN": AEGEAN,
    "AMBER": AMBER,
    "CANARY": CANARY,
    "CINNABAR": CINNABAR,
    "REDWOOD": REDWOOD,
    "LILAC": LILAC,
    "TERRACOTTA": TERRACOTTA,
    "TAUPE": TAUPE,
    "WISH": WISH,
    "WHITE": WHITE,
    "SHELL": SHELL,
}


def render_figure_colors(markup):
    """Resolve HTML/CSS/JS color tokens from the same palette as static figures."""

    def replace(match):
        color = FIGURE_COLORS[match[2]]
        if match[1] == "RGB":
            return ",".join(str(int(color[i : i + 2], 16)) for i in (1, 3, 5))
        return color

    return re.sub(r"@@(COLOR|RGB)_([A-Z]+)@@", replace, markup)


def apply():
    for path in (ROOT / "reports/assets/fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(str(path))
    mpl.rcParams.update(
        {
            "font.family": "Atkinson Hyperlegible Next",
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "medium",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.size": 3.6,
            "ytick.major.size": 3.6,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "axes.unicode_minus": True,
            "axes.prop_cycle": cycler(color=PALETTE),
            "legend.frameon": False,
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "figure.constrained_layout.w_pad": 0.25,
            "figure.constrained_layout.h_pad": 0.25,
            "svg.fonttype": "none",
        }
    )


NUMBER_SIZE = 14.5
BODY_SIZE = 15
PANEL_SIZE = 38
TEXT_SIZES = {
    "number": NUMBER_SIZE,
    "body": BODY_SIZE,
    "axis": BODY_SIZE,
    "panel": PANEL_SIZE,
    "legendtitle": 17,
}


def is_numeric_label(value):
    """Identify a standalone value, not descriptive text that contains a number."""
    number = r"[−+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    return bool(re.fullmatch(rf"{number}(?:[–—/]{number})?%?", value.strip()))


def style_publication_text(fig):
    """Set physical point sizes before layout; never shrink type to fit a canvas."""
    fig.canvas.draw()
    axes = list(fig.axes) + [child for ax in fig.axes for child in ax.child_axes]
    axis_labels = {label for ax in axes for label in [ax.xaxis.label, ax.yaxis.label]}
    axis_labels.update([fig._supxlabel, fig._supylabel])
    legend_titles = {
        legend.get_title()
        for legend in fig.legends + [ax.get_legend() for ax in axes if ax.get_legend()]
    }
    for index, text in enumerate(fig.findobj(Text)):
        value = text.get_text().strip()
        if not value:
            continue
        if text in axis_labels:
            role = "axis"
        elif text in legend_titles:
            role = "legendtitle"
        elif len(value) == 1 and value.isupper() and text.get_fontsize() >= 20:
            role = "panel"
        elif is_numeric_label(value):
            role = "number"
        else:
            role = "body"
        text.set_fontsize(TEXT_SIZES[role])
        text.set_fontfamily(
            "Atkinson Hyperlegible Mono" if role == "number" else "Atkinson Hyperlegible Next"
        )
        if role == "number":
            text.set_fontweight("normal")
        # Preserve the semantic role in SVG exports so validation can distinguish
        # an axis title containing 0.7 from a numeric tick displaying 0.7.
        text.set_gid(f"publication-{role}-{index}")
        text._publication_text_role = role


def style_numeric_labels(fig):
    """Use the guide's number font for ticks, colorbars and numeric annotations."""
    fig.canvas.draw()  # Materialize automatically formatted tick labels first.
    for text in fig.findobj(Text):
        if is_numeric_label(text.get_text()):
            text.set_fontfamily("Atkinson Hyperlegible Mono")
            text.set_fontweight("normal")
            text.set_fontsize(NUMBER_SIZE)


def finish(fig):
    """Keep overall titles in report captions; use the mono font for numeric ticks."""
    if fig._suptitle is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    for ax in fig.axes:
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily("Atkinson Hyperlegible Mono")
            label.set_fontsize(NUMBER_SIZE)
    for index, ax in enumerate([a for a in fig.axes if a.get_label() != "<colorbar>"]):
        ax.text(
            -0.12,
            1.10,
            chr(65 + index),
            transform=ax.transAxes,
            color=CHATEAU,
            fontsize=23,
            ha="left",
            va="bottom",
        )


def structural_speed_labels(ax, *, show_direction=True):
    """Place the y-axis label and optional direction cues clear of the plotted data."""
    if not ax.get_subplotspec().is_first_col():
        ax.set_ylabel("")
        return
    slow = "Slower drop in\nstructural similarity"
    fast = "Faster drop in\nstructural similarity"
    top, bottom = (fast, slow) if ax.yaxis_inverted() else (slow, fast)
    label = ax.get_ylabel()
    ax.set_ylabel("")
    if label:
        label = label.replace(" (substitutions/site)", "\n(substitutions/site)")
        label = label.replace(
            "Distance to halfway structural change", "Distance to halfway\nstructural change"
        )
        for y, text, va, size in [
            (1, top, "top", 8),
            (0.5, label, "center", 9),
            (0, bottom, "bottom", 8),
        ]:
            if not show_direction and y != 0.5:
                continue
            ax.annotate(
                text,
                xy=(0, y),
                xycoords="axes fraction",
                xytext=(-38, 0),
                textcoords="offset points",
                ha="right",
                va=va,
                fontsize=size,
                color=INK,
                annotation_clip=False,
            )
    elif show_direction:
        for y, text, va in [(1, top, "top"), (0, bottom, "bottom")]:
            ax.annotate(
                text,
                xy=(0, y),
                xycoords="axes fraction",
                xytext=(-12, 0),
                textcoords="offset points",
                ha="right",
                va=va,
                fontsize=8,
                color=INK,
                annotation_clip=False,
            )

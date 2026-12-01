"""Shared plotting parameters.

Colour choices follow one rule: assign by the job the colour does.

* **Power over a (depth x beta) grid is magnitude**, so it gets a single-hue
  sequential ramp, light -> dark. Not a rainbow and not viridis-style multi-hue: with a
  one-hue ramp "darker" reads unambiguously as "more", which is the whole point of a
  power surface.
* **Beta is identity**, so it gets a categorical palette assigned in fixed order and
  never cycled -- slot 1 always means the same beta across every figure in a run.

The categorical order below was validated (worst adjacent CVD Delta E 9.1 protan, worst
adjacent normal-vision Delta E 19.6, both above their gates). Three of the five slots sit
below 3:1 contrast against a near-white surface, which obliges *relief*: every series
carries a visible direct label, so identity never rests on colour alone.
"""

from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap

# Categorical, fixed order: blue, orange, aqua, yellow, magenta.
CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")

# Single-hue blue sequential ramp, steps 100 -> 700.
SEQUENTIAL_STEPS = (
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
)
SEQUENTIAL = LinearSegmentedColormap.from_list("tze_blue", SEQUENTIAL_STEPS)

SURFACE = "#FEF7F1"  # Arcadia Parchment (style guide, page 6).
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#8a8981"
GRID = "#e5e4e0"
STATUS_CRITICAL = "#e34948"

RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": TEXT_PRIMARY,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.edgecolor": GRID,
    "axes.titlecolor": TEXT_PRIMARY,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "font.size": 10,
    "axes.titlesize": 11,
    "legend.frameon": False,
    "lines.linewidth": 1.8,
    "lines.markersize": 5.5,
    "figure.dpi": 130,
}


def series_color(i: int) -> str:
    """Fixed-order categorical assignment. Never cycles: a 6th series is a design error."""
    if i >= len(CATEGORICAL):
        raise IndexError(
            f"only {len(CATEGORICAL)} categorical slots; fold extra series into small "
            "multiples rather than generating a new hue"
        )
    return CATEGORICAL[i]


def save_figure(fig, path, **kwargs):
    """Save the requested output and companion SVG/PDF files on Parchment."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.set_facecolor(SURFACE)
    for ax in fig.axes:
        ax.set_facecolor(SURFACE)
    kwargs = {**kwargs, "facecolor": SURFACE, "transparent": False}
    for suffix in dict.fromkeys([path.suffix, ".svg", ".pdf"]):
        fig.savefig(path.with_suffix(suffix), **kwargs)

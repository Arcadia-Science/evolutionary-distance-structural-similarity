"""Draw the conceptual sequence/structure panel used in INTROFIG.

These curves are illustrative, not fitted observations or numerical TM-scores.
"""

import matplotlib

matplotlib.use("Agg")
import numpy as np
from arcadia_plot_style import INK


def draw_context(ax):
    """Draw the conceptual panel onto a supplied axis without exporting."""
    ax.set(xlim=(0, 1080), ylim=(610, 0))
    ax.set_axis_off()

    def text(x, y, value, size=14, align="left", weight="normal", rotation=0):
        ax.text(
            x,
            y,
            value,
            fontsize=size * 0.72,
            ha=align,
            va="baseline",
            weight=weight,
            color=INK,
            rotation=rotation,
            rotation_mode="anchor",
        )

    def line(points, width=1.5, dash=None, color=INK):
        x, y = zip(*points, strict=True)
        ax.plot(
            x,
            y,
            color=color,
            linewidth=width * 0.72,
            linestyle=(0, tuple(v / width for v in dash)) if dash else "-",
            solid_capstyle="butt",
        )

    text(740, 107, "Twilight", 15, "center", "semibold")
    text(740, 142, "20–35%", 13, "center", "semibold")
    # Smooth illustrative functions: no joins or changes of slope at band boundaries.
    t = np.linspace(0, 1, 501)
    x = 160 + 800 * t

    def sigmoid_progress(center, steepness):
        y = 1 / (1 + np.exp(-steepness * (t - center)))
        return (y - y[0]) / (y[-1] - y[0])

    curves = [
        (155 + 290 * sigmoid_progress(0.86, 7), None, "Late decline"),
        (155 + 290 * sigmoid_progress(0.50, 6), (9, 6), "Gradual decline"),
        (
            155 + 290 * (1 - np.exp(-7 * t)) / (1 - np.exp(-7)),
            (2, 5),
            "Rapid decline,\nthen plateau",
        ),
    ]
    for y, dash, _ in curves:
        line(list(zip(x, y, strict=True)), 4, dash)
    for start, (_, dash, label) in zip([130, 410, 710], curves, strict=True):
        line([(start, 610), (start + 45, 610)], 4, dash)
        text(start + 57, 615, label, 14)
    for x in [680, 800]:
        line([(x, 95), (x, 470)], 1, (3, 5), "#7d8190")
    line([(160, 90), (160, 470), (967, 470)])
    text(148, 161, "More similar", align="right")
    text(148, 454, "Less similar", align="right")
    text(10, 290, "Structural similarity", 17, "center", rotation=90)
    for x, value in [(160, "100%"), (560, "50%"), (680, "35%"), (800, "20%"), (960, "0%")]:
        text(x, 515, value, align="center")
    text(560, 558, "Sequence identity", 17, "center")

"""Shared page CSS for the standalone interactive figures."""

from pathlib import Path

from arcadia_plot_style import render_figure_colors

FIXED_ASPECT_CSS = Path(__file__).parent / "figure_templates/fixed-aspect.css"


def fixed_aspect_css():
    """Unit system, type scale and controls that keep each figure at one aspect ratio."""
    return render_figure_colors(FIXED_ASPECT_CSS.read_text())

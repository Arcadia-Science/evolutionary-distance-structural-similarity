"""Rebuild the report's saved-result figures on 1,000-point artboards at 72 DPI.

Run this after the individual plotting scripts, and before the local report builder.
The temporary save hook reflows live Matplotlib artists, rather than shrinking SVGs
or resampling PNGs. No simulations or fits are run. PNGs use the artboard pixels; SVG/PDF
canvases have the same physical size (one raster pixel per typographic point).
"""

import argparse
import importlib
import json
import os
import textwrap
from pathlib import Path
from unittest.mock import patch

import matplotlib
from arcadia_plot_style import style_publication_text

matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.transforms import Affine2D
from publication_figures import figure_path, static_figure_stems

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 1000
EXPORT_DPI = 72
HEIGHT_LIMIT = 1180
# Only retained publication figures are registered and exported.
GENERATORS = {
    "report_recovery_targets": ["recovery_targets"],
    "distance_identity_lookup": ["distance_identity"],
    "report_paired_recovery": ["dense_recovery"],
    "report_tree_panel": ["six_trees"],
    "report_beta_contrast": ["beta_contrast"],
    "report_topology_interactive": ["topology_slope"],
    "report_grouping_figures": ["raw_grouping"],
    "report_separate_group_recovery": ["separate_group_examples"],
    "report_combined_sampling_recovery": ["sampling_recovery"],
    "plot_identity_expansion": ["raw_grouping", "separate_group_examples", "sampling_recovery"],
}


def wrap(value, width):
    """Keep explicit paragraph breaks and mathematical labels intact."""
    if "$" in value:
        return value
    return "\n".join(
        textwrap.fill(line, width, break_long_words=False, break_on_hyphens=False)
        for line in value.split("\n")
    )


SHARED_LAYOUTS = {}


def reflow(fig, name, *, canvas_width=None):
    if canvas_width is None:
        canvas_width = WIDTH
    old_width, old_height = fig.get_size_inches()
    height = min(HEIGHT_LIMIT, max(500, round(canvas_width * old_height / old_width)))
    if name in {
        figure_path(key).stem
        for key in ["dense_recovery", "separate_group_examples", "recovery_targets"]
    }:
        height = 1180
    fig.set_size_inches(canvas_width / EXPORT_DPI, height / EXPORT_DPI, forward=True)
    fig.set_dpi(EXPORT_DPI)
    style_publication_text(fig)
    for ax in fig.axes:
        for title in [ax.title, ax._left_title, ax._right_title]:
            if title.get_text():
                title_width = 28 if ax.get_position().width < 0.26 else 42
                title.set_text(wrap(title.get_text(), title_width))
        for label in [ax.xaxis.label, ax.yaxis.label]:
            if label.get_text():
                label.set_text(wrap(label.get_text(), 44))
    for text in fig.texts:
        if text.get_rotation() == 0:
            text.set_text(wrap(text.get_text(), 112))
    style_publication_text(fig)
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.16, h_pad=0.22, wspace=0.06, hspace=0.08)
    fig.canvas.draw()
    # Fit headings to their actual panel canvas_width; do not leave long headings crossing
    # neighbouring panels when a three-column plot is reflowed.
    for _ in range(2):
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            for text in [ax.title, ax.xaxis.label]:
                if not text.get_text() or "$" in text.get_text():
                    continue
                max_width = max(115, ax.bbox.width * 1.02)
                lines = []
                for line in text.get_text().split("\n"):
                    current = ""
                    for word in line.split():
                        candidate = (current + " " + word).strip()
                        measured = renderer.get_text_width_height_descent(
                            candidate, text.get_fontproperties(), False
                        )[0]
                        if measured > max_width and current:
                            lines.append(current)
                            current = word
                        else:
                            current = candidate
                    lines.append(current)
                text.set_text("\n".join(lines))
        fig.canvas.draw()
    # Reserve 30 points around all labels as well as the axes. Freeze automatic
    # layout before moving artists so successive SVG/PDF/PNG renders stay identical.
    fig.set_layout_engine("none")
    for ax in fig.axes:
        if ax.get_box_aspect() is not None:
            position = ax.get_position().frozen()
            ax.set_box_aspect(None)
            ax.set_position(position)
    for _ in range(12):
        renderer = fig.canvas.get_renderer()
        box = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
        if box.x0 >= 29 and box.y0 >= 29 and box.x1 <= canvas_width - 29 and box.y1 <= height - 29:
            break
        left, bottom = min(30, box.x0), min(30, box.y0)
        right, top = max(canvas_width - 30, box.x1), max(height - 30, box.y1)
        sx, sy = (canvas_width - 60) / (right - left), (height - 60) / (top - bottom)
        dx, dy = (30 - left * sx) / canvas_width, (30 - bottom * sy) / height
        for ax in fig.axes:
            pos = ax.get_position()
            ax.set_position([pos.x0 * sx + dx, pos.y0 * sy + dy, pos.width * sx, pos.height * sy])
        for text in fig.texts:
            x, y = text.get_position()
            text.set_position((x * sx + dx, y * sy + dy))
        for artist in fig.artists:
            if isinstance(artist, Patch):
                normalized = artist.get_data_transform() - fig.transFigure
                artist.set_transform(
                    normalized + Affine2D().scale(sx, sy).translate(dx, dy) + fig.transFigure
                )
            if isinstance(artist, Line2D) and artist.get_transform() is fig.transFigure:
                artist.set_data(
                    [x * sx + dx for x in artist.get_xdata()],
                    [y * sy + dy for y in artist.get_ydata()],
                )
        for legend in fig.legends:
            anchor = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
            legend.set_bbox_to_anchor(
                (anchor.x0 * sx + dx, anchor.y0 * sy + dy, anchor.width * sx, anchor.height * sy),
                transform=fig.transFigure,
            )
        fig.canvas.draw()
    group = getattr(fig, "_publication_layout_group", None)
    if group:
        if group not in SHARED_LAYOUTS:
            SHARED_LAYOUTS[group] = (
                [ax.get_position().frozen() for ax in fig.axes],
                [text.get_position() for text in fig.texts],
            )
        else:
            positions, text_positions = SHARED_LAYOUTS[group]
            for ax, position in zip(fig.axes, positions, strict=True):
                ax.set_axes_locator(None)
                ax.set_position(position)
            for text, position in zip(fig.texts, text_positions, strict=True):
                text.set_position(position)
            fig.canvas.draw()
    return height


def audit_figure(fig, width, height):
    """Measure drawn labels on the final canvas, including physical number sizes."""
    renderer = fig.canvas.get_renderer()
    box = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
    # Tick objects outside view limits remain visible=True internally, but
    # Matplotlib does not draw them. Audit only ticks actually drawn.
    all_axes = list(fig.axes) + [child for ax in fig.axes for child in ax.child_axes]
    excluded = set()
    for ax in all_axes:
        for axis in [ax.xaxis, ax.yaxis]:
            all_ticks = axis.get_major_ticks() + axis.get_minor_ticks()
            excluded.update(t for tick in all_ticks for t in [tick.label1, tick.label2])
            if ax.axison and axis.get_visible():
                for tick in axis._update_ticks():
                    excluded.difference_update([tick.label1, tick.label2])
            else:
                excluded.update([axis.label, axis.offsetText])
    visible_text = [
        (t, Text.get_window_extent(t, renderer))
        for t in fig.findobj(Text)
        if t not in excluded and t.get_visible() and t.get_text().strip()
    ]
    clipped = [
        t.get_text()
        for t, b in visible_text
        if b.x0 < -1 or b.y0 < -1 or b.x1 > width + 1 or b.y1 > height + 1
    ]
    overlaps = []
    for i, (a, ab) in enumerate(visible_text):
        for b, bb in visible_text[i + 1 :]:
            area = max(0, min(ab.x1, bb.x1) - max(ab.x0, bb.x0)) * max(
                0, min(ab.y1, bb.y1) - max(ab.y0, bb.y0)
            )
            if area > 0.15 * min(ab.width * ab.height, bb.width * bb.height) and area > 4:
                overlaps.append([a.get_text(), b.get_text()])
    return {
        "export_dpi": EXPORT_DPI,
        "width_pt": width,
        "height_pt": height,
        "content_bounds_pt": [round(v, 2) for v in box.extents],
        "numeric_font_sizes_pt": sorted(
            {t.get_fontsize() for t, _ in visible_text if t._publication_text_role == "number"}
        ),
        "axis_label_sizes_pt": sorted(
            {t.get_fontsize() for t, _ in visible_text if t._publication_text_role == "axis"}
        ),
        "body_label_sizes_pt": sorted(
            {t.get_fontsize() for t, _ in visible_text if t._publication_text_role == "body"}
        ),
        "clipped_text": clipped,
        "potential_text_overlaps": overlaps,
    }


def record_dimensions(fig, name, *, path=None):
    path = ROOT / "reports/figure-dimensions.json" if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = json.loads(path.read_text()) if path.exists() else {}
    width, height = (round(value) for value in fig.get_size_inches() * EXPORT_DPI)
    records[name] = audit_figure(fig, width, height)
    path.write_text(json.dumps(records, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", choices=GENERATORS)
    args = parser.parse_args()
    selected = args.only or [name for name in GENERATORS if name != "plot_identity_expansion"]
    identifiers = {key for module in selected for key in GENERATORS[module]}
    stems = static_figure_stems(ROOT, identifiers)
    original = Figure.savefig
    records = {}

    def save(fig, filename, **kwargs):
        path = Path(filename)
        width = WIDTH
        if path.stem not in stems:
            return  # Do not replace unrelated, previously customized working figures.
        if not getattr(fig, "_publication_reflowed", False):
            height = reflow(fig, path.stem)
            fig._publication_reflowed = True
            records[path.stem] = audit_figure(fig, width, height)
        kwargs.update(dpi=EXPORT_DPI, bbox_inches=None)
        original(fig, filename, **kwargs)
        # Preserve Matplotlib's explicit point dimensions and matching viewBox.
        # Replacing these with CSS pixels introduces a 96/72 import scale.

    with patch.object(Figure, "savefig", save):
        for name in selected:
            print(f"Reflowing {name}", flush=True)
            module = importlib.import_module(name)
            module.main()
    out = (
        Path(os.environ["TZE_GROUPING_FIGURES"]) / "figure-dimensions.json"
        if "TZE_GROUPING_FIGURES" in os.environ
        else ROOT / "reports/figure-dimensions.json"
    )
    previous = json.loads(out.read_text()) if out.exists() else {}
    previous = {key: value for key, value in previous.items() if key in static_figure_stems(ROOT)}
    previous.update(records)
    out.write_text(json.dumps(previous, indent=2) + "\n")
    print(f"Rebuilt {len(records)} figure canvases.")


if __name__ == "__main__":
    main()

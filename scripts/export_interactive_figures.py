# ruff: noqa: E501
"""Rebuild standalone scientific figures from saved data, without a report."""

import base64
import json
from html import escape
from pathlib import Path

from arcadia_plot_style import render_figure_colors
from figure_curve_data import curve_comparison
from figure_page import fixed_aspect_css
from report_topology_interactive import component

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "reports/publication-assets/figures"


def export_ppk1_figure():
    """Rebuild the canonical PPK1 explorer directly from saved numerical results."""
    import pandas as pd
    from ppk1_curve_explorer import write_explorer
    from publication_figures import figure_path

    output = ROOT / "results/ppk1_empirical_sampling"
    required = [
        output / name for name in ["curves.parquet", "benchmark_curve.csv", "example_support.csv"]
    ]
    target = figure_path("ppk_explorer", "html")
    if not all(path.is_file() for path in required):
        raise FileNotFoundError(
            "Restore the PPK1 numerical checkpoints before rebuilding the explorer; "
            "an existing published HTML does not count as a successful rebuild"
        )
    config = json.loads((ROOT / "config/ppk1_empirical_sampling.json").read_text())
    write_explorer(
        pd.read_parquet(required[0]),
        pd.read_csv(required[1]),
        pd.read_csv(required[2]),
        config,
    )
    print(f"Rebuilt PPK1 standalone figure: {target}")


def export_figures():
    DEST.mkdir(parents=True, exist_ok=True)
    fonts = ""
    for family, name, weight, style in [
        ("Next", "Regular", 400, "normal"),
        ("Next", "Medium", 500, "normal"),
        ("Next", "SemiBold", 600, "normal"),
        ("Next", "Italic", 400, "italic"),
        ("Mono", "Regular", 400, "normal"),
    ]:
        encoded = base64.b64encode(
            (ROOT / f"reports/assets/fonts/AtkinsonHyperlegible{family}-{name}.ttf").read_bytes()
        ).decode()
        fonts += f"@font-face{{font-family:'Atkinson Hyperlegible {family}';src:url(data:font/ttf;base64,{encoded});font-weight:{weight};font-style:{style}}}"
    manifest = json.loads((ROOT / "reports/publication-assets/manifest.json").read_text())
    html_paths = {
        f["id"]: DEST.parent / row["path"]
        for f in manifest["figures"]
        for row in f["files"]
        if row["path"].endswith(".html")
    }
    figures = [
        (
            "Recovery heatmaps and fitted curves",
            "curve_comparison",
            curve_comparison(ROOT),
        ),
        (
            "Recovery across tree regimes",
            "topology_slope",
            component(ROOT),
        ),
    ]
    for title, key, markup in figures:
        html = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        html += f"<title>{escape(title)}</title><style>{fonts}</style><style>{fixed_aspect_css()}</style></head>"
        html += f"<body>{markup}</body></html>"
        html_paths[key].write_text(
            "\n".join(line.rstrip() for line in render_figure_colors(html).splitlines()) + "\n"
        )
    export_ppk1_figure()
    print("Rebuilt standalone figures directly from saved data; no report generated.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ppk1-only", action="store_true", help="Export only the saved PPK1 explorer"
    )
    args = parser.parse_args()
    if args.ppk1_only:
        export_ppk1_figure()
    else:
        export_figures()

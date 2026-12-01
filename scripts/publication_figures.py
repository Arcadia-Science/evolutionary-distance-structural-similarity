"""Resolve the single canonical destination for each publication figure."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def figure_path(identifier, extension="png", *, view=None, root=ROOT):
    """Use publication labels while keeping generator IDs stable."""
    catalog = json.loads((root / "publication/catalog.json").read_text())["figures"]
    figure = next(row for row in catalog if row["id"] == identifier)
    if extension not in figure["formats"]:
        raise ValueError(f"Unsupported format for {identifier}: {extension}")
    if view is not None and view not in figure.get("views", []):
        raise ValueError(f"Unknown view for {identifier}: {view}")
    stem = figure["publication_label"] + (f"_{view}" if view else "")
    return root / "reports/publication-assets/figures" / f"{stem}.{extension}"


def static_figure_stems(root=ROOT, identifiers=None):
    catalog = json.loads((root / "publication/catalog.json").read_text())["figures"]
    return {
        figure["publication_label"] + (f"_{view}" if view else "")
        for figure in catalog
        if "png" in figure["formats"] and (identifiers is None or figure["id"] in identifiers)
        for view in [None, *figure.get("views", [])]
    }

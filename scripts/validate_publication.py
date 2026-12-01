"""Check scientific figure/data exports without opening or generating a report."""

import base64
import hashlib
import json
import os
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]


def png_dimensions(payload):
    assert payload[:8] == b"\x89PNG\r\n\x1a\n", "Expected a PNG file"
    return struct.unpack(">II", payload[16:24])


def svg_points(value):
    match = re.fullmatch(r"([\d.]+)pt", value)
    assert match, f"SVG canvas must use explicit point dimensions: {value}"
    return float(match[1])


def check_text_sizes(svg, width, path):
    """Check exported text by its semantic role, including math-text spans."""
    sizes = {"number": 14.5, "body": 15, "axis": 15, "panel": 38, "legendtitle": 17}
    view_box = svg.attrib.get("viewBox", svg.attrib.get("viewbox"))
    points_per_unit = width / float(view_box.split()[2])
    checked = set()

    def visit(node, role=None):
        marker = re.search(
            r"publication-(number|body|axis|panel|legendtitle)-\d+$", node.get("id", "")
        )
        if marker:
            role = marker[1]
        if node.tag.split("}")[-1] in {"text", "tspan"}:
            size = re.search(r"font-size:\s*([\d.]+)px", node.get("style", ""))
            if size:
                value = "".join(node.itertext()).strip()
                assert role in sizes, ("Text missing its typography role", path, value)
                actual = float(size[1]) * points_per_unit
                assert abs(actual - sizes[role]) < 0.01, (
                    "Incorrect exported text size",
                    path,
                    role,
                    value,
                    actual,
                    sizes[role],
                )
                checked.add(role)
        for child in node:
            visit(child, role)

    visit(svg)
    assert {"number", "body"} <= checked, ("Missing typography audit coverage", path, checked)


def check_dimensions(path):
    width, height = png_dimensions(path.read_bytes())
    assert width in {490, 650, 1000} and 0 < height < 1200, (path, width, height)
    svg = ET.parse(path.with_suffix(".svg")).getroot()
    vector_size = tuple(svg_points(svg.attrib[key]) for key in ["width", "height"])
    assert all(abs(a - b) < 0.01 for a, b in zip((width, height), vector_size, strict=True)), (
        path,
        vector_size,
    )
    _, _, view_width, view_height = map(float, svg.attrib["viewBox"].split())
    assert all(
        abs(a - b) < 0.01 for a, b in zip(vector_size, (view_width, view_height), strict=True)
    ), ("SVG coordinates must map one-to-one to points", path)
    assert abs(width / height - view_width / view_height) < 0.0001, (
        "SVG canvas would distort the figure",
        path,
    )
    for text in svg.iter():
        style = text.attrib.get("style", "")
        family = re.search(r"font-family:\s*'([^']+)'", style)
        if family:
            name = family[1]
            value = "".join(text.itertext()).strip()
            assert name in {"Atkinson Hyperlegible Next", "Atkinson Hyperlegible Mono"} or (
                name == "DejaVu Sans" and value == "β"
            ), ("Unexpected figure font", path, name, value)
        assert "textLength" not in text.attrib, ("Stretched SVG text", path)
    check_text_sizes(svg, width, path)
    pdf = path.with_suffix(".pdf").read_bytes()
    boxes = re.findall(rb"/MediaBox\s*\[([^]]+)\]", pdf)
    assert len(boxes) == 1, f"Expected one PDF page: {path}"
    x0, y0, x1, y1 = map(float, boxes[0].split())
    pdf_size = (x1 - x0, y1 - y0)
    assert all(abs(a - b) < 0.01 for a, b in zip((width, height), pdf_size, strict=True)), (
        path,
        pdf_size,
    )


manifest = json.loads(
    Path(
        os.environ.get(
            "TZE_PUBLICATION_MANIFEST", ROOT / "reports/publication-assets/manifest.json"
        )
    ).read_text()
)
catalog = json.loads((ROOT / "publication/catalog.json").read_text())
assert {r["id"] for r in catalog["figures"]} == {r["id"] for r in manifest["figures"]}
assert len({r["number"] for r in catalog["figures"]}) == len(catalog["figures"])
assert [r["id"] for r in catalog["figures"]] == [r["id"] for r in manifest["figures"]]
assert [r["number"] for r in catalog["figures"]] == [r["number"] for r in manifest["figures"]]
expected_exports = {r["path"] for f in manifest["figures"] for r in f["files"]}
actual_exports = {
    str(p.relative_to(ROOT / "reports/publication-assets"))
    for p in (ROOT / "reports/publication-assets/figures").iterdir()
    if p.is_file()
}
assert actual_exports == expected_exports, (
    actual_exports - expected_exports,
    expected_exports - actual_exports,
)
assert not list(
    (ROOT / "reports/figures").glob("*.*")
), "Duplicate working figures: use reports/publication-assets/figures only"
tables = manifest["tables"] + manifest["additional_data"]
expected_tables = {r["path"] for r in tables}
actual_tables = {
    str(p.relative_to(ROOT / "reports/publication-assets"))
    for p in (ROOT / "reports/publication-assets/tables").iterdir()
    if p.is_file()
}
assert len(expected_tables) == len(tables), "Duplicate table entries in the asset manifest"
assert actual_tables == expected_tables, (
    actual_tables - expected_tables,
    expected_tables - actual_tables,
)
assets = [r for f in manifest["figures"] for r in f["files"]] + tables
for row in assets:
    p = ROOT / "reports/publication-assets" / row["path"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"], p
    if p.suffix == ".png":
        check_dimensions(p)
assert not list(
    (ROOT / "reports/interactive-figures").glob("*.html")
), "Retired duplicate interactive exports: keep only reports/publication-assets/figures/*.html"
for p in (ROOT / "reports/publication-assets/figures").glob("*.html"):
    html = p.read_text()
    assert "__CURVE_DATA__" not in html and "__TWILIGHT_BOUNDARIES__" not in html
    assert "@@COLOR_" not in html and "@@RGB_" not in html, f"Unresolved figure colors: {p}"
    for family in ["Next", "Mono"]:
        assert (
            f"font-family:'Atkinson Hyperlegible {family}';src:url(data:font/ttf;base64," in html
        ), (
            "Missing embedded figure font",
            p,
            family,
        )
    soup = BeautifulSoup(html, "html.parser")
    assert re.search(r"--fig-w:\s*[\d.]+;\s*--fig-h:\s*[\d.]+", html), (
        "Interactive figure must declare its fixed aspect ratio",
        p,
    )
    for node in soup.select('script[src],img[src],link[rel="stylesheet"]'):
        assert node.get("src", node.get("href", "")).startswith("data:"), (p, node)
    for node in soup.select('img[src^="data:image/png;base64,"]'):
        size = png_dimensions(base64.b64decode(node["src"].split(",", 1)[1]))
        assert size[0] in {490, 650, 1000} and 0 < size[1] < 1200, (p, size)
print(
    f"Validated {len(manifest['figures'])} figures, "
    f"{len(manifest['tables'])} authored tables, {len(manifest['additional_data'])} numerical "
    "exports, figure file dimensions and offline interactive resources."
)

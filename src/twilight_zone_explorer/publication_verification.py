"""Compare a publication run with an immutable Git reference, never refreshed hashes."""

import csv
import hashlib
import io
import json
import math
import re
import subprocess
import tarfile
from pathlib import Path

from PIL import Image

ASSETS = Path("reports/publication-assets")
RTOL = ATOL = 1e-12


def freeze_reference(root, destination, revision="HEAD"):
    """Resolve the commit once and extract only its publication assets."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"], cwd=root, text=True
    ).strip()
    archive = subprocess.check_output(["git", "archive", commit, str(ASSETS)], cwd=root)
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(destination, filter="data")
    return commit


def figure_outputs(root, stage):
    catalog = json.loads((root / "publication/catalog.json").read_text())["figures"]
    return {
        str(ASSETS / "figures" / (row["publication_label"] + suffix + "." + extension))
        for row in catalog
        for extension in row["formats"]
        if (extension == "html") == (stage == "interactive")
        for suffix in (
            [""] if extension == "html" else ["", *["_" + v for v in row.get("views", [])]]
        )
    }


def required_outputs(root, stage):
    spec = json.loads((root / "publication/stage-outputs.json").read_text())
    expected = set(spec.get(stage, []))
    if stage in {"figures", "interactive"}:
        expected |= figure_outputs(root, stage)
    if stage == "export":
        sources = json.loads((root / "publication/asset-sources.json").read_text())[
            "additional_data"
        ]
        expected |= {str(ASSETS / path) for path in sources}
    return expected


def require_generated(root, stage, written):
    missing = sorted(
        path
        for path in required_outputs(root, stage)
        if path not in written or not (root / path).is_file()
    )
    if missing:
        raise ValueError(
            f"Stage {stage} did not generate required outputs (old files do not count):\n"
            + "\n".join(missing)
            + f"\nInspect the {stage} producer logs, then rerun --stage {stage}."
        )


def close_number(a, b):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if not math.isfinite(a) or not math.isfinite(b):
        return a == b
    return math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)


def compare_csv(reference, candidate):
    """Preserve row order/identity and integer precision; tolerate only float roundoff."""
    a, b = (list(csv.reader(io.StringIO(x.decode()))) for x in (reference, candidate))
    if not a or not b or a[0] != b[0] or len(a) != len(b):
        return False, {"reason": "CSV columns or row count differ"}
    worst = 0.0
    for i, (ar, br) in enumerate(zip(a[1:], b[1:], strict=True), 2):
        if len(ar) != len(a[0]) or len(br) != len(a[0]):
            return False, {"reason": "Malformed CSV row", "row": i}
        for column, av, bv in zip(a[0], ar, br, strict=True):
            if av == bv:
                continue
            detail = {"row": i, "column": column, "expected": av, "actual": bv}
            # Integers include identifiers, counts and masks. Never round them through float.
            if re.fullmatch(r"-?(0|[1-9][0-9]*)", av):
                return False, {**detail, "reason": "Integer or identifier differs"}
            try:
                an, bn = float(av), float(bv)
            except ValueError:
                return False, {**detail, "reason": "Text or missing-value pattern differs"}
            if math.isfinite(an) and math.isfinite(bn):
                worst = max(worst, abs(an - bn))
            if not close_number(an, bn):
                return False, {**detail, "reason": "Numeric value differs", "max_abs_error": worst}
    return True, {"max_abs_error": worst}


def equal_data(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_data(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equal_data(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return close_number(a, b)
    return a == b


def normalize_vector(text):
    text = re.sub(r"<dc:date>[^<]*</dc:date>", "<dc:date/>", text)
    ids = {}
    # Only Matplotlib's randomized path/clip identifiers; preserve all geometry and labels.
    text = re.sub(
        r"\b(?:[mph]|image|C\d+_\d+_)[0-9a-f]{10}\b",
        lambda m: ids.setdefault(m[0], f"stable_id_{len(ids)}"),
        text,
    )
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


def html_payload(text):
    match = re.search(r'<script id="ppk-data" type="application/json">(.*?)</script>', text, re.S)
    if match:
        return json.loads(match[1]), text[: match.start(1)] + "__DATA__" + text[match.end(1) :]
    match = re.search(r"const data=", text)
    if match:
        value, end = json.JSONDecoder().raw_decode(text[match.end() :])
        return value, text[: match.end()] + "__DATA__" + text[match.end() + end :]
    return None, text


def pdf_pages(payload):
    """Compare decoded page content/resources, independent of object ordering/compression."""
    from pypdf import PdfReader
    from pypdf.generic import ArrayObject, DictionaryObject, IndirectObject, StreamObject

    def content(obj):
        if isinstance(obj, IndirectObject):
            obj = obj.get_object()
        if isinstance(obj, DictionaryObject):
            ignored = {"/Parent"} if obj.get("/Type") == "/Page" else set()
            if isinstance(obj, StreamObject):
                ignored |= {"/Length", "/Filter", "/DecodeParms"}
            value = {str(k): content(v) for k, v in sorted(obj.items()) if k not in ignored}
            if isinstance(obj, StreamObject):
                value["decoded_stream_sha256"] = hashlib.sha256(obj.get_data()).hexdigest()
            return value
        if isinstance(obj, ArrayObject):
            return [content(v) for v in obj]
        return str(obj)

    return [content(page) for page in PdfReader(io.BytesIO(payload)).pages]


def compare_file(reference, candidate):
    if not reference.is_file():
        return {"status": "differs", "reason": "Output is absent from the frozen reference"}
    if not candidate.is_file():
        return {"status": "differs", "reason": "Missing output"}
    a, b = reference.read_bytes(), candidate.read_bytes()
    hashes = {
        "reference_sha256": hashlib.sha256(a).hexdigest(),
        "actual_sha256": hashlib.sha256(b).hexdigest(),
    }
    if a == b:
        return {"status": "exact", **hashes}
    suffix = reference.suffix
    detail = {}
    if suffix == ".csv":
        equal, detail = compare_csv(a, b)
    elif suffix == ".png":
        with Image.open(io.BytesIO(a)) as ai, Image.open(io.BytesIO(b)) as bi:
            equal = (
                ai.size == bi.size and ai.convert("RGBA").tobytes() == bi.convert("RGBA").tobytes()
            )
    elif suffix == ".svg":
        equal = normalize_vector(a.decode()) == normalize_vector(b.decode())
    elif suffix == ".html":
        ad, at = html_payload(a.decode())
        bd, bt = html_payload(b.decode())
        equal = equal_data(ad, bd) and normalize_vector(at) == normalize_vector(bt)
    elif suffix == ".pdf":
        equal = pdf_pages(a) == pdf_pages(b)
    else:
        equal = False
    return {"status": "equivalent" if equal else "differs", **hashes, **detail}


def compare_run(root, reference, stage):
    manifest = json.loads((reference / ASSETS / "manifest.json").read_text())
    paths = {r["path"] for f in manifest["figures"] for r in f["files"]}
    paths |= {r["path"] for r in manifest["tables"] + manifest["additional_data"]}
    sources = json.loads((root / "publication/asset-sources.json").read_text())["additional_data"]
    current = json.loads((root / ASSETS / "manifest.json").read_text())
    current_paths = {r["path"] for f in current["figures"] for r in f["files"]}
    current_paths |= {r["path"] for r in current["tables"] + current["additional_data"]}
    candidates = {}
    if stage in {"all", "export", "validate"}:
        candidates = {path: root / ASSETS / path for path in paths}
    else:
        expected = required_outputs(root, stage)
        candidates.update(
            {path: root / source for path, source in sources.items() if source in expected}
        )
        candidates.update(
            {path: root / ASSETS / path for path in paths if str(ASSETS / path) in expected}
        )
    results = [
        {
            "path": name,
            "candidate": str(path.relative_to(root)),
            **compare_file(reference / ASSETS / name, path),
        }
        for name, path in sorted(candidates.items())
    ]
    if paths != current_paths:
        results.append(
            {
                "path": "manifest.json",
                "status": "differs",
                "reason": "Publication inventory differs",
                "missing": sorted(paths - current_paths),
                "extra": sorted(current_paths - paths),
            }
        )
    return {
        "status": "differs" if any(r["status"] == "differs" for r in results) else "reproduced",
        "float_rtol": RTOL,
        "float_atol": ATOL,
        "files": results,
    }

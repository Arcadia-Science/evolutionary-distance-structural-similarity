"""Reproduction must reject changed science and old files masquerading as new outputs."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from twilight_zone_explorer.publication_verification import (
    ASSETS,
    compare_file,
    compare_run,
    freeze_reference,
    require_generated,
)

ROOT = Path(__file__).resolve().parents[1]


def fixture(tmp_path):
    root, baseline = tmp_path / "run", tmp_path / "reference"
    for directory in [root, baseline]:
        (directory / ASSETS / "tables").mkdir(parents=True)
        (directory / ASSETS / "figures").mkdir()
        (directory / "publication").mkdir()
    (root / "publication/asset-sources.json").write_text(
        json.dumps({"additional_data": {"tables/results.csv": "results/results.csv"}})
    )
    data = b"cell,count,success,recovery\n0,50,True,71.78125\n"
    for directory in [root, baseline]:
        (directory / ASSETS / "tables/results.csv").write_bytes(data)
        (directory / ASSETS / "manifest.json").write_text(
            json.dumps(
                {
                    "figures": [],
                    "tables": [],
                    "additional_data": [
                        {"path": "tables/results.csv", "sha256": hashlib.sha256(data).hexdigest()}
                    ],
                }
            )
        )
    return root, baseline


def test_changed_result_fails_even_with_refreshed_candidate_hash(tmp_path):
    root, baseline = fixture(tmp_path)
    table = root / ASSETS / "tables/results.csv"
    table.write_text(table.read_text().replace("71.78125", "0.0"))
    manifest = json.loads((root / ASSETS / "manifest.json").read_text())
    manifest["additional_data"][0]["sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
    (root / ASSETS / "manifest.json").write_text(json.dumps(manifest))
    result = compare_run(root, baseline, "all")
    assert result["status"] == "differs"
    assert result["files"][0]["column"] == "recovery"


@pytest.mark.parametrize("change", ["flag", "count", "missing", "duplicate", "nan", "large"])
def test_scientific_differences_fail(tmp_path, change):
    root, baseline = fixture(tmp_path)
    table = root / ASSETS / "tables/results.csv"
    data = table.read_text()
    changes = {
        "flag": data.replace("True", "False"),
        "count": data.replace(",50,", ",49,"),
        "missing": data.splitlines()[0] + "\n",
        "duplicate": data + data.splitlines()[1] + "\n",
        "nan": data.replace("71.78125", "nan"),
        "large": data.replace("71.78125", "71.78126"),
    }
    table.write_text(changes[change])
    assert compare_run(root, baseline, "all")["status"] == "differs"


def test_tiny_roundoff_is_reported_and_accepted(tmp_path):
    root, baseline = fixture(tmp_path)
    table = root / ASSETS / "tables/results.csv"
    table.write_text(table.read_text().replace("71.78125", "71.78125000000001"))
    result = compare_run(root, baseline, "all")
    assert result["status"] == "reproduced"
    assert 0 < result["files"][0]["max_abs_error"] < 1e-12


def test_stale_figure_and_export_rewrite_cannot_satisfy_generator(tmp_path):
    root, _ = fixture(tmp_path)
    (root / "publication/catalog.json").write_text(
        json.dumps({"figures": [{"publication_label": "EXAMPLE", "formats": ["svg", "html"]}]})
    )
    (root / "publication/stage-outputs.json").write_text(
        json.dumps({"analysis": ["results/results.csv"]})
    )
    old = str(ASSETS / "figures/EXAMPLE.svg")
    (root / old).write_text("<svg>old</svg>")
    with pytest.raises(ValueError, match="old files do not count"):
        require_generated(root, "figures", set())
    require_generated(root, "figures", {old})
    (root / old).unlink()
    with pytest.raises(ValueError, match="EXAMPLE.svg"):
        require_generated(root, "figures", {old})
    with pytest.raises(ValueError, match="EXAMPLE.html"):
        require_generated(root, "interactive", {old})
    with pytest.raises(ValueError, match="results/results.csv"):
        require_generated(root, "analysis", set())


def test_reference_comes_from_commit_not_modified_worktree(tmp_path):
    root, _ = fixture(tmp_path)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "reference",
        ],
        cwd=root,
        check=True,
    )
    table = root / ASSETS / "tables/results.csv"
    table.write_text("wrong\n")
    reference = tmp_path / "frozen"
    commit = freeze_reference(root, reference)
    assert len(commit) == 40
    assert b"71.78125" in (reference / ASSETS / "tables/results.csv").read_bytes()
    assert compare_run(root, reference, "all")["status"] == "differs"


def test_svg_normalization_keeps_geometry(tmp_path):
    a, b = tmp_path / "a.svg", tmp_path / "b.svg"
    a.write_text(
        '<svg><dc:date>yesterday</dc:date><path id="p1234567890" d="M 1 2"/>'
        '<use href="#p1234567890"/></svg>'
    )
    b.write_text(a.read_text().replace("yesterday", "today").replace("p1234567890", "p9876543210"))
    assert compare_file(a, b)["status"] == "equivalent"
    b.write_text(b.read_text().replace("M 1 2", "M 1 3"))
    assert compare_file(a, b)["status"] == "differs"


def test_interactive_data_changes_fail(tmp_path):
    a, b = tmp_path / "a.html", tmp_path / "b.html"
    a.write_text('<script id="ppk-data" type="application/json">{"count":50,"score":0.9}</script>')
    b.write_text(a.read_text().replace('"count":50', '"count":49'))
    assert compare_file(a, b)["status"] == "differs"
    b.write_text(a.read_text().replace('"score":0.9', '"score":0.9000000000000001'))
    assert compare_file(a, b)["status"] == "equivalent"


def test_pdf_object_order_is_ignored_but_drawing_changes_fail(tmp_path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, NameObject, TextStringObject

    def pdf(path, padding, drawing):
        writer = PdfWriter()
        if padding:
            writer._add_object(TextStringObject("unused object changes resource numbering"))
        page = writer.add_blank_page(100, 100)
        stream = DecodedStreamObject()
        stream.set_data(drawing)
        page[NameObject("/Contents")] = writer._add_object(stream)
        with path.open("wb") as handle:
            writer.write(handle)

    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    pdf(a, False, b"0 0 m 10 10 l S")
    pdf(b, True, b"0 0 m 10 10 l S")
    assert compare_file(a, b)["status"] == "equivalent"
    pdf(b, True, b"0 0 m 20 20 l S")
    assert compare_file(a, b)["status"] == "differs"


@pytest.mark.parametrize(
    ("changed", "allow_differences"), [(False, False), (True, False), (True, True)]
)
def test_stage_comparison_controls_whether_next_stage_runs(
    tmp_path, monkeypatch, changed, allow_differences
):
    import importlib.util
    import shutil
    import sys

    root, _ = fixture(tmp_path)
    scripts = root / "scripts"
    scripts.mkdir()
    shutil.copy2(ROOT / "scripts/publication_stage.py", scripts)
    (root / "publication/input-manifest.json").write_text(json.dumps({"files": []}))
    (root / "publication/catalog.json").write_text(json.dumps({"figures": []}))
    (root / "publication/stage-outputs.json").write_text(
        json.dumps({"analysis": ["results/results.csv"]})
    )
    (root / "results").mkdir()
    data = (root / ASSETS / "tables/results.csv").read_text()
    if changed:
        data = data.replace("71.78125", "0.0")
    (scripts / "produce.py").write_text(
        f"from pathlib import Path\nPath('results/results.csv').write_text({data!r})\n"
    )
    (scripts / "next.py").write_text(
        "from pathlib import Path\nPath('results/next-stage').write_text('ran')\n"
    )
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "baseline",
        ],
        cwd=root,
        check=True,
    )
    spec = importlib.util.spec_from_file_location(
        "repro_test", ROOT / "scripts/reproduce_publication.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(root)
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "RUN", root / "reports/reproduction-runs")
    monkeypatch.setattr(module, "MANIFEST", root / "publication/input-manifest.json")
    monkeypatch.setattr(
        module, "STAGES", {"analysis": [["scripts/produce.py"]], "figures": [["scripts/next.py"]]}
    )
    argv = ["reproduce_publication"]
    if allow_differences:
        argv.append("--allow-output-differences")
    monkeypatch.setattr(sys, "argv", argv)
    if changed and not allow_differences:
        with pytest.raises(SystemExit) as error:
            module.main()
        assert error.value.code == 1
        assert not (root / "results/next-stage").exists()
    else:
        module.main()
        assert (root / "results/next-stage").exists()
    comparison = json.loads((module.RUN / "comparison.json").read_text())
    assert comparison["status"] == ("differs" if changed else "reproduced")
    if allow_differences:
        assert comparison["stages"]["analysis"]["status"] == "differs"
        assert comparison["files"][0]["status"] == "exact"

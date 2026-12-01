"""Publication preflight, generated prerequisites and empirical checkpoint packaging."""

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The interactive BETAHEATMAPS view is drawn from the analysis-stage cell table.
INTERACTIVE_PREREQUISITES = ["results/topology_target_comparison/cells.csv"]


def script(name, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_empirical_inputs_are_present_and_stage_scoped(monkeypatch):
    module = script("reproduce_publication", monkeypatch)
    manifest = json.loads((ROOT / "publication/input-manifest.json").read_text())
    inputs = module.required_inputs(manifest, "all")
    empirical = [r for r in inputs if r["path"].startswith("results/ppk1_")]
    assert {Path(r["path"]).name for r in empirical} == {
        "curves.parquet",
        "benchmark_curve.csv",
        "sampling_summary.csv",
        "example_support.csv",
        "group_representation_draws.csv",
        "group_representation_summary.csv",
    }
    assert all(len(r["sha256"]) == 64 for r in empirical)
    analysis = module.required_inputs(manifest, "analysis")
    assert not any("ppk1" in row["path"] for row in analysis)
    validate = module.required_inputs(manifest, "validate")
    assert not any(row["path"].startswith("results/") for row in validate)


@pytest.mark.parametrize("changed", [False, True])
def test_empirical_preflight_fails_before_work(tmp_path, monkeypatch, capsys, changed):
    module = script("reproduce_publication", monkeypatch)
    row = {
        "path": "results/ppk1_empirical_sampling/curves.parquet",
        "sha256": hashlib.sha256(b"original").hexdigest(),
        "stages": ["figures", "interactive"],
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": [row]}))
    if changed:
        target = tmp_path / row["path"]
        target.parent.mkdir(parents=True)
        target.write_bytes(b"changed")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "MANIFEST", manifest)
    monkeypatch.setattr(sys, "argv", ["reproduce_publication.py", "--verify-input-hashes"])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 1
    assert row["path"] in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()


def test_existing_empirical_html_cannot_mask_missing_inputs(tmp_path, monkeypatch):
    module = script("export_interactive_figures", monkeypatch)
    import ppk1_curve_explorer
    import publication_figures

    target = tmp_path / "old.html"
    target.write_text("published but not rebuilt")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(publication_figures, "figure_path", lambda *args: target)
    monkeypatch.setattr(ppk1_curve_explorer, "figure_path", lambda *args: target)
    with pytest.raises(FileNotFoundError, match="existing published HTML"):
        module.export_ppk1_figure()
    assert target.read_text() == "published but not rebuilt"


@pytest.mark.parametrize("missing", [*INTERACTIVE_PREREQUISITES, "all"])
@pytest.mark.parametrize("check_only", [False, True])
def test_interactive_preflight_requires_generated_prerequisites(
    tmp_path, monkeypatch, capsys, missing, check_only
):
    module = script("reproduce_publication", monkeypatch)
    manifest = json.loads((ROOT / "publication/input-manifest.json").read_text())
    # Use the actual stage prerequisites; omit unrelated frozen data for this check.
    manifest["files"] = []
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps(manifest))
    for name in INTERACTIVE_PREREQUISITES:
        if missing not in {name, "all"}:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("generated")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RUN", tmp_path / "reports/reproduction-runs")
    monkeypatch.setattr(module, "MANIFEST", inputs)

    def unexpected_subprocess(*args, **kwargs):
        pytest.fail("Interactive execution started before prerequisite validation")

    monkeypatch.setattr(module.subprocess, "run", unexpected_subprocess)
    arguments = ["reproduce_publication.py", "--stage", "interactive", "--verify-input-hashes"]
    monkeypatch.setattr(sys, "argv", arguments + (["--check-inputs"] if check_only else []))
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 1
    output = capsys.readouterr()
    for name in INTERACTIVE_PREREQUISITES if missing == "all" else [missing]:
        assert name in output.err
    assert "python scripts/reproduce_publication.py --stage analysis" in output.err
    assert "Then retry the interactive stage" in output.err
    assert "Found all" not in output.out
    assert not module.RUN.exists()


def test_interactive_prerequisites_are_presence_only_and_not_full_build_inputs(
    tmp_path, monkeypatch, capsys
):
    module = script("reproduce_publication", monkeypatch)
    manifest = json.loads((ROOT / "publication/input-manifest.json").read_text())
    manifest["files"] = []
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps(manifest))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "MANIFEST", inputs)
    # A complete run generates these files before consuming them.
    monkeypatch.setattr(sys, "argv", ["reproduce_publication.py", "--check-inputs"])
    module.main()
    for name in INTERACTIVE_PREREQUISITES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Newly generated content, no frozen hash")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reproduce_publication.py",
            "--stage",
            "interactive",
            "--check-inputs",
            "--verify-input-hashes",
        ],
    )
    module.main()
    count = len(INTERACTIVE_PREREQUISITES)
    assert f"Found all {count} required files for stage interactive" in capsys.readouterr().out


def test_record_inputs_preserves_generated_interactive_prerequisites(tmp_path, monkeypatch):
    module = script("reproduce_publication", monkeypatch)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (tmp_path / "publication").mkdir()
    shutil.copy2(ROOT / "scripts/publication_stage.py", scripts)
    (scripts / "produce.py").write_text(
        "from pathlib import Path\n"
        f"for name in {INTERACTIVE_PREREQUISITES!r}:\n"
        "    Path(name).parent.mkdir(parents=True, exist_ok=True)\n"
        "    Path(name).write_text('generated')\n"
    )
    (scripts / "consume.py").write_text(
        "from pathlib import Path\n"
        f"for name in {INTERACTIVE_PREREQUISITES!r}:\n"
        "    assert Path(name).read_text() == 'generated'\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RUN", tmp_path / "reports/reproduction-runs")
    monkeypatch.setattr(module, "MANIFEST", tmp_path / "publication/input-manifest.json")
    monkeypatch.setattr(
        module,
        "STAGES",
        {"figures": [["scripts/produce.py"]], "interactive": [["scripts/consume.py"]]},
    )
    monkeypatch.setattr(sys, "argv", ["reproduce_publication.py", "--record-inputs"])
    assets = tmp_path / "reports/publication-assets"
    assets.mkdir(parents=True)
    (assets / "manifest.json").write_text("{}")
    monkeypatch.setattr(module, "freeze_reference", lambda *a: "test-commit")
    monkeypatch.setattr(module, "require_generated", lambda *a: None)
    monkeypatch.setattr(module, "compare_run", lambda *a: {"status": "reproduced", "files": []})
    module.main()
    recorded = json.loads(module.MANIFEST.read_text())
    assert recorded["stage_prerequisites"]["interactive"] == sorted(INTERACTIVE_PREREQUISITES)
    assert not any(row["path"] in INTERACTIVE_PREREQUISITES for row in recorded["files"])


def test_validation_preflight_requires_asset_manifest(tmp_path, monkeypatch, capsys):
    module = script("reproduce_publication", monkeypatch)
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"files": []}))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "MANIFEST", manifest)
    monkeypatch.setattr(
        sys, "argv", ["reproduce_publication.py", "--stage", "validate", "--check-inputs"]
    )
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 1
    assert "reports/publication-assets/manifest.json" in capsys.readouterr().err


def test_empirical_bundle_is_deterministic_and_selected(tmp_path, monkeypatch):
    import tarfile

    module = script("package_publication_data", monkeypatch)
    rows = []
    for name in ["results/simulation.csv", "results/ppk1_empirical_sampling/curves.parquet"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        rows.append({"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (tmp_path / "publication").mkdir()
    (tmp_path / "publication/input-manifest.json").write_text(json.dumps({"files": rows}))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    outputs = [tmp_path / "first.tar.gz", tmp_path / "second.tar.gz"]
    for output in outputs:
        monkeypatch.setattr(
            sys, "argv", ["package_publication_data.py", str(output), "--component", "ppk1"]
        )
        module.main()
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    with tarfile.open(outputs[0]) as archive:
        assert "results/simulation.csv" not in archive.getnames()
        assert archive.extractfile(rows[1]["path"]).read() == rows[1]["path"].encode()
    assert outputs[0].with_suffix(".gz.sha256").is_file()

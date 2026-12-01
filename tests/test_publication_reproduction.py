"""Guard the publication workflow against missing or changed checkpoint data."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_checkpoint_stops_before_build(tmp_path, monkeypatch, capsys):
    module = load_script("reproduce_publication")
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"files": [{"path": "results/missing.csv"}]}))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "MANIFEST", manifest)
    monkeypatch.setattr(module.sys, "argv", ["reproduce_publication.py", "--check-inputs"])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 1
    assert "results/missing.csv" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()


def test_hash_mismatch_stops_before_build(tmp_path, monkeypatch, capsys):
    module = load_script("reproduce_publication")
    source = tmp_path / "result.csv"
    source.write_text("changed\n")
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"files": [{"path": "result.csv", "sha256": "incorrect"}]}))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "MANIFEST", manifest)
    monkeypatch.setattr(
        module.sys, "argv", ["reproduce_publication.py", "--check-inputs", "--verify-input-hashes"]
    )
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 1
    assert "Checkpoint hashes differ" in capsys.readouterr().err


def test_every_exported_figure_and_table_has_catalog_entry():
    catalog = json.loads((ROOT / "publication/catalog.json").read_text())
    exported = json.loads((ROOT / "reports/publication-assets/manifest.json").read_text())
    assert {r["id"] for r in catalog["figures"]} == {r["id"] for r in exported["figures"]}
    for row in catalog["figures"]:
        for generator in row["generator"].split(" + "):
            assert (ROOT / generator.split(":")[0]).is_file()


def test_current_catalog_has_unique_numbers_and_export_paths():
    catalog = json.loads((ROOT / "publication/catalog.json").read_text())["figures"]
    exported = json.loads((ROOT / "reports/publication-assets/manifest.json").read_text())
    assert len({f["number"] for f in catalog}) == len(catalog)
    assert [(f["number"], f["id"]) for f in catalog] == [
        (f["number"], f["id"]) for f in exported["figures"]
    ]
    expected = {r["path"] for f in exported["figures"] for r in f["files"]}
    assert len(expected) == sum(len(f["files"]) for f in exported["figures"])
    assert all(Path(path).parts[0] == "figures" for path in expected)


def test_figure_one_and_interactive_views_are_retained():
    module = load_script("publication_figures")
    stems = module.static_figure_stems(ROOT)
    assert "INTROFIG" in stems
    assert {"BETAHEATMAPS", "BETAHEATMAPS_whole_curve", "BETAHEATMAPS_target_difference"} <= stems
    assert {"design_and_expectation", "recovery_corner_curves", "trees"}.isdisjoint(stems)


def test_packager_rejects_changed_data_without_creating_archive(tmp_path, monkeypatch):
    module = load_script("package_publication_data")
    (tmp_path / "publication").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "results/input.csv").write_text("changed")
    (tmp_path / "publication/input-manifest.json").write_text(
        json.dumps({"files": [{"path": "results/input.csv", "sha256": "incorrect"}]})
    )
    destination = tmp_path / "data.tar.gz"
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(
        module.sys if hasattr(module, "sys") else __import__("sys"),
        "argv",
        ["package_publication_data.py", str(destination)],
    )
    with pytest.raises(SystemExit):
        module.main()
    assert not destination.exists()


def test_packager_round_trip_and_no_overwrite(tmp_path, monkeypatch):
    import hashlib
    import sys
    import tarfile

    module = load_script("package_publication_data")
    (tmp_path / "publication").mkdir()
    (tmp_path / "results").mkdir()
    data = b"family,cv\n0,1.2\n"
    (tmp_path / "results/input.csv").write_bytes(data)
    (tmp_path / "publication/input-manifest.json").write_text(
        json.dumps(
            {"files": [{"path": "results/input.csv", "sha256": hashlib.sha256(data).hexdigest()}]}
        )
    )
    destination = tmp_path / "data.tar.gz"
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["package_publication_data.py", str(destination)])
    module.main()
    before = destination.read_bytes()
    with tarfile.open(destination) as archive:
        assert archive.extractfile("results/input.csv").read() == data
        assert "publication/input-manifest.json" in archive.getnames()
    with pytest.raises(FileExistsError):
        module.main()
    assert destination.read_bytes() == before


def test_public_workflow_does_not_build_report():
    module = load_script("reproduce_publication")
    assert "report" not in module.STAGES
    commands = [word for stage in module.STAGES.values() for command in stage for word in command]
    assert not any("build_explorable_report" in word for word in commands)


def test_export_writes_candidate_manifest_without_changing_reference(tmp_path, monkeypatch):
    """Export hashes candidate files without changing the published reference."""
    import hashlib

    module = load_script("export_analysis_assets")
    dest = tmp_path / "reports/publication-assets"
    dest.mkdir(parents=True)
    (tmp_path / "publication").mkdir()
    (tmp_path / "source.csv").write_text("value\n1\n")
    (dest / "figures").mkdir()
    (dest / "figures/example.png").write_bytes(b"figure data")
    (dest / "figures/interactive.html").write_text("<html>canonical interactive figure</html>")
    (dest / "manifest.json").write_text(
        json.dumps(
            {
                "figures": [
                    {
                        "id": "example",
                        "files": [
                            {"path": "figures/example.png"},
                            {"path": "figures/interactive.html"},
                        ],
                    }
                ],
                "additional_data": [{"path": "tables/example.csv"}],
                "tables": [],
            }
        )
    )
    (tmp_path / "publication/asset-sources.json").write_text(
        json.dumps({"additional_data": {"tables/example.csv": "source.csv"}})
    )
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "DEST", dest)
    original_manifest = (dest / "manifest.json").read_bytes()
    module.main()
    assert (dest / "manifest.json").read_bytes() == original_manifest
    manifest = json.loads(
        (tmp_path / "reports/reproduction-runs/candidate-manifest.json").read_text()
    )
    html = dest / "figures/interactive.html"
    assert html.read_text() == "<html>canonical interactive figure</html>"
    assert (
        manifest["figures"][0]["files"][1]["sha256"]
        == hashlib.sha256(html.read_bytes()).hexdigest()
    )
    assert not (tmp_path / "reports/interactive-figures").exists()
    assert not (tmp_path / "reports/figures").exists()
    for source, row in [
        ("reports/publication-assets/figures/example.png", manifest["figures"][0]["files"][0]),
        ("source.csv", manifest["additional_data"][0]),
    ]:
        assert (dest / row["path"]).read_bytes() == (tmp_path / source).read_bytes()
        assert row["sha256"] == hashlib.sha256((dest / row["path"]).read_bytes()).hexdigest()


def test_publication_dataset_overrides_historical_shell_setting(tmp_path, monkeypatch):
    from types import SimpleNamespace

    module = load_script("reproduce_publication")
    (tmp_path / "publication").mkdir()
    manifest = tmp_path / "publication/input-manifest.json"
    manifest.write_text(json.dumps({"files": []}))
    (tmp_path / "publication/grouping-dataset.json").write_text(
        json.dumps({"results_directory": "results/focal_family"})
    )
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("TZE_GROUPING_RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RUN", tmp_path / "reports/reproduction-runs")
    monkeypatch.setattr(module, "MANIFEST", manifest)
    monkeypatch.setattr(module, "STAGES", {"analysis": [["fake.py"]]})
    monkeypatch.setattr(module.sys, "argv", ["reproduce_publication.py"])
    monkeypatch.setattr(module.platform, "platform", lambda: "test-platform")
    monkeypatch.setenv("TZE_GROUPING_FIGURES", "results/old-experiment/figures")
    assets = tmp_path / "reports/publication-assets"
    assets.mkdir(parents=True)
    (assets / "manifest.json").write_text("{}")
    monkeypatch.setattr(module, "freeze_reference", lambda *a: "test-commit")
    monkeypatch.setattr(module, "require_generated", lambda *a: None)
    monkeypatch.setattr(module, "compare_run", lambda *a: {"status": "reproduced", "files": []})
    selected = []

    def run(command, **kwargs):
        selected.append(kwargs["env"]["TZE_GROUPING_RESULTS"])
        assert "TZE_GROUPING_FIGURES" not in kwargs["env"]
        Path(command[2]).write_text("[]")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", run)
    module.main()
    assert selected == [str(tmp_path / "results/focal_family")]


@pytest.mark.parametrize("problem", ["extra", "changed"])
def test_validation_rejects_obsolete_or_changed_tables(tmp_path, monkeypatch, problem):
    import hashlib
    import runpy

    for folder in [
        "scripts",
        "publication",
        "reports/publication-assets/figures",
        "reports/publication-assets/tables",
    ]:
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    script = tmp_path / "scripts/validate_publication.py"
    script.write_text((ROOT / "scripts/validate_publication.py").read_text())
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    (tmp_path / "publication/catalog.json").write_text(json.dumps({"figures": []}))
    assets = tmp_path / "reports/publication-assets"
    table = assets / "tables/example.csv"
    table.write_text("value\n1\n")
    (assets / "manifest.json").write_text(
        json.dumps(
            {
                "figures": [],
                "additional_data": [],
                "tables": [
                    {
                        "path": "tables/example.csv",
                        "sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    runpy.run_path(str(script))
    if problem == "extra":
        (assets / "tables/obsolete.csv").write_text("old result\n")
        expected = "obsolete.csv"
    else:
        table.write_text("value\n2\n")
        expected = "example.csv"
    with pytest.raises(AssertionError, match=expected):
        runpy.run_path(str(script))

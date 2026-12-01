"""Alternative PPK1 runs must not modify canonical results or publication assets."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def script(name, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_custom_scoring_forwards_isolated_destinations(tmp_path, monkeypatch):
    module = script("ppk1_all_pairs_scores", monkeypatch)
    command = module.sampling_command(tmp_path / "scores")
    assert command[command.index("--output") + 1] == str(tmp_path / "scores/sampling")
    assert command[command.index("--figure-output") + 1] == str(
        tmp_path / "scores/sampling/figures"
    )
    canonical = module.sampling_command(ROOT / "results/ppk1_all_pairs")
    assert canonical[canonical.index("--output") + 1] == str(
        ROOT / "results/ppk1_empirical_sampling"
    )


def test_custom_saved_data_routes_figures_locally(tmp_path, monkeypatch):
    module = script("ppk1_empirical_sampling", monkeypatch)
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setattr(module.pd, "read_csv", lambda *a: pd.DataFrame())
    monkeypatch.setattr(module.pd, "read_parquet", lambda *a: pd.DataFrame())
    destinations = []
    monkeypatch.setattr(module, "figures", lambda *a, **kw: destinations.append(kw["output_dir"]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sampling",
            "--figures-only",
            "--config",
            str(config),
            "--output",
            str(tmp_path / "sampling"),
        ],
    )
    module.main()
    assert destinations == [tmp_path / "sampling/figures"]


def test_figure_writer_and_explorer_preserve_canonical_assets(tmp_path, monkeypatch):
    module = script("ppk1_empirical_sampling", monkeypatch)
    import matplotlib.pyplot as plt
    import ppk1_curve_explorer

    watched = [
        ROOT / "reports/publication-assets/manifest.json",
        ROOT / "reports/figure-dimensions.json",
        *(ROOT / "reports/publication-assets/figures").glob("EMPIRICAL*.*"),
    ]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in watched}
    output = tmp_path / "figures"
    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 0])
    module.save_empirical_figure(fig, output_dir=output)
    plt.close(fig)
    monkeypatch.setattr(ppk1_curve_explorer, "explorer_data", lambda *a: {"count": 2})
    ppk1_curve_explorer.write_explorer(None, None, None, {}, output_dir=output)
    assert {p.suffix for p in output.glob("EMPIRICALRECOVERY.*")} == {".png", ".svg", ".pdf"}
    assert (output / "EMPIRICALCURVES.html").exists()
    assert (output / "figure-dimensions.json").exists()
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in watched}


def test_custom_figures_under_reports_preserve_canonical_dimensions(tmp_path, monkeypatch):
    module = script("ppk1_empirical_sampling", monkeypatch)
    import matplotlib.pyplot as plt
    import standardize_report_figures

    reports = tmp_path / "reports"
    reports.mkdir()
    metadata = reports / "figure-dimensions.json"
    metadata.write_text(json.dumps({"EMPIRICALRECOVERY": {"width": "canonical sentinel"}}))
    before = metadata.read_bytes()
    canonical = reports / "publication-assets/figures"
    monkeypatch.setattr(standardize_report_figures, "ROOT", tmp_path)
    monkeypatch.setattr(
        module,
        "figure_path",
        lambda key, extension="png": canonical / f"EMPIRICALRECOVERY.{extension}",
    )
    output = reports / "custom-figures"
    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 0])
    try:
        module.save_empirical_figure(fig, output_dir=output)
    finally:
        plt.close(fig)
    assert metadata.read_bytes() == before
    assert (output / "figure-dimensions.json").exists()


def test_input_verification_defaults_to_run_local_audit(tmp_path, monkeypatch):
    module = script("audit_ppk1_inputs", monkeypatch)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "audit", lambda *a: {"status": "passed"})
    monkeypatch.setattr(sys, "argv", ["audit_ppk1_inputs"])
    module.main()
    assert (tmp_path / "reports/reproduction-runs/ppk1-input-audit.json").exists()
    assert not (tmp_path / "docs/evidence/ppk1/audit.json").exists()

"""Fresh focal-family runs use only the selected study and active interpreter."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def script(name, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selected_nested_audit_is_required(tmp_path, monkeypatch):
    module = script("sampling_search_rerun", monkeypatch)
    selected = tmp_path / "results/focal_family_smoke/nested_sampling"
    selected.mkdir(parents=True)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "NESTED", selected)
    (selected / "audit.json").write_text(json.dumps({"status": "passed"}))
    module.validate_selected_audit()  # Historical directory is absent.
    historical = tmp_path / "results/nested_sampling"
    historical.mkdir()
    (historical / "audit.json").write_text(json.dumps({"status": "passed"}))
    (selected / "audit.json").write_text(json.dumps({"status": "failed"}))
    with pytest.raises(ValueError, match="Selected nested-sampling audit"):
        module.validate_selected_audit()
    (selected / "audit.json").unlink()
    with pytest.raises(FileNotFoundError):
        module.validate_selected_audit()


def test_subset_search_uses_running_interpreter(monkeypatch):
    module = script("sampling_search_rerun", monkeypatch)
    monkeypatch.setattr(module, "design_counts", lambda: (1, 1, 1))
    calls = []

    def stop_after_command(command, **kwargs):
        calls.append(command)
        raise RuntimeError("stop before external tool")

    monkeypatch.setattr(module.subprocess, "run", stop_after_command)
    with pytest.raises(RuntimeError, match="stop before external tool"):
        module.main()
    assert calls[0][0] == sys.executable

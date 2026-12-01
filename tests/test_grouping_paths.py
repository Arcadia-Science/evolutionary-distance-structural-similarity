"""Current data must be the default; historical replay must be explicit."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_paths():
    spec = importlib.util.spec_from_file_location(
        "grouping_paths_check", ROOT / "src/twilight_zone_explorer/grouping_paths.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_is_current_focal_study(monkeypatch):
    monkeypatch.delenv("TZE_GROUPING_RESULTS", raising=False)
    paths = load_paths()
    assert paths.BASE == ROOT / "results/focal_family"
    assert paths.SOURCE == paths.BASE / "focal_family_grouping"
    assert paths.POOLED == paths.BASE / "sampling_recovery"
    assert paths.SEPARATE == paths.BASE / "separate_group_recovery"


def test_historical_study_requires_explicit_override(monkeypatch):
    monkeypatch.setenv("TZE_GROUPING_RESULTS", str(ROOT / "results"))
    paths = load_paths()
    assert paths.SOURCE == ROOT / "results/mixed_family_confirmation"
    assert paths.POOLED == ROOT / "results/sampling_recovery"


def test_missing_focal_study_does_not_fall_back(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("TZE_GROUPING_RESULTS", str(tmp_path / "focal_family_smoke"))
    paths = load_paths()
    assert paths.SOURCE == tmp_path / "focal_family_smoke/focal_family_grouping"
    with pytest.raises(FileNotFoundError):
        paths.design_counts()

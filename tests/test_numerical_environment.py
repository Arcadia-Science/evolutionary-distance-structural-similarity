import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from twilight_zone_explorer import numerical_environment as numerical
from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.io import write_parquet
from twilight_zone_explorer.sampling_recovery import fit_selected
from twilight_zone_explorer.sweep import _is_reusable, aggregate

ROOT = Path(__file__).resolve().parents[1]


def test_same_version_different_build_is_rejected(monkeypatch):
    current = copy.deepcopy(numerical.numerical_environment())
    expected = copy.deepcopy(current)
    current.pop("signature")
    current["numpy_build"] = {"blas": "different-backend-same-version"}
    current["signature"] = numerical.signature(current)
    assert current["numpy"] == expected["numpy"]
    monkeypatch.setattr(numerical, "numerical_environment", lambda: current)
    with pytest.raises(ValueError, match="Numerical build differs"):
        numerical.require_numerical_environment(expected)


def test_resume_and_aggregation_reject_changed_numerical_build(tmp_path, monkeypatch):
    import twilight_zone_explorer.sweep as sweep

    cfg = load_config(ROOT / "config/mvp_fast.yaml")
    cells = tmp_path / "cells"
    cells.mkdir()
    write_parquet(pd.DataFrame({"cell_id": [0]}), cells / "cell_00000.parquet", cfg)
    assert _is_reusable(cells, {"cell_id": 0}, cfg)
    monkeypatch.setattr(sweep, "numerical_environment", lambda: {"signature": "other-build"})
    assert not _is_reusable(cells, {"cell_id": 0}, cfg)
    with pytest.raises(ValueError, match="numerical provenance"):
        aggregate(tmp_path, cfg)


@pytest.mark.reproducibility
def test_historical_flat_fit_fixture_in_reference_build():
    fixture = json.loads((ROOT / "tests/data/ou_profile_flat_minimum.json").read_text())
    if numerical.numerical_environment()["signature"] != fixture["numerical_signature"]:
        pytest.skip("Historical exact-fit fixture requires the documented artifact-locked build")
    x, y = np.array(fixture["x"]), np.array(fixture["y"])
    actual = fit_selected(x, y, np.ones(len(x), dtype=bool), fixture["half_distance"])
    assert actual == fixture["expected"]

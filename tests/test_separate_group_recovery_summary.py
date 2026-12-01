"""Conditional diagnostic intervals must use the same families as their means."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def summary(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "separate_summary", scripts / "summarize_separate_group_recovery.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.conditional_summary


@pytest.mark.parametrize("metric", ["local_clean_rmse", "initial_log10_sd"])
def test_ineligible_families_do_not_change_conditional_interval(summary, metric):
    # Unequal eligible counts preserve family weights, not equal cell weights.
    finite = pd.DataFrame(
        {"cell": [0, 0, 1], "replicate": [0, 1, 0], metric: [1.0, 3.0, 8.0]}
    ).assign(size=32, predictor="inferred")
    missing = pd.DataFrame(
        {"cell": [0, 1, 2], "replicate": [2, 1, 0], metric: [np.nan, np.inf, -np.inf]}
    ).assign(size=32, predictor="inferred")
    expected = summary(finite, [metric], draws=1000)
    actual = summary(pd.concat([finite, missing], ignore_index=True), [metric], draws=1000)
    pd.testing.assert_frame_equal(actual, expected)
    row = actual.iloc[0]
    assert row["mean"] == pytest.approx(4.0)
    # Cell 1 always contributes 8; cell 0 contributes two resampled values.
    assert row.low == pytest.approx(10 / 3)
    assert row.high == pytest.approx(14 / 3)
    assert row.eligible_families == 3
    assert row.bootstrap_draws_with_data == 1000


def test_each_diagnostic_has_its_own_eligibility(summary):
    frame = pd.DataFrame(
        {
            "cell": [0, 0, 1],
            "replicate": [0, 1, 0],
            "local_clean_rmse": [2.0, 2.0, 2.0],
            "initial_log10_sd": [np.nan, 5.0, np.nan],
            "between_clean_rmse": [np.nan, np.nan, np.nan],
        }
    ).assign(size=32, predictor="inferred")
    result = summary(
        frame, ["local_clean_rmse", "initial_log10_sd", "between_clean_rmse"], draws=200
    ).set_index("metric")
    assert result.eligible_families.to_dict() == {
        "local_clean_rmse": 3,
        "initial_log10_sd": 1,
        "between_clean_rmse": 0,
    }
    for metric, value in [("local_clean_rmse", 2.0), ("initial_log10_sd", 5.0)]:
        assert result.loc[metric, ["mean", "low", "high"]].eq(value).all()
        assert result.loc[metric, "bootstrap_draws_with_data"] == 200
    assert result.loc["between_clean_rmse", ["mean", "low", "high"]].isna().all()
    assert result.loc["between_clean_rmse", "bootstrap_draws_with_data"] == 0

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from twilight_zone_explorer import budgets, regimes
from twilight_zone_explorer.io import read_parquet, write_parquet
from twilight_zone_explorer.pipeline import run_replicate
from twilight_zone_explorer.substitution import expected_identity

from .conftest import make_cfg
from .test_pipeline import CELL


def test_vectorized_recovery_matches_direct_binomial_sum():
    d = np.array([[0.0, 0.3, 1.0], [7.5, 40.0, 100.0]])
    for tol in regimes.ALL_SCENARIOS:
        table = regimes.dhat_table(300)
        actual = regimes.r_of_d(d, 300, tol)
        expected = np.empty(d.shape)
        for index in np.ndindex(d.shape):
            value = d[index]
            acceptable = np.isfinite(table) & (abs(table - value) <= tol.tolerance_at(value))
            expected[index] = binom.pmf(np.arange(301), 300, expected_identity(value))[
                acceptable
            ].sum()
        np.testing.assert_allclose(actual, expected, atol=1e-13)


def test_constant_and_tiny_variance_use_consistent_accounting():
    zones = ["daylight"] * 100
    for spread in (0.0, 1e-12):
        s = 0.6 + np.linspace(0.0, spread, 100)
        b = budgets.variation_budget(s, zones)
        w = budgets.weighted_variation(s, np.ones(100))
        snr = budgets.zone_signal_to_noise(s, zones, 1.0)
        assert b["V_total"] == w["V_weighted"] == snr["W_daylight"]
        assert b["shares_available"] == (spread > 0)
        if spread == 0:
            assert np.isnan(w["F_weighted"])
        else:
            assert w["F_weighted"] == 1.0


def test_pipeline_preserves_all_pairs_and_resolution_metadata(tmp_path):
    cfg = make_cfg()
    rows = run_replicate(CELL, 0, cfg)
    assert len(rows) == len(cfg.inference.candidate_forms)
    for scenario in cfg.resolution_scenarios:
        prefix = f"regime__{scenario.label}__"
        row = rows[0]
        assert row[prefix + "n_pairs"] == CELL["n_taxa"] * (CELL["n_taxa"] - 1) // 2
        assert row[prefix + "seq_length_actual"] == CELL["seq_length"]
        np.testing.assert_allclose(
            sum(row[prefix + "V_" + z] for z in budgets.ZONES), row[prefix + "V_total"]
        )
    path = write_parquet(pd.DataFrame(rows), tmp_path / "fits.parquet", cfg)
    restored, meta = read_parquet(path)
    assert restored.shape == pd.DataFrame(rows).shape
    assert meta["budget_version"] == budgets.BUDGET_VERSION
    assert len(json.loads(meta["resolution_scenarios"])) == 3
    assert json.loads(meta["sequence_lengths_actual"]) == [CELL["seq_length"]]
    assert len(meta["source_fingerprint"]) == 64

    from twilight_zone_explorer.sweep import aggregate

    write_parquet(pd.DataFrame(rows), tmp_path / "cells" / "cell_00000.parquet", cfg)
    _, power_path = aggregate(tmp_path, cfg)
    power, _ = read_parquet(power_path)
    assert power.replicates.iloc[0] == 1
    assert power[prefix + "V_total__n_defined"].iloc[0] == 1
    # A legacy or incompatible file must not acquire the current metric stamp.
    pd.DataFrame(rows).to_parquet(tmp_path / "cells" / "cell_00000.parquet")
    with pytest.raises(ValueError, match="incompatible"):
        aggregate(tmp_path, cfg)

"""Validate paired inference, boundary uncertainty and family resampling."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from statsmodels.stats.contingency_tables import mcnemar

spec = importlib.util.spec_from_file_location(
    "paired_recovery", Path(__file__).resolve().parents[1] / "scripts/paired_recovery_comparison.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize("counts", [(15, 20, 5, 10), (0, 50, 0, 0), (50, 0, 0, 0), (0, 4, 4, 42)])
def test_paired_test_matches_reference_and_reverses(counts):
    both, b, c, neither = counts
    true = [1] * (both + b) + [0] * (c + neither)
    sequence = [1] * both + [0] * b + [1] * c + [0] * neither
    result = module.paired_statistics(true, sequence)
    reverse = module.paired_statistics(sequence, true)
    reference = mcnemar([[both, b], [c, neither]], exact=True)
    assert result["p_exact"] == pytest.approx(reference.pvalue)
    assert result["loss_pp"] == pytest.approx(100 * (b - c) / 50)
    assert reverse["loss_pp"] == -result["loss_pp"]
    assert reverse["ci_low_pp"] == pytest.approx(-result["ci_high_pp"])
    assert result["ci_low_pp"] <= result["loss_pp"] <= result["ci_high_pp"]
    assert result["ci_high_pp"] > result["ci_low_pp"]


def test_bootstrap_does_not_treat_repeated_timings_as_independent():
    blocks = [np.array([[[1, 0]], [[0, -1]], [[-1, 1]], [[1, 1]]])]
    repeated = [np.repeat(blocks[0], 16, axis=1)]
    actual = module.bootstrap_grid(blocks, repeats=500, seed=5)
    np.testing.assert_array_equal(actual, module.bootstrap_grid(repeated, repeats=500, seed=5))
    assert np.std(actual[:, 0]) > 0

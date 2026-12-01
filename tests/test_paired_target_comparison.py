"""Paired targets must retain discordance and repeated-family dependence."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_module():
    # The analysis scripts use sibling imports when run from the command line.
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(
            "target_comparison", SCRIPTS / "paired_target_comparison.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


module = load_module()


def test_targets_are_not_assumed_nested():
    result = module.target_statistics([1, 1, 0, 0], [1, 0, 1, 0])
    assert result["both_pass"] == result["neither_pass"] == 1
    assert result["initial_only_pass"] == result["whole_only_pass"] == 1
    assert result["difference_pp"] == 0
    assert result["p_exact"] == 1
    assert "true_only_pass" not in result


def test_aggregate_preserves_reused_families_and_contrast_direction():
    rows = []
    for replicate, (initial, whole) in enumerate([(1, 0), (1, 0), (1, 1), (0, 1)]):
        rows.append(
            dict(
                depth_index=0,
                half_index=0,
                replicate=replicate,
                mean_pw_distance=1.0,
                half_distance=1.0,
                initial_rate_true=initial,
                whole_curve_true=whole,
                initial_rate_sequence=whole,
                whole_curve_sequence=initial,
            )
        )
    data = pd.DataFrame(rows)
    cells, overall = module.compare_targets(data, repeats=300, seed=2)
    repeated = pd.concat([data.assign(half_index=i) for i in range(16)], ignore_index=True)
    _, expanded = module.compare_targets(repeated, repeats=300, seed=2)
    assert overall.difference_pp.tolist() == [25.0, -25.0]
    assert overall.n_independent_families.eq(4).all()
    np.testing.assert_allclose(
        overall[["ci_low_pp", "ci_high_pp"]], expanded[["ci_low_pp", "ci_high_pp"]]
    )
    assert (cells.p_holm >= cells.p_exact).all()
    with pytest.raises(AssertionError):
        module.compare_targets(pd.concat([data, data]), repeats=10)

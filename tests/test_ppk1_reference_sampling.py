"""Check support accounting and controls for the empirical sampling diagnostic."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    spec = importlib.util.spec_from_file_location(
        "ppk1_sampling", SCRIPTS / "ppk1_reference_sampling.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
finally:
    sys.path.pop(0)


def test_linear_relationship_is_preserved_with_uneven_sampling():
    x = np.array([0, 0.1, 0.2, 0.7, 0.8, 0.9, 1.0])
    grid = np.array([0.15, 0.75, 0.85])
    result = module.local_curve(x, 0.98 - 0.1 * x, grid, 0.4)
    np.testing.assert_allclose(result, 0.98 - 0.1 * grid, atol=1e-12)


def test_missing_coverage_is_not_extrapolated_or_counted_as_an_estimate():
    x = np.array([0, 0.1, 0.2, 0.8, 0.9, 1.0])
    result = module.local_curve(x, 1 - 0.1 * x, [-0.1, 0.15, 0.5, 0.85, 1.1], 0.25)
    assert np.isfinite(result).tolist() == [False, True, False, True, False]
    assert np.isnan(module.local_curve([0, 0], [1, 1], [0], 1)).all()


def test_full_sample_agrees_and_sparse_linear_samples_do_not_invent_curve_bias():
    x = np.linspace(0, 3, 40)
    frame = pd.DataFrame(
        dict(
            accession=[str(i) for i in range(40)],
            distance=x,
            sequence_identity=1 - 0.2 * x,
            structural_similarity=1 - 0.04 * x,
        )
    )
    config = dict(
        sample_sizes_excluding_fixed_reference=[40, 20, 8],
        distance_bins=6,
        grid_points=40,
        seed=9,
        repeats=5,
        bandwidth_fractions_of_full_distance_range=[0.15, 0.2],
        minimum_local_points=3,
    )
    result, _, _, _, _, membership = module.sampling(frame, config)
    full = result[result.n_targets == 40]
    assert full.supported_grid_fraction.eq(1).all()
    assert full.occupied_bin_fraction.eq(1).all()
    assert result.supported_curve_rmse.dropna().max() < 1e-10
    assert result.supported_curve_signed_error.dropna().abs().max() < 1e-10
    for _, draw in membership.groupby("draw"):
        assert len(draw) == draw.accession.nunique() == 40
        ranked = draw.sort_values("rank").accession
        assert set(ranked.head(8)) < set(ranked.head(20)) < set(ranked)

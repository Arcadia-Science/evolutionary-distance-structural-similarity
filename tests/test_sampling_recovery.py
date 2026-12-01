"""Scientific invariants for fits after sampling and grouping."""

import numpy as np
import pytest

from twilight_zone_explorer.inference import fit_ou_profile
from twilight_zone_explorer.sampling_recovery import fit_selected, nested_masks


def test_bridge_removal_separates_surviving_pairs_and_sizes_are_nested():
    # Target 1 bridges 0 and 2; the first subsample omits that bridge.
    edges = [(0, 1), (1, 2), (2, 3)]
    masks = list(nested_masks(edges, np.arange(4), [0, 2, 3, 1], sizes=[3, 4], n_vertices=4))
    _, sampled, retained = masks[0]
    pairs = list(zip(*np.triu_indices(4, 1), strict=True))
    assert sampled.sum() == 3 and retained.sum() == 1
    assert retained[pairs.index((2, 3))]
    assert not retained[pairs.index((0, 2))]
    assert masks[1][1].all() and masks[1][2].all()
    assert not np.any(retained & ~masks[1][2])


def test_background_can_preserve_a_path_without_adding_target_pairs():
    _, sampled, retained = next(
        nested_masks([(0, 3), (3, 1)], [0, 1, 2], [0, 1, 2], sizes=[2], n_vertices=4)
    )
    assert sampled.sum() == retained.sum() == 1


@pytest.mark.parametrize("n", [0, 1, 2])
def test_too_few_pairs_count_as_failures(n):
    fit = fit_selected(np.arange(5.0), np.zeros(5), np.arange(5) < n, 1.0)
    assert fit["status"] == "insufficient_pairs"
    assert not fit["initial_success"] and not fit["whole_success"]


def test_constant_and_zero_distances_are_not_called_identifiable():
    for x in [np.zeros(5), np.ones(5), np.array([0, 0, 0, 1, 1])]:
        fit = fit_selected(x, np.zeros(5), np.ones(5, bool), 1.0)
        assert fit["status"] == "insufficient_distance_variation"
        assert not fit["converged"]


def test_noiseless_fit_recovers_truth_and_matches_existing_fitter():
    x = np.geomspace(0.01, 100, 50)
    half = 2.0
    y = 0.6 * (-np.expm1(-np.log(2) / half * x))
    mask = np.arange(50) % 2 == 0
    fit = fit_selected(x, y, mask, half)
    reference, sse, ok = fit_ou_profile(x[mask], y[mask])
    assert ok and fit["initial_success"] and fit["whole_success"]
    assert fit["amplitude"] == reference["S_inf"]
    assert fit["rate"] == reference["k"]
    assert fit["sse"] == sse
    assert fit["amplitude"] == pytest.approx(0.6, rel=1e-6)
    assert fit["rate"] == pytest.approx(np.log(2) / half, rel=1e-6)


def test_excluded_observations_do_not_leak_into_fit():
    x = np.geomspace(0.01, 100, 20)
    y = 0.6 * (-np.expm1(-x))
    mask = np.arange(20) < 10
    first = fit_selected(x, y, mask, np.log(2))
    y[~mask] = 1000
    x[~mask] = 0
    assert first == fit_selected(x, y, mask, np.log(2))

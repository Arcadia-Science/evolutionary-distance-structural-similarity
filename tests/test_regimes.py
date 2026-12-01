"""Tests for the information-regime definitions (COMPUTATIONAL-PLAN §3, tests 8-10)."""

import numpy as np
import pytest

from twilight_zone_explorer import regimes as G
from twilight_zone_explorer import substitution as sub

from .conftest import MATRIX

GRID = np.concatenate([np.linspace(1e-3, 20.0, 800), np.linspace(20.05, 100.0, 400)])


def test_delta_rel_has_no_default():
    """The resolution scenario must be stated, never silently defaulted."""
    with pytest.raises(TypeError):
        G.ToleranceSpec()  # type: ignore[call-arg]
    assert G.ToleranceSpec(delta_rel=0.05).delta_abs == 0.1


def test_tolerance_spec_rejects_nonsense():
    with pytest.raises(ValueError, match="non-negative"):
        G.ToleranceSpec(delta_rel=-0.1)
    with pytest.raises(ValueError, match="never be met"):
        G.ToleranceSpec(delta_rel=0.0, delta_abs=0.0)
    with pytest.raises(ValueError, match="midnight_max_r"):
        G.ToleranceSpec(delta_rel=0.05, daylight_min_r=0.1, midnight_max_r=0.5)


def test_r_of_d_matches_direct_monte_carlo():
    """Test 8: r(d) is an exact probability, so simulating K must agree with it.

    This is the plan's §1 validation requirement -- the analytic form is only worth its
    speed if it gives the same answer as drawing match counts.
    """
    rng = np.random.default_rng(20260910)
    L, n_sim = 300, 40_000
    table = G.dhat_table(L, MATRIX)
    for d in (0.5, 2.0, 5.0, 20.0):
        exact = float(G.r_of_d(d, L, G.SCENARIO_FINE, MATRIX))
        q = float(sub.expected_identity(d, MATRIX, 1.0, 0.0))
        K = rng.binomial(L, q, n_sim)
        dh = table[K]
        tol = G.SCENARIO_FINE.tolerance_at(d)
        empirical = float(np.mean(np.isfinite(dh) & (np.abs(dh - d) <= tol)))
        se = np.sqrt(max(exact * (1 - exact), 1e-12) / n_sim)
        assert abs(exact - empirical) < 5 * se + 0.005, f"d={d}: {exact:.4f} vs {empirical:.4f}"


def test_unresolved_counts_as_failure_and_clamping_does_not_rescue_it():
    """Test 9. The floor is a hard failure; the fitting path clamps, this must not."""
    L = 300
    table = G.dhat_table(L, MATRIX)
    floor = sub.q_floor(MATRIX, 0.0)
    q_hat = np.arange(L + 1) / L
    assert np.all(np.isinf(table[q_hat <= floor])), "at or below the floor must be infinite"
    assert np.all(np.isfinite(table[q_hat > floor]))
    # a distance so large that almost all mass sits at or below the floor
    assert float(G.r_of_d(5_000.0, L, G.SCENARIO_FINE, MATRIX)) < 0.05


def test_r_of_d_is_one_at_zero_distance_and_falls():
    r0 = float(G.r_of_d(1e-9, 300, G.SCENARIO_FINE, MATRIX))
    assert r0 > 0.999
    assert float(G.r_of_d(30.0, 300, G.SCENARIO_FINE, MATRIX)) < r0


def test_monotonicity_is_not_enforced():
    """Test 10: the step structure from finite L is real and must not be smoothed away."""
    b = G.zone_boundaries(300, G.SCENARIO_FINE, GRID, MATRIX)
    assert not b["monotone"]
    assert b["n_upward_steps"] > 10, b["n_upward_steps"]


def test_boundaries_report_both_crossings_and_flag_disagreement():
    fine = G.zone_boundaries(300, G.SCENARIO_FINE, GRID, MATRIX)
    coarse = G.zone_boundaries(300, G.SCENARIO_COARSE, GRID, MATRIX)
    for b in (fine, coarse):
        assert b["daylight_last_above"] >= b["daylight_first_below"] - b["domain_step_max"]
        assert b["midnight_first_below"] > b["daylight_first_below"]
    # the coarse scenario's daylight crossings genuinely disagree across the step region
    assert coarse["daylight_crossings_disagree"]


def test_boundaries_reproduce_the_verified_crossings():
    """Against the independently computed values recorded in COMPUTATIONAL-PLAN §0.1."""
    coarse = G.zone_boundaries(300, G.SCENARIO_COARSE, GRID, MATRIX)
    assert abs(coarse["daylight_first_below"] - 6.73) < 0.1
    assert abs(coarse["midnight_first_below"] - 60.07) < 0.5
    fine = G.zone_boundaries(300, G.SCENARIO_FINE, GRID, MATRIX)
    assert abs(fine["daylight_first_below"] - 0.85) < 0.1
    assert abs(fine["midnight_first_below"] - 7.6) < 0.4


def test_boundaries_record_the_domain_so_absence_is_not_confused_with_out_of_range():
    short = np.linspace(1e-3, 5.0, 200)
    b = G.zone_boundaries(300, G.SCENARIO_COARSE, short, MATRIX)
    assert np.isnan(b["midnight_first_below"])
    assert b["midnight_above_at_domain_max"], "still above threshold at the domain edge"
    assert b["domain_max"] == 5.0


def test_grid_must_be_increasing():
    with pytest.raises(ValueError, match="strictly increasing"):
        G.zone_boundaries(300, G.SCENARIO_FINE, np.array([1.0, 0.5, 2.0]), MATRIX)


def test_zones_are_assigned_pointwise():
    d = np.array([0.1, 1.0, 8.0, 60.0])
    fine = list(G.assign_zones(d, 300, G.SCENARIO_FINE, MATRIX))
    coarse = list(G.assign_zones(d, 300, G.SCENARIO_COARSE, MATRIX))
    assert fine[0] == "daylight" and fine[-1] == "midnight"
    assert coarse[0] == "daylight"
    # the same distance falls in different zones under different declared resolutions
    assert fine != coarse


def test_error_summary_separates_unresolved_from_wrong():
    """§0.3: 'cannot estimate' and 'estimates confidently wrong' are different failures."""
    shallow = G.dhat_error_summary(1.0, 300, G.SCENARIO_FINE, MATRIX)
    deep = G.dhat_error_summary(40.0, 300, G.SCENARIO_FINE, MATRIX)

    for e in (shallow, deep):
        total = e["p_success"] + e["p_under_tol"] + e["p_over_tol"] + e["p_unresolved"]
        assert abs(total - 1.0) < 1e-9, f"probabilities must partition: {total}"

    assert shallow["p_unresolved"] < 1e-6 and deep["p_unresolved"] > 0.01
    assert abs(shallow["conditional_bias"]) < 0.1
    assert deep["conditional_bias"] > 10.0, "badly biased, not merely imprecise"
    assert deep["conditional_sd"] > 50.0
    assert deep["conditional_q10"] < deep["conditional_median"] <= deep["conditional_q90"]


def test_longer_sequences_raise_r_at_fixed_distance():
    """The measured basis for 'divergent is costly, not impossible'.

    At finite distance the identity curve still changes with distance, so more sites carry
    more information. This is why an 'improvable versus impossible' split is not asserted.
    """
    vals = [float(G.r_of_d(20.0, L, G.SCENARIO_COARSE, MATRIX)) for L in (100, 300, 1000, 3000)]
    assert vals == sorted(vals), vals
    assert vals[0] < 0.4 < vals[-1]


def test_table_is_cached_and_keyed_on_model_version():
    G.dhat_table.cache_clear()
    G.dhat_table(300, MATRIX)
    hits_before = G.dhat_table.cache_info().hits
    G.dhat_table(300, MATRIX)
    assert G.dhat_table.cache_info().hits == hits_before + 1
    G.dhat_table(300, MATRIX, model_version="something-else/v9")
    assert G.dhat_table.cache_info().currsize >= 2


def test_provenance_is_recorded():
    p = G.SCENARIO_FINE.provenance()
    assert p["band_spec_version"] == G.BAND_SPEC_VERSION
    assert p["inversion_policy"] == G.INVERSION_POLICY
    assert p["tolerance_label"] == "fine_5pct"
    assert p["delta_rel"] == "0.05"

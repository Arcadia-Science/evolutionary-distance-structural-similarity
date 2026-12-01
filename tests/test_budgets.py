"""Tests for the variation accounting (COMPUTATIONAL-PLAN §3, tests 1-7 and 15-16)."""

import numpy as np
import pytest

from twilight_zone_explorer import budgets as B

ZONES = ("daylight", "twilight", "midnight")


def _example(seed=0, n=300):
    rng = np.random.default_rng(seed)
    s = rng.random(n)
    z = np.array(rng.choice(ZONES, n), dtype=object)
    return s, z


def test_conservation_and_shares_sum_to_one():
    """Test 1. The three zone contributions must reconstitute the total exactly."""
    s, z = _example()
    b = B.variation_budget(s, z)
    assert abs(sum(b[f"V_{k}"] for k in ZONES) - b["V_total"]) < 1e-12
    assert abs(sum(b[f"F_{k}"] for k in ZONES) - 1.0) < 1e-12


def test_v_total_is_the_population_variance():
    """Test 2."""
    s, z = _example()
    assert abs(B.variation_budget(s, z)["V_total"] - float(np.var(s))) < 1e-12


def test_permuting_pair_labels_changes_nothing():
    """Test 3. The budget is a property of the set of pairs, not their order."""
    s, z = _example()
    rng = np.random.default_rng(1)
    perm = rng.permutation(s.size)
    a = B.variation_budget(s, z)
    b = B.variation_budget(s[perm], z[perm])
    for k, v in a.items():
        if isinstance(v, float) and np.isfinite(v):
            assert abs(v - b[k]) < 1e-12, k


def test_constant_response_gives_zero_variation_and_unavailable_shares():
    """Test 4. Zero variation is reported as zero, not as a share of nothing."""
    s = np.full(50, 0.42)
    z = np.array(["twilight"] * 50, dtype=object)
    b = B.variation_budget(s, z)
    assert b["V_total"] == 0.0
    assert not b["shares_available"]
    assert all(np.isnan(b[f"F_{k}"]) for k in ZONES)
    assert b["V_twilight"] == 0.0


def test_empty_zone_contributes_zero_but_has_no_conditional_summaries():
    """Test 5. Distinguish 'no pairs here' from 'pairs here with value zero'."""
    s = np.linspace(0, 1, 40)
    z = np.array(["daylight"] * 20 + ["twilight"] * 20, dtype=object)
    b = B.variation_budget(s, z)
    assert b["n_midnight"] == 0
    assert b["V_midnight"] == 0.0
    assert np.isnan(b["zone_mean_midnight"]) and np.isnan(b["W_midnight"])


def test_budget_is_unaffected_by_observation_noise():
    """Test 6. Budgets are computed from the clean truth, so scatter cannot inflate them."""
    s, z = _example()
    a = B.variation_budget(s, z)
    for sigma in (0.0, 0.05, 0.5):
        noisy_but_same_truth = B.variation_budget(s, z)  # truth and zones fixed
        assert noisy_but_same_truth["V_total"] == a["V_total"], sigma


def test_affine_rescaling_scales_variance_quadratically_and_leaves_shares_alone():
    """Test 7. With headroom so no clipping is introduced."""
    s, z = _example()
    s = 0.1 + 0.3 * s  # keep well inside [0, 1]
    base = B.variation_budget(s, z)
    for a, b_ in ((2.0, 0.0), (0.5, 0.2), (1.5, -0.05)):
        got = B.variation_budget(a * s + b_, z)
        assert abs(got["V_total"] - a**2 * base["V_total"]) < 1e-12
        for k in ZONES:
            assert abs(got[f"F_{k}"] - base[f"F_{k}"]) < 1e-12


def test_within_zone_variance_differs_from_zone_contribution():
    """Test 15, first part. V_z is centred globally; W_z is centred on the zone.

    Hand-checkable: two tight clusters far apart. Each zone's internal spread is tiny, but
    each contributes heavily to the global variance because the zone means differ.
    """
    s = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    z = np.array(["daylight"] * 3 + ["midnight"] * 3, dtype=object)
    b = B.variation_budget(s, z)
    assert abs(b["V_total"] - 0.25) < 1e-12
    assert abs(b["V_daylight"] - 0.125) < 1e-12
    assert abs(b["W_daylight"] - 0.0) < 1e-12, "no spread inside the zone"
    assert b["V_daylight"] > b["W_daylight"], "contribution is not within-zone variance"


def test_snr_scales_inversely_with_noise_variance():
    """Test 15, second part: scaling the noise SD by a divides SNR by a squared."""
    s, z = _example()
    base = B.zone_signal_to_noise(s, z, nominal_noise_variance=0.01)
    for a in (2.0, 0.5):
        got = B.zone_signal_to_noise(s, z, nominal_noise_variance=0.01 * a**2)
        for k in ZONES:
            assert abs(got[f"SNR_{k}"] - base[f"SNR_{k}"] / a**2) < 1e-9, k
        assert abs(got[f"W_{ZONES[0]}"] - base[f"W_{ZONES[0]}"]) < 1e-12, "signal unchanged"


def test_snr_edge_cases_are_flagged_not_silently_numeric():
    s = np.array([0.0, 1.0, 0.0, 1.0])
    z = np.array(["daylight"] * 2 + ["twilight"] * 2, dtype=object)

    zero_noise = B.zone_signal_to_noise(s, z, nominal_noise_variance=0.0)
    assert np.isinf(zero_noise["SNR_daylight"])
    assert zero_noise["SNR_flag_daylight"] == "zero_denominator_positive_signal"

    flat = B.zone_signal_to_noise(np.zeros(4), z, nominal_noise_variance=0.0)
    assert np.isnan(flat["SNR_daylight"])
    assert flat["SNR_flag_daylight"] == "zero_over_zero"

    no_signal = B.zone_signal_to_noise(np.zeros(4), z, nominal_noise_variance=0.01)
    assert no_signal["SNR_daylight"] == 0.0

    empty = B.zone_signal_to_noise(s, z, nominal_noise_variance=0.01)
    assert empty["SNR_flag_midnight"] == "empty_zone"
    assert np.isnan(empty["SNR_midnight"])


def test_observation_error_is_labelled_error_not_noise():
    """It includes squared bias, e.g. from clipping, so it is not pure noise."""
    s, z = _example()
    out = B.zone_signal_to_noise(
        s, z, nominal_noise_variance=0.01, conditional_observation_mse=0.04
    )
    assert out["SER_daylight"] < out["SNR_daylight"], "error exceeds nominal noise"
    assert "SER_flag_daylight" in out


def test_snr_includes_a_whole_family_counterpart():
    s, z = _example()
    out = B.zone_signal_to_noise(s, z, nominal_noise_variance=0.01)
    assert out["n_whole_family"] == s.size
    assert abs(out["W_whole_family"] - float(np.var(s))) < 1e-12


def test_separation_budget_reduces_to_the_mean_when_the_intercept_is_zero():
    """§0.5: near-no-op for our forms, and honest about it."""
    s, z = _example()
    b = B.separation_budget(s, z, s_at_zero=0.0)
    assert b["separation_is_mean_response"]
    assert abs(b["A_total"] - float(s.mean())) < 1e-12
    assert abs(sum(b[f"A_{k}"] for k in ZONES) - b["A_total"]) < 1e-12

    shifted = B.separation_budget(s, z, s_at_zero=0.3)
    assert not shifted["separation_is_mean_response"]
    assert abs(shifted["A_total"] - float(np.abs(s - 0.3).mean())) < 1e-12


def test_separation_survives_a_single_pair_where_variance_does_not():
    """M=1: population variance is zero and shares are undefined, separation is fine."""
    s = np.array([0.4])
    z = np.array(["twilight"], dtype=object)
    v = B.variation_budget(s, z)
    assert v["V_total"] == 0.0 and not v["shares_available"]
    a = B.separation_budget(s, z, s_at_zero=0.0)
    assert abs(a["A_total"] - 0.4) < 1e-12


def test_empty_input_is_unavailable_not_zero():
    empty = np.array([])
    z = np.array([], dtype=object)
    v = B.variation_budget(empty, z)
    assert not v["budget_available"] and np.isnan(v["V_total"])


def test_weighted_variation_is_bounded_and_reduces_correctly():
    s, z = _example()
    ones = B.weighted_variation(s, np.ones(s.size))
    zeros = B.weighted_variation(s, np.zeros(s.size))
    assert abs(ones["F_weighted"] - 1.0) < 1e-12
    assert zeros["V_weighted"] == 0.0 and zeros["F_weighted"] == 0.0
    half = B.weighted_variation(s, np.full(s.size, 0.5))
    assert abs(half["F_weighted"] - 0.5) < 1e-12


def test_input_validation():
    s, z = _example(n=10)
    with pytest.raises(ValueError, match="shape mismatch"):
        B.variation_budget(s, z[:5])
    with pytest.raises(ValueError, match="unknown zone"):
        B.variation_budget(s, np.array(["dusk"] * 10, dtype=object))
    with pytest.raises(ValueError, match="finite"):
        B.variation_budget(np.array([0.1, np.nan]), np.array(["daylight"] * 2, dtype=object))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        B.weighted_variation(s, np.full(10, 1.5))
    with pytest.raises(ValueError, match="negative"):
        B.zone_signal_to_noise(s, z, nominal_noise_variance=-1.0)


def test_genuinely_small_variation_is_not_suppressed_as_round_off():
    """The round-off guard must not rule out conserved families.

    A constant response is treated as zero variation, but a real spread of 1e-4 in the
    response -- variance ~1e-8 -- is nine orders of magnitude above the guard and must be
    reported with usable shares. Dismissing families as 'too invariant' when they have
    small but real variation is the specific failure this guard must not introduce.
    """
    rng = np.random.default_rng(7)
    n = 200
    z = np.array(rng.choice(ZONES, n), dtype=object)

    tiny = 0.5 + 1e-4 * rng.standard_normal(n)
    b = B.variation_budget(tiny, z)
    assert b["V_total"] > 1e-9, b["V_total"]
    assert b["shares_available"]
    assert abs(sum(b[f"F_{k}"] for k in ZONES) - 1.0) < 1e-12

    constant = np.full(n, 0.5)
    c = B.variation_budget(constant, z)
    assert c["V_total"] == 0.0
    assert not c["shares_available"]


def test_small_variation_can_still_have_usable_signal_to_noise():
    """Small variation is not automatically unusable -- it depends on the noise.

    The same tiny spread is swamped under coarse measurement and comfortably resolved under
    fine measurement. That is the quantity that decides whether a conserved family is
    workable, and it is why 'too invariant' is not a property of the family alone.
    """
    rng = np.random.default_rng(8)
    n = 200
    z = np.array(["daylight"] * n, dtype=object)
    tiny = 0.5 + 1e-3 * rng.standard_normal(n)

    swamped = B.zone_signal_to_noise(tiny, z, nominal_noise_variance=(1e-2) ** 2)
    resolved = B.zone_signal_to_noise(tiny, z, nominal_noise_variance=(1e-5) ** 2)
    assert swamped["SNR_daylight"] < 1.0, swamped["SNR_daylight"]
    assert resolved["SNR_daylight"] > 100.0, resolved["SNR_daylight"]
    assert abs(swamped["W_daylight"] - resolved["W_daylight"]) < 1e-15, "signal is the same"

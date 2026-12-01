import numpy as np
from scipy.stats import binom

from twilight_zone_explorer import regimes, substitution
from twilight_zone_explorer.regime_metrics import summarize_regimes


def test_pair_mixture_matches_enumerated_joint_outcomes():
    d = np.array([0.2, 3.0, 40.0, 140.0])
    table = regimes.dhat_table(300)
    finite = np.isfinite(table)
    weights = np.array(
        [binom.pmf(np.arange(301), 300, substitution.expected_identity(x)) for x in d]
    )
    joint = weights[:, finite] / len(d)
    mass = joint.sum()
    error = table[finite][None, :] - d[:, None]
    bias = (joint * error).sum() / mass
    actual = regimes.pair_distance_error_moments(d, 300)
    np.testing.assert_allclose(
        actual["p_unresolved"], weights[:, ~finite].sum() / len(d), atol=1e-14
    )
    np.testing.assert_allclose(actual["conditional_bias"], bias)
    np.testing.assert_allclose(
        actual["conditional_error_sd"], np.sqrt((joint * (error - bias) ** 2).sum() / mass)
    )
    # Estimate spread includes real differences between pairs; it is not error spread.
    assert actual["conditional_estimate_sd"] != actual["conditional_error_sd"]


def test_equal_pair_distances_reduce_to_scalar_summary():
    for d in (0.0, 0.3, 40.0):
        scalar = regimes.dhat_error_summary(d, 300, regimes.SCENARIO_FINE)
        mixed = regimes.pair_distance_error_moments([d] * 5, 300)
        for a, b in [
            ("conditional_bias", "conditional_bias"),
            ("conditional_error_sd", "conditional_sd"),
            ("p_unresolved", "p_unresolved"),
        ]:
            np.testing.assert_allclose(mixed[a], scalar[b], atol=1e-12)


def test_shared_zone_rule_and_pipeline_family_success():
    d = np.array([0.1, 1.0, 10.0, 100.0])
    scenario = regimes.SCENARIO_FINE
    r = regimes.r_of_d(d, 300, scenario)
    np.testing.assert_array_equal(
        regimes.assign_zones(d, 300, scenario), regimes.zones_from_recovery(r, scenario)
    )
    result = summarize_regimes(
        d, 0.6 * -np.expm1(-d), 0.0004, seq_length=300, scenarios=[scenario], s_at_zero=0.0
    )
    prefix = "regime__fine_5pct__"
    assert result[prefix + "p_success_pair_averaged"] == result[prefix + "mean_r"]
    assert not any("at_mean_d" in key for key in result)
    np.testing.assert_allclose(
        sum(
            result[prefix + k + "_pair_averaged"]
            for k in ("p_success", "p_unresolved", "p_under_tol", "p_over_tol")
        ),
        1.0,
    )
    for key in ("p_under_tol", "p_over_tol"):
        expected = np.mean([regimes.dhat_error_summary(x, 300, scenario)[key] for x in d])
        np.testing.assert_allclose(result[prefix + key + "_pair_averaged"], expected, atol=1e-13)

"""Scientific counterexamples identified in the September 15 review."""

from pathlib import Path

import numpy as np
import pytest

from twilight_zone_explorer.config import SweepConfig, load_config
from twilight_zone_explorer.inference import (
    _fit_one,
    fit_all_forms,
    fit_ou_profile,
    h_space_predictors,
)
from twilight_zone_explorer.pipeline import run_replicate
from twilight_zone_explorer.relationships import phi_recoverable
from twilight_zone_explorer.scoring import classify_boundary, score_replicate
from twilight_zone_explorer.structure import assign_structure
from twilight_zone_explorer.surfaces import build_surfaces, iso_power_horizons
from twilight_zone_explorer.sweep import enumerate_cells


def test_saved_low_amplitude_fit_reaches_better_rate_boundary():
    # Actual saved observations: beta=-1.9, cell=93, replicate=0, inferred predictor.
    data = np.load(Path(__file__).parent / "data/ou_profile_counterexample.npz")
    theta, loss, ok = _fit_one("ou_saturating", data["x"], data["y"])
    assert ok and theta["k"] > 49.999
    assert loss <= 0.08862205257
    # An unfavorable warm start must not restore the old local solution.
    assert _fit_one("ou_saturating", data["x"], data["y"], p0_override=(0.6, 1))[1] == loss


def test_profile_fit_respects_weights_and_small_amplitudes():
    x = np.geomspace(0.0001, 5, 200)
    y = 0.01 * -np.expm1(-40 * x)
    weights = np.ones(200)
    weights[:30] = 0
    y[:30] = 100  # Excluded observations must not influence either parameter.
    theta, loss, ok = fit_ou_profile(x, y, weights)
    assert ok and loss < 1e-15
    np.testing.assert_allclose([theta["S_inf"], theta["k"]], [0.01, 40], rtol=1e-6)


def test_estimator_changes_the_fit_without_changing_simulation():
    cfg = load_config("config/mvp_fast.yaml")
    cfg.runtime.seed_policy = "scientific_v1"
    cfg.inference.bootstrap = 0
    cell = enumerate_cells(cfg)[0]
    rows = []
    for estimator in ["identity_inverse", "kimura", "identity_raw"]:
        cfg.inference.distance_estimator = estimator
        rows.append(run_replicate(cell, 0, cfg)[0])
    assert len({row["fitted_params"] for row in rows}) == 3
    assert len({row["dist_cv"] for row in rows}) == 1
    assert len({row["d_hat_ceiling"] for row in rows}) == 3


def test_kimura_ceiling_and_drop_mask_use_kimura_floor():
    _, distance, clipped, ceiling = h_space_predictors(
        np.array([0.1, 0.5]),
        matrix="WAG",
        alpha=1,
        p_inv=0,
        h_max_epsilon=0.001,
        distance_estimator="kimura",
    )
    assert clipped.tolist() == [True, False]
    assert distance[0] == ceiling and ceiling < 10


def test_recovery_and_missing_coverage_do_not_depend_on_finite_aic():
    cfg = load_config("config/mvp_fast.yaml")
    fit = dict(fitted_form="linear", params={"s": 0.1}, aic=-np.inf, converged=True)
    scored = score_replicate([fit], "linear", {"s": 0.1}, cfg)
    assert scored["param_recovered"] and scored["selected_form"] == "linear"
    assert np.isnan(scored["ci_covers"])
    fit.update(aic=0, converged=False)
    scored = score_replicate([fit], "linear", {"s": 0.1}, cfg)
    assert not scored["param_recovered"] and scored["selected_form"] == ""


@pytest.mark.parametrize("change", ["aliSim", "two_compartment"])
def test_unsupported_execution_is_rejected(change):
    payload = load_config("config/mvp_fast.yaml").model_dump()
    if change == "aliSim":
        payload["runtime"]["simulator"] = change
    else:
        payload["inference"]["candidate_forms"].append(change)
    with pytest.raises(ValueError, match="not available|unidentifiable"):
        SweepConfig.model_validate(payload)
    if change == "two_compartment":
        with pytest.raises(ValueError, match="unidentifiable"):
            fit_all_forms(np.ones(5), np.ones(5), np.ones(5), [change])


def test_disconnected_success_and_missing_cells_have_no_single_horizon():
    depths = np.array([1.0, 2.0, 3.0])
    power = np.array([0.9, 0.1, 0.9])
    assert classify_boundary(depths, power) == ["habitable", "below_threshold", "habitable"]
    for middle, flag in [(0.1, "disconnected"), (np.nan, "incomplete")]:
        power[1] = middle
        result = iso_power_horizons(
            dict(depths=depths, betas=np.array([0.0]), power=power[:, None])
        )
        assert result[flag][0]
        assert np.isnan(result["inner"][0]) and np.isnan(result["outer"][0])


def test_symmetric_structure_preserves_archived_upper_triangle():
    distance = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    clean = 0.6 * (1 - np.exp(-distance))
    expected = np.clip(clean + np.random.default_rng(123).normal(size=(3, 3)) * 0.02, 0, 1)
    out = assign_structure(
        distance,
        "ou_saturating",
        dict(S_inf=0.6, k=1),
        sigma0=0.02,
        sigma1=0,
        sigma_max=0.25,
        rng=np.random.default_rng(123),
    )
    np.testing.assert_array_equal(out.S_obs, out.S_obs.T)
    np.testing.assert_array_equal(out.S_obs.diagonal(), np.zeros(3))
    upper = np.triu_indices(3, 1)
    np.testing.assert_array_equal(out.S_obs[upper], expected[upper])


def test_integration_extends_past_a_delayed_transition():
    parameters = dict(S_inf=0.6, r=1.0, d0=60.0)
    automatic = phi_recoverable("sigmoid", parameters)
    reference = phi_recoverable("sigmoid", parameters, d_grid_max=120)
    assert automatic.converged and reference.converged
    assert automatic.value == pytest.approx(reference.value, rel=1e-7)


@pytest.mark.parametrize("rate", [1.005e-4, 49.9])
def test_profile_refines_minima_next_to_rate_bounds(rate):
    x = np.geomspace(0.0001, 10000, 200)
    y = 0.2 * -np.expm1(-rate * x)
    theta, loss, ok = fit_ou_profile(x, y)
    assert ok and loss < 1e-14
    assert theta["k"] == pytest.approx(rate, rel=1e-6)


def test_surface_preserves_entirely_missing_depth():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "true_form": ["ou_saturating"] * 3,
            "mean_pw_distance": [1, 2, 3],
            "beta": [0, 0, 0],
            "power_param_recovery": [0.9, np.nan, 0.9],
        }
    )
    surface = next(iter(build_surfaces(frame).values()))
    assert surface["depths"].tolist() == [1, 2, 3]
    assert iso_power_horizons(surface)["incomplete"].all()

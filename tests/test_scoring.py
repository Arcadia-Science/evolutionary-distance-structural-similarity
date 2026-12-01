import numpy as np
import pandas as pd

from twilight_zone_explorer.scoring import aggregate_cell, classify_boundary, score_replicate

from .conftest import make_cfg


def _fit(form, aic, params, ci=None):
    return {"fitted_form": form, "aic": aic, "params": params, "ci": ci, "converged": True}


def test_score_replicate_needs_the_whole_candidate_set():
    """Hence the signature takes a list: argmin AIC is not derivable from one fit."""
    cfg = make_cfg(scoring={})
    fits = [
        _fit("ou_saturating", -100.0, {"S_inf": 0.6, "k": 1.0}),
        _fit("chothia_lesk", -50.0, {"a": 0.4, "b": 1.87}),
    ]
    out = score_replicate(fits, "ou_saturating", {"S_inf": 0.6, "k": 1.0}, cfg)
    assert out["selected_form"] == "ou_saturating"
    assert out["param_recovered"]


def test_param_recovery_respects_the_tolerance():
    cfg = make_cfg(scoring={"param_rel_tol": 0.25})
    inside = [_fit("linear", -1.0, {"s": 0.12})]
    outside = [_fit("linear", -1.0, {"s": 0.20})]
    assert score_replicate(inside, "linear", {"s": 0.1}, cfg)["param_recovered"]
    assert not score_replicate(outside, "linear", {"s": 0.1}, cfg)["param_recovered"]


def test_ci_coverage_uses_the_bootstrap_interval():
    cfg = make_cfg(scoring={})
    covers = [_fit("linear", -1.0, {"s": 0.11}, ci={"s": [0.09, 0.13]})]
    misses = [_fit("linear", -1.0, {"s": 0.11}, ci={"s": [0.115, 0.13]})]
    assert score_replicate(covers, "linear", {"s": 0.1}, cfg)["ci_covers"]
    assert not score_replicate(misses, "linear", {"s": 0.1}, cfg)["ci_covers"]


def test_non_convergence_is_not_selected():
    cfg = make_cfg(scoring={})
    fits = [
        _fit("ou_saturating", np.inf, {"S_inf": np.nan, "k": np.nan}),
        _fit("chothia_lesk", -10.0, {"a": 0.4, "b": 1.87}),
    ]
    assert (
        score_replicate(fits, "ou_saturating", {"S_inf": 0.6, "k": 1.0}, cfg)["selected_form"]
        == "chothia_lesk"
    )


def test_boundary_tags():
    d = np.array([0.1, 0.3, 1.0, 2.5, 5.0, 10.0, 20.0])
    unimodal = np.array([0.2, 0.5, 0.9, 0.95, 0.85, 0.4, 0.1])
    assert classify_boundary(d, unimodal, 0.8) == [
        "inner",
        "inner",
        "habitable",
        "habitable",
        "habitable",
        "outer",
        "outer",
    ]

    never = np.array([0.2, 0.3, 0.4, 0.5, 0.4, 0.2, 0.1])
    assert set(classify_boundary(d, never, 0.8)) == {"never_habitable"}

    rising = np.array([0.1, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95])
    assert classify_boundary(d, rising, 0.8)[-1] == "habitable"
    assert classify_boundary(d, rising, 0.8)[0] == "inner"


def test_boundary_is_order_independent():
    d = np.array([20.0, 0.1, 1.0, 5.0])
    p = np.array([0.1, 0.2, 0.9, 0.85])
    tags = classify_boundary(d, p, 0.8)
    assert tags == ["outer", "inner", "habitable", "habitable"]


def test_aggregate_reports_recovery_and_coverage_separately():
    """Multiplying them caps achievable power at ~0.95 * P(within tol) and compresses the
    scale the iso-power contour is drawn on."""
    cfg = make_cfg()
    rows = []
    for rep in range(10):
        rows.append(
            {
                "cell_id": 0,
                "replicate": rep,
                "n_taxa": 32,
                "mean_pw_distance": 2.5,
                "beta": 0.0,
                "clock_cv": 0.3,
                "gamma_alpha": 1.0,
                "p_inv": 0.0,
                "seq_length": 200,
                "sigma0": 0.02,
                "sigma1": 0.0,
                "true_form": "ou_saturating",
                "true_params": '{"S_inf": 0.6, "k": 1.0}',
                "coupling_true": 0.6,
                "phi_recoverable": 0.964,
                "fitted_form": "ou_saturating",
                "param_recovered": rep < 8,
                "ci_covers": rep < 5,
                "ci_covers_marginal": 1.0 if rep < 5 else 0.5,
                "selected_form": "ou_saturating" if rep < 9 else "linear",
                "dist_mean": 2.5,
                "ess_pairs": 40.0,
            }
        )
    out = aggregate_cell(pd.DataFrame(rows), cfg)
    assert np.isclose(out["power_param_recovery"], 0.8)
    assert np.isclose(out["ci_coverage_rate_simultaneous"], 0.5)
    assert np.isclose(out["power_param_recovery_and_coverage"], 0.5)
    assert np.isclose(out["power_shape_discrim"], 0.9)
    assert np.isclose(out["mc_stderr_recovery"], np.sqrt(0.8 * 0.2 / 10))
    # marginal coverage exceeds simultaneous coverage, which is the point of reporting both
    assert out["ci_coverage_rate"] > out["ci_coverage_rate_simultaneous"]


def test_simultaneous_coverage_is_not_marginal_coverage():
    """Two independent 95% intervals cover jointly only 90.25% of the time, so comparing
    the all-parameters flag against ci_level overstates any deficiency."""
    cfg = make_cfg(scoring={})
    fits = [
        _fit(
            "ou_saturating",
            -1.0,
            {"S_inf": 0.6, "k": 1.0},
            ci={"S_inf": [0.5, 0.7], "k": [1.2, 1.4]},
        )
    ]
    out = score_replicate(fits, "ou_saturating", {"S_inf": 0.6, "k": 1.0}, cfg)
    assert not out["ci_covers"], "k is outside its interval, so simultaneous coverage fails"
    assert np.isclose(out["ci_covers_marginal"], 0.5), "but one of two marginals does cover"


def test_boundary_flags_are_grouped_by_the_generating_parameters():
    """Regression test for the 53/252 mislabelling (COMPUTATIONAL-PLAN §0.7, test 12).

    ``classify_boundary`` reads a power-versus-depth series, so every non-depth coordinate
    must be held fixed within a group -- including the generating relationship's parameters.
    Pooling two values of k puts two different curves in one series and mislabels both.

    Constructed so the two speeds have opposite shapes: the fast one is unimodal (an outer
    boundary exists), the slow one rises monotonically (it does not). Pooling them destroys
    both answers.
    """
    import numpy as np

    depths = np.array([0.3, 1.0, 5.0, 20.0, 40.0])
    fast = np.array([0.2, 0.9, 0.95, 0.5, 0.2])  # unimodal: inner and outer boundaries
    slow = np.array([0.0, 0.1, 0.4, 0.85, 0.95])  # monotone rise: inner boundary only

    tags_fast = classify_boundary(depths, fast, 0.8)
    tags_slow = classify_boundary(depths, slow, 0.8)
    assert tags_fast == ["inner", "habitable", "habitable", "outer", "outer"]
    assert tags_slow == ["inner", "inner", "inner", "habitable", "habitable"]

    # Pooling the two series (averaging, as an unstratified groupby would) gives a third,
    # wrong answer for both -- which is the failure mode being guarded against.
    pooled = classify_boundary(depths, (fast + slow) / 2, 0.8)
    assert pooled != tags_fast and pooled != tags_slow


def test_aggregate_groups_on_true_params():
    """The grouping list used by sweep.aggregate must contain true_params."""
    import inspect

    from twilight_zone_explorer import sweep

    src = inspect.getsource(sweep.aggregate)
    body = src[src.index("strata = [") : src.index("if c in power.columns")]
    for coord in ("n_taxa", "beta", "true_form", "true_params"):
        assert f'"{coord}"' in body, f"{coord} missing from the boundary grouping strata"

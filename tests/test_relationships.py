import numpy as np
import pytest
from scipy.optimize import approx_fprime

from twilight_zone_explorer import relationships as R

from .conftest import MATRIX

CASES = [
    ("linear", {"s": 0.1}, "d"),
    ("ou_saturating", {"S_inf": 0.6, "k": 1.0}, "d"),
    ("chothia_lesk", {"a": 0.40, "b": 1.87}, "H"),
    ("sigmoid", {"S_inf": 0.6, "r": 3.0, "d0": 3.0}, "d"),
    ("two_compartment", {"w": 0.5, "k_core": 1.0, "s_periph": 0.05, "S_core_inf": 0.6}, "d"),
]


def _x(xvar):
    return np.linspace(0.0, 1.0 if xvar == "H" else 20.0, 400)


@pytest.mark.parametrize("form,theta,xvar", CASES)
def test_forms_are_monotone_bounded_and_zero_at_origin(form, theta, xvar):
    y = R.FORMS[form](_x(xvar), **theta)
    assert y[0] < 1e-3
    assert np.all(np.diff(y) >= -1e-12)
    assert y.min() >= 0.0 and y.max() <= 1.0


@pytest.mark.parametrize("form,theta,xvar", CASES)
def test_analytic_jacobians_match_finite_differences(form, theta, xvar):
    names = R.PARAM_NAMES[form]
    p = np.array([theta[k] for k in names])
    x = _x(xvar)[1:60]
    analytic = R.FORM_JAC[form](x, **theta)
    numeric = np.stack(
        [
            approx_fprime(
                p, lambda q, i=i: R.FORMS[form](x, **dict(zip(names, q, strict=True)))[i], 1e-7
            )
            for i in range(x.size)
        ]
    )
    assert np.abs(analytic - numeric).max() < 1e-5


def test_chothia_rejects_a_distance():
    """Feeding it d-hat both breaks the common-n AIC rule and overflows exp(b*d)."""
    with pytest.raises(ValueError, match="consumes H"):
        R.chothia_lesk(np.array([0.5, 12.0]), 0.4, 1.87)


def test_reliability_is_monotone_and_starts_at_one():
    d = np.linspace(1e-6, 40.0, 5000)
    rel = R.distance_reliability(d, MATRIX)
    assert np.all(np.diff(rel) <= 1e-12)
    assert np.isclose(float(R.distance_reliability(0.0, MATRIX)), 1.0)
    assert rel[-1] < 0.05


def test_reliability_accepts_a_scalar():
    """The spec's np.gradient sketch would raise here; the analytic derivative does not."""
    v = R.distance_reliability(5.0, MATRIX)
    assert np.shape(v) == () and 0.0 < float(v) < 1.0


def test_reliability_crossings():
    d = np.linspace(1e-6, 40.0, 40000)
    rel = R.distance_reliability(d, MATRIX)
    half = d[np.flatnonzero(rel < 0.5)[0]]
    tenth = d[np.flatnonzero(rel < 0.1)[0]]
    assert 4.5 < half < 6.5, half
    assert 9.0 < tenth < 14.0, tenth


def test_reliability_depends_on_alpha_with_a_crossover():
    """alpha flows through the exact curve, but NOT in the direction intuition suggests.

    Approach doc §5E reasons from the identity *level*: more rate heterogeneity (small
    alpha) keeps identity high, so the ruler "stays informative longer". But reliability
    is driven by the *slope* ``q'(d)`` -- the level of q carries no information about d,
    only its rate of change does -- and small alpha flattens the curve. So heterogeneity
    trades shallow information for deep information, producing a crossover rather than a
    shift, and reliability is non-monotone in alpha at fixed d.
    """
    alphas = [0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0]
    best = []
    for d in (1.0, 5.0, 15.0, 30.0):
        rel = [float(R.distance_reliability(d, MATRIX, alpha=a)) for a in alphas]
        best.append(alphas[int(np.argmax(rel))])

    # The reliability-maximising alpha falls with depth: 10 at d=1, 2 at d=5, 0.5 deeper.
    # Homogeneous rates are best when shallow; heterogeneity is best when deep, because
    # the near-frozen sites are the only ones still carrying signal there. So axis E is a
    # crossover, not a shift -- and reliability is non-monotone in alpha at fixed depth.
    assert all(
        a >= b for a, b in zip(best, best[1:], strict=False)
    ), f"optimal alpha must fall: {best}"
    assert best[0] > best[-1], f"expected a crossover across depth, got {best}"

    mid = [float(R.distance_reliability(5.0, MATRIX, alpha=a)) for a in alphas]
    assert mid.index(max(mid)) not in (0, len(mid) - 1), f"expected an interior peak: {mid}"


def test_phi_recoverable_matches_the_documented_table():
    expected = {
        ("ou_saturating", 2.0): 0.99,
        ("ou_saturating", 1.0): 0.96,
        ("ou_saturating", 0.4): 0.83,
    }
    for (form, k), want in expected.items():
        got = R.phi_recoverable(form, {"S_inf": 0.6, "k": k}, matrix=MATRIX)
        assert got.converged
        assert abs(got.value - want) < 0.03, f"{form} k={k}: {got.value:.3f} vs {want}"


def test_phi_falls_as_ou_coupling_slows():
    """Mechanistic guard: a slower OU pushes its signal deeper, where it is unrecoverable."""
    vals = [
        R.phi_recoverable("ou_saturating", {"S_inf": 0.6, "k": k}, matrix=MATRIX).value
        for k in (3.0, 2.0, 1.0, 0.4, 0.2)
    ]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False)), vals


def test_phi_falls_as_the_sigmoid_threshold_moves_into_the_dark():
    vals = [
        R.phi_recoverable("sigmoid", {"S_inf": 0.6, "r": 3.0, "d0": d0}, matrix=MATRIX).value
        for d0 in (1.0, 1.5, 3.0, 6.0, 10.0)
    ]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False)), vals


def test_phi_ordering_over_bounded_forms():
    """Asserted over (form, theta) pairs, never over form names.

    Chothia-Lesk is moderate-to-high, NOT the hard case: its acceleration is in H, and H
    itself saturates in lockstep with the ruler, so most of its structural change lands
    early. The genuinely hard case is a threshold sitting out in the dark.
    """
    fast_ou = R.phi_recoverable("ou_saturating", {"S_inf": 0.6, "k": 2.0}, matrix=MATRIX).value
    slow_ou = R.phi_recoverable("ou_saturating", {"S_inf": 0.6, "k": 0.4}, matrix=MATRIX).value
    chothia = R.phi_recoverable("chothia_lesk", {"a": 0.40, "b": 1.87}, matrix=MATRIX).value
    late_sig = R.phi_recoverable(
        "sigmoid", {"S_inf": 0.6, "r": 3.0, "d0": 6.0}, matrix=MATRIX
    ).value
    assert fast_ou > slow_ou > late_sig
    assert fast_ou > chothia > late_sig
    assert abs(slow_ou - chothia) < 0.10


def test_phi_linear_is_the_mean_reliability_up_to_its_clip_point():
    """The correction to spec §6.4.

    ``linear`` is clipped, hence bounded, hence its integral converges -- it does NOT have
    a divergent denominator and does NOT tend to zero as the grid extends. Its phi is
    exactly the mean reliability over ``[0, 1/s]``, so the hopeless limit is ``s -> 0``.
    """
    for s in (0.5, 0.2, 0.1, 0.05):
        got = R.phi_recoverable("linear", {"s": s}, matrix=MATRIX)
        grid = np.linspace(1e-6, 1.0 / s, 20000)
        want = float(R.distance_reliability(grid, MATRIX).mean())
        assert got.converged
        assert abs(got.value - want) < 2e-3, f"s={s}: {got.value:.4f} vs {want:.4f}"


def test_phi_linear_is_stable_in_the_grid():
    vals = [
        R.phi_recoverable("linear", {"s": 0.1}, matrix=MATRIX, d_grid_max=m).value
        for m in (30.0, 60.0, 120.0)
    ]
    assert max(vals) - min(vals) < 1e-3, vals


def test_phi_falls_as_the_linear_slope_flattens():
    vals = [
        R.phi_recoverable("linear", {"s": s}, matrix=MATRIX).value
        for s in (0.5, 0.2, 0.1, 0.05, 0.02)
    ]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False)), vals


def test_phi_flags_a_truncated_integral():
    """A truncated integral yields a plausible number, so non-convergence must be visible."""
    got = R.phi_recoverable(
        "sigmoid", {"S_inf": 0.6, "r": 3.0, "d0": 1e4}, matrix=MATRIX, d_grid_max=30.0
    )
    assert not got.converged


def test_phi_extends_its_own_grid():
    got = R.phi_recoverable(
        "ou_saturating", {"S_inf": 0.6, "k": 0.1}, matrix=MATRIX, d_grid_max=30.0
    )
    assert got.converged and got.d_grid_max > 30.0


def test_coupling_is_the_slope_at_the_origin():
    h = 1e-7
    for form, theta, _xvar in CASES:
        x = np.array([h, 2 * h])
        num = (R.FORMS[form](x, **theta)[1] - R.FORMS[form](x, **theta)[0]) / h
        assert np.isclose(R.coupling(form, theta), num, rtol=1e-3, atol=1e-6), form


def test_series_colours_never_cycle():
    from twilight_zone_explorer.viz.style import CATEGORICAL, series_color

    assert series_color(0) == CATEGORICAL[0]
    with pytest.raises(IndexError, match="small multiples"):
        series_color(len(CATEGORICAL))

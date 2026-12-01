import numpy as np
import pytest

from twilight_zone_explorer import substitution as sub

from .conftest import MATRIX


def test_generator_properties():
    Q, pi = sub.build_Q(MATRIX)
    assert np.allclose(Q.sum(axis=1), 0.0, atol=1e-12), "rows of Q must sum to zero"
    assert np.allclose(pi @ Q, 0.0, atol=1e-12), "pi must be stationary"
    assert np.isclose(-(pi * np.diag(Q)).sum(), 1.0), "one expected substitution per unit distance"
    assert np.isclose(pi.sum(), 1.0)


def test_eigendecomposition_anchors():
    lam, V, pi, c = sub._eig(MATRIX)
    assert abs(lam[0]) < 1e-10, "the leading eigenvalue must be zero"
    assert np.all(lam <= 1e-10), "a generator has non-positive eigenvalues"
    assert np.isclose(c[0], (pi**2).sum()), "the leading weight is the identity floor"


def test_transition_matrix_limits():
    _, pi = sub.build_Q(MATRIX)
    assert np.allclose(sub.transition_matrix(0.0, MATRIX), np.eye(20))
    assert np.allclose(sub.transition_matrix(1.0, MATRIX).sum(axis=1), 1.0)
    assert np.allclose(sub.transition_matrix(1e5, MATRIX), np.tile(pi, (20, 1)), atol=1e-6)


def test_expected_identity_monotone_to_the_floor():
    d = np.linspace(0.0, 200.0, 400)
    q = sub.expected_identity(d, MATRIX, 1.0, 0.0)
    assert np.isclose(q[0], 1.0)
    assert np.all(np.diff(q) < 0)
    assert np.isclose(
        float(sub.expected_identity(1e6, MATRIX, 1.0, 0.0)), sub.q_floor(MATRIX, 0.0), atol=1e-5
    )


def test_gamma_one_gives_power_law_decay_to_the_floor():
    """With alpha = 1 the excess identity over the floor falls like 1/d, not exponentially.

    This is why the outer horizon sits so far out: at d = 200 the identity is still
    0.0055 above its floor. A grid that stops at a mean pairwise distance of 2.5 is
    nowhere near saturation. Asserted directly so a change of model or alpha handling
    that silently altered the decay rate would be caught.
    """
    f = sub.q_floor(MATRIX, 0.0)
    excess = np.array(
        [float(sub.expected_identity(d, MATRIX, 1.0, 0.0)) - f for d in (1e3, 1e4, 1e5)]
    )
    ratios = excess[:-1] / excess[1:]
    assert np.allclose(ratios, 10.0, rtol=0.05), f"expected ~1/d decay, got ratios {ratios}"


def test_invariant_sites_raise_the_floor():
    """The floor is p_inv + (1-p_inv)*sum(pi^2), which is why the mediating bands cannot
    be absolute identity thresholds: midnight (q < 0.10) is unreachable past p_inv ~ 0.043."""
    f0 = sub.q_floor(MATRIX, 0.0)
    assert sub.q_floor(MATRIX, 0.2) > 0.10 > f0
    assert np.isclose(sub.q_floor(MATRIX, 0.2), 0.2 + 0.8 * f0)


def test_distance_inversion_round_trips():
    q = np.array([0.9, 0.5, 0.3, 0.2, 0.1])
    d, sat = sub.distance_from_identity(q, MATRIX, 1.0, 0.0)
    assert not sat.any()
    assert np.allclose(sub.expected_identity(d, MATRIX, 1.0, 0.0), q, atol=1e-8)


def test_distance_is_infinite_past_the_floor():
    floor = sub.q_floor(MATRIX, 0.0)
    d, sat = sub.distance_from_identity(np.array([floor, floor / 2]), MATRIX, 1.0, 0.0)
    assert sat.all() and np.isinf(d).all()


def test_derivative_matches_finite_difference():
    d = np.array([0.05, 0.5, 2.0, 8.0, 25.0])
    h = 1e-6
    num = (sub.expected_identity(d + h, MATRIX) - sub.expected_identity(d - h, MATRIX)) / (2 * h)
    assert np.allclose(sub.d_identity_derivative(d, MATRIX), num, rtol=1e-5)


def test_alpha_moves_saturation():
    """Smaller alpha = more rate heterogeneity = identity stays informative longer."""
    d = 5.0
    assert (
        sub.expected_identity(d, MATRIX, 0.5)
        > sub.expected_identity(d, MATRIX, 1.0)
        > sub.expected_identity(d, MATRIX, 2.0)
    )


def test_unknown_matrix_names_available_ones():
    with pytest.raises(FileNotFoundError, match="Available"):
        sub.build_Q("NOPE")


def test_invariant_sites_keep_d_in_substitutions_per_alignment_site():
    """The rate normalisation, asserted where it matters.

    Gamma(alpha, alpha) has mean 1 over *variable* sites, so with a fraction ``p_inv``
    frozen the mean rate over the whole alignment would be ``1 - p_inv`` -- a branch of
    length ``d`` would deliver only ``(1 - p_inv) d`` substitutions per alignment site and
    ``d`` would no longer be in subs/site. The curve must carry the ``1/(1 - p_inv)``
    factor, which shows up as identity decaying *in step* once the differing floors are
    normalised out.
    """
    d = 3.0
    for p_inv in (0.1, 0.3, 0.5):
        q = float(sub.expected_identity(d, MATRIX, 1.0, p_inv))
        floor = sub.q_floor(MATRIX, p_inv)
        variable_part = (q - floor) / (1.0 - floor)

        # The variable sites are running at 1/(1 - p_inv) times the base rate, so their
        # divergence at d must equal the p_inv = 0 divergence evaluated at d/(1 - p_inv).
        d_eff = d / (1.0 - p_inv)
        q0 = float(sub.expected_identity(d_eff, MATRIX, 1.0, 0.0))
        floor0 = sub.q_floor(MATRIX, 0.0)
        expected = (q0 - floor0) / (1.0 - floor0)

        assert abs(variable_part - expected) < 1e-9, (
            f"p_inv={p_inv}: variable-site divergence at d should match the p_inv=0 curve "
            f"at d/(1-p_inv) = {d_eff:.3f}; got {variable_part:.6f} vs {expected:.6f}"
        )


def test_simulator_matches_the_curve_with_invariant_sites():
    """The consistency that the rate normalisation exists to preserve."""
    from twilight_zone_explorer import observables as O
    from twilight_zone_explorer import trees as T

    for p_inv in (0.0, 0.2):
        rng = np.random.default_rng(0)
        obs, exp = [], []
        for r in range(8):
            t = T.make_tree(24, 0.0, 0.0, 2.5, rng)
            seqs = sub.simulate_columns(
                t, matrix=MATRIX, alpha=1.0, p_inv=p_inv, length=800, seed=500 + r
            )
            q = O.pairwise_identity(seqs, t.labels)
            _, D = T.true_pairwise_distances(t)
            j = np.triu_indices(24, 1)
            obs.append(q[j])
            exp.append(sub.expected_identity(D[j], MATRIX, 1.0, p_inv))
        diff = abs(np.concatenate(obs).mean() - np.concatenate(exp).mean())
        assert diff < 0.01, f"p_inv={p_inv}: differ by {diff:.4f}"

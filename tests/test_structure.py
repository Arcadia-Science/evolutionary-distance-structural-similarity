import numpy as np

from twilight_zone_explorer import structure as St

from .conftest import MATRIX


def test_sigma_grows_and_is_capped():
    d = np.array([0.0, 1.0, 10.0, 100.0])
    s = St.sigma_of_d(d, 0.02, 0.05, sigma_max=0.25)
    assert np.isclose(s[0], 0.02)
    assert np.all(np.diff(s) >= 0)
    assert s.max() <= 0.25


def test_noise_free_assignment_is_exact(rng):
    D = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = St.assign_structure(
        D,
        "ou_saturating",
        {"S_inf": 0.6, "k": 1.0},
        sigma0=0.0,
        sigma1=0.0,
        sigma_max=1.0,
        rng=rng,
        matrix=MATRIX,
    )
    assert np.allclose(out.S_obs, out.S_true)
    assert np.isclose(out.S_true[0, 1], 0.6 * (1 - np.exp(-1.0)))
    assert out.clipped_frac == 0.0


def test_h_forms_use_the_exact_model_curve(rng):
    """Not Grishin's approximation. A ~0.06 offset in H is a ~0.08 *bias* in S for a form
    as steep as Chothia-Lesk, which would contaminate the horizon with bias rather than
    the attenuation being measured."""
    from twilight_zone_explorer import substitution as sub
    from twilight_zone_explorer.relationships import chothia_lesk

    D = np.array([[0.0, 5.0], [5.0, 0.0]])
    out = St.assign_structure(
        D,
        "chothia_lesk",
        {"a": 0.40, "b": 1.87},
        sigma0=0.0,
        sigma1=0.0,
        sigma_max=1.0,
        rng=rng,
        matrix=MATRIX,
    )
    H_exact = 1.0 - float(sub.expected_identity(5.0, MATRIX, 1.0, 0.0))
    assert np.isclose(out.S_true[0, 1], float(chothia_lesk(np.array([H_exact]), 0.40, 1.87)[0]))

    grishin_q = 0.07 + 0.93 * np.log1p(2 * 5.0) / 10.0
    assert abs((1 - grishin_q) - H_exact) > 0.05, "the two curves must differ materially"


def test_noise_sd_matches_sigma(rng):
    n = 200
    D = np.full((n, n), 4.0)
    np.fill_diagonal(D, 0.0)
    out = St.assign_structure(
        D,
        "ou_saturating",
        {"S_inf": 0.5, "k": 0.5},
        sigma0=0.05,
        sigma1=0.0,
        sigma_max=1.0,
        rng=rng,
        matrix=MATRIX,
    )
    iu = np.triu_indices(n, 1)
    resid = out.S_obs[iu] - out.S_true[iu]
    assert abs(resid.std() - 0.05) < 0.005


def test_clipping_is_recorded(rng):
    n = 60
    D = np.full((n, n), 20.0)
    np.fill_diagonal(D, 0.0)
    out = St.assign_structure(
        D, "linear", {"s": 0.1}, sigma0=0.3, sigma1=0.0, sigma_max=1.0, rng=rng, matrix=MATRIX
    )
    assert out.clipped_frac > 0.2, "S = 0.1*20 = 1 is on the ceiling, so noise must clip"

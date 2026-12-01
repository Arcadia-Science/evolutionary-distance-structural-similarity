import numpy as np

from twilight_zone_explorer import observables as O
from twilight_zone_explorer import substitution as sub

from .conftest import MATRIX, make_cfg


def test_identity_matrix_shape():
    seqs = {"a": "ACDE", "b": "ACDF", "c": "WWWW"}
    q = O.pairwise_identity(seqs, ("a", "b", "c"))
    assert np.allclose(np.diag(q), 1.0)
    assert np.allclose(q, q.T)
    assert np.isclose(q[0, 1], 0.75)
    assert np.isclose(q[0, 2], 0.0)


def test_kimura_floor_is_where_the_argument_vanishes():
    """p + 0.2 p^2 = 1 at p = 0.854102, i.e. q = 0.145898."""
    assert np.isclose(O.KIMURA_Q_FLOOR, 1.0 - (-1.0 + np.sqrt(1.8)) / 0.4)
    assert np.isclose(O.KIMURA_Q_FLOOR, 0.145898, atol=1e-6)
    d, sat = O.kimura_protein_distance(np.array([0.9, 0.2, O.KIMURA_Q_FLOOR - 1e-9]))
    assert not sat[0] and not sat[1] and sat[2]
    assert np.isinf(d[2])


def test_kimura_hand_computed():
    d, _ = O.kimura_protein_distance(np.array([0.9]))
    p = 0.1
    assert np.isclose(d[0], -np.log(1 - p - 0.2 * p**2))


def test_exact_ml_saturates_much_later_than_kimura():
    """Which is the whole 'fixable versus fundamental' question: a better ruler pushes the
    horizon outward. Kimura gives up at 14.6% identity, the exact curve at 5.9%."""
    assert O.KIMURA_Q_FLOOR > 2 * sub.q_floor(MATRIX, 0.0)


def test_censor_preserves_pairs_and_drop_removes_them():
    d = np.array([1.0, 2.0, np.inf, np.inf])
    sat = np.array([False, False, True, True])
    censored = O.apply_saturation_policy(d, sat, "censor", 12.0)
    assert np.all(np.isfinite(censored)) and censored[2] == 12.0
    dropped = O.apply_saturation_policy(d, sat, "drop", 12.0)
    assert np.isnan(dropped[2:]).all() and np.isfinite(dropped[:2]).all()


def test_estimate_distance_dispatches():
    cfg = make_cfg()
    q = np.array([[1.0, 0.5], [0.5, 1.0]])
    for est in ("exact_ml", "kimura", "identity_raw"):
        c = make_cfg(
            inference={
                "candidate_forms": ["ou_saturating"],
                "bootstrap": 0,
                "block_target_count": 8,
                "distance_estimator": est,
            }
        )
        out = O.estimate_distance(q, c)
        assert np.all(np.isfinite(out.d_hat))
    assert O.estimate_distance(q, cfg).d_hat[0, 1] > 0

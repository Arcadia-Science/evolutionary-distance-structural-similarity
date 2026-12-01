import numpy as np

from twilight_zone_explorer import mediating as M
from twilight_zone_explorer import substitution as sub

from .conftest import MATRIX


def _fixture(n=40, d_val=5.0):
    D = np.full((n, n), d_val)
    np.fill_diagonal(D, 0.0)
    q = np.full((n, n), float(sub.expected_identity(d_val, MATRIX, 1.0, 0.0)))
    np.fill_diagonal(q, 1.0)
    return D, q


def test_summaries_present_and_sane():
    D, q = _fixture()
    out = M.distance_summaries(D, q, seq_length=300, matrix=MATRIX)
    assert np.isclose(out["dist_mean"], 5.0)
    assert np.isclose(out["dist_cv"], 0.0)
    for k in (
        "mean_reliability",
        "frac_rel_below_0.5",
        "frac_rel_below_0.1",
        "twilight_frac",
        "midnight_frac",
        "dist_skew",
    ):
        assert k in out


def test_reliability_fraction_responds_to_depth():
    shallow = M.distance_summaries(*_fixture(d_val=1.0), seq_length=300, matrix=MATRIX)
    deep = M.distance_summaries(*_fixture(d_val=20.0), seq_length=300, matrix=MATRIX)
    assert shallow["frac_rel_below_0.5"] == 0.0
    assert deep["frac_rel_below_0.5"] == 1.0
    assert deep["mean_reliability"] < shallow["mean_reliability"]


def test_bands_are_floor_relative_so_p_inv_cannot_break_them():
    """With absolute identity bands, midnight (q < 0.10) is unreachable for any
    p_inv > 0.043 and midnight_frac would be identically zero -- exactly where the sweep
    gets interesting. Floor-relative bands stay meaningful."""
    n = 30
    for p_inv in (0.0, 0.2):
        floor = sub.q_floor(MATRIX, p_inv)
        D = np.full((n, n), 1e5)
        np.fill_diagonal(D, 0.0)
        q = np.full((n, n), floor + 1e-6)
        np.fill_diagonal(q, 1.0)
        out = M.distance_summaries(D, q, seq_length=300, matrix=MATRIX, p_inv=p_inv)
        assert out["midnight_frac"] == 1.0, f"p_inv={p_inv} must still register as midnight"


def test_actual_sequence_length_is_used_not_a_reference_length():
    """Regression test for a silent bug (COMPUTATIONAL-PLAN §0.7, test 11).

    ``distance_summaries`` used to omit ``L_ref``, so ``distance_reliability`` fell back to
    its 300-residue reference length no matter what the simulation used. Invisible while
    every run used 300; it would have corrupted any run varying length. Shorter sequences
    give noisier distance estimates, hence lower reliability and a larger low-reliability
    fraction at the same true distances.
    """
    D, q = _fixture(d_val=3.0)
    short = M.distance_summaries(D, q, seq_length=100, matrix=MATRIX)
    mid = M.distance_summaries(D, q, seq_length=300, matrix=MATRIX)
    long_ = M.distance_summaries(D, q, seq_length=1000, matrix=MATRIX)

    assert short["seq_length_actual"] == 100.0
    assert long_["seq_length_actual"] == 1000.0
    assert short["mean_reliability"] < mid["mean_reliability"] < long_["mean_reliability"], (
        f'{short["mean_reliability"]:.4f} / {mid["mean_reliability"]:.4f} / '
        f'{long_["mean_reliability"]:.4f}'
    )
    assert short["frac_rel_below_0.5"] >= mid["frac_rel_below_0.5"]

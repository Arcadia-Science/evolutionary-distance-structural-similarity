import numpy as np

from twilight_zone_explorer.controls import response_arms, run_control_family
from twilight_zone_explorer.sweep import enumerate_cells

from .conftest import make_cfg


def test_clipping_uses_same_noise_draw():
    clean = np.array([0.0, 0.5, 0.9])
    noise = np.array([-0.1, 0.1, 0.2])
    arms = response_arms(clean, noise)
    np.testing.assert_allclose(arms["noisy_unclipped"] - arms["clean"], noise)
    np.testing.assert_allclose(arms["noisy_clipped"], [0, 0.6, 1])


def test_matched_family_preserves_pairs_and_recovers_clean_oracle():
    cfg = make_cfg(tree_axes={"n_taxa": [8], "mean_pw_distance": [5.0]})
    rows, family = run_control_family(enumerate_cells(cfg)[0], 0, cfg)
    assert len(rows) == 9
    assert {r["n_pairs"] for r in rows} == {28}
    assert family["n_pairs"] == 28
    by_arm = {(r["predictor"], r["response"]): r for r in rows}
    oracle = by_arm["true", "clean"]
    assert oracle["converged"]
    assert oracle["sse"] < 1e-12
    assert abs(oracle["target__slope__relative_error"]) < 1e-4
    assert family["expected_inverse_max_abs_error"] < 1e-6
    assert not any(r["target__slope__ci_available"] for r in rows)
    for predictor in ("true", "expected_inverse", "sampled_inverse"):
        assert (
            len(
                {
                    by_arm[predictor, response]["predictor_rmse"]
                    for response in response_arms([0], [0])
                }
            )
            == 1
        )

import numpy as np

from twilight_zone_explorer.clamp_controls import run_clamp_family
from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.substitution import expected_identity, q_floor
from twilight_zone_explorer.sweep import enumerate_cells


def test_clamp_arms_match_and_large_ceiling_inverts():
    cfg = load_config("config/length_controls.yaml")
    rows = run_clamp_family(enumerate_cells(cfg)[-1], 0, cfg)
    assert len(rows) == 10
    assert len({r["response_hash"] for r in rows}) == 1
    for length in [100, 300, 1000]:
        arms = [r for r in rows if r["seq_length_actual"] == length]
        assert len({r["identity_hash"] for r in arms}) == 1
        for row in arms:
            assert np.isfinite(row["predictor_rmse"])
            np.testing.assert_allclose(
                expected_identity(row["predictor_ceiling"]),
                q_floor() + row["epsilon"],
                atol=1e-12,
            )

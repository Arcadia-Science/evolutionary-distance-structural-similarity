import numpy as np

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.dense_core import accounting, identity_bands, run_parent


def test_identity_boundaries_and_conservation():
    q = np.array([0, 0.099, 0.1, 0.199, 0.2, 0.35, 0.351, 1])
    assert identity_bands(q).tolist() == ["midnight"] * 4 + ["twilight"] * 2 + ["daylight"] * 2
    clean = np.arange(8) * 0.03
    out = accounting(clean, q, {"fine": np.linspace(0, 1, 8)})
    np.testing.assert_allclose(
        sum(out[z + "__V"] for z in ["daylight", "twilight", "midnight"]), np.var(clean)
    )
    np.testing.assert_allclose(
        sum(v for k, v in out.items() if k.startswith("cross") and k.endswith("__V")), np.var(clean)
    )
    assert out["below10__n"] == 2
    constant = accounting(np.ones(8) * 0.6, q, {})
    assert constant["V_total"] == 0 and np.isnan(constant["daylight__share"])


def test_dense_pairing():
    cfg = load_config("config/dense_core.yaml")
    fits, budgets, pairs = run_parent(0, 0, cfg, [0.1, 1.0])
    assert len(fits) == 4 and len(budgets) == 2 and len(pairs["true_distance"]) == 496
    assert len({r["identity_hash"] for r in fits}) == 1
    assert len({r["noise_hash"] for r in fits}) == 1
    for j in [0, 1]:
        assert len({r["response_hash"] for r in fits if r["half_index"] == j}) == 1
    assert all(r["seq_length_actual"] == 300 for r in fits)

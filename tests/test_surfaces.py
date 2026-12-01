import numpy as np
import pandas as pd

from twilight_zone_explorer.surfaces import build_surfaces, iso_power_horizons


def _surface():
    return {
        "depths": np.array([0.1, 0.3, 1.0, 2.5, 5.0, 10.0, 20.0]),
        "betas": np.array([-1.9, 0.0, 10.0]),
        "power": np.stack(
            [
                np.array([0.2, 0.5, 0.9, 0.95, 0.85, 0.4, 0.1]),
                np.array([0.2, 0.4, 0.7, 0.9, 0.9, 0.5, 0.2]),
                np.array([0.1, 0.2, 0.4, 0.5, 0.4, 0.2, 0.1]),
            ],
            axis=1,
        ),
        "value": "power_param_recovery",
    }


def test_horizons_bracket_the_habitable_band():
    h = iso_power_horizons(_surface(), 0.8)
    assert h["inner"][0] < h["outer"][0]
    assert h["inner"][1] < h["outer"][1]
    assert np.isnan(h["inner"][2]) and np.isnan(h["outer"][2]), "a column that never crosses"


def test_horizon_interpolates_rather_than_snapping_to_the_grid():
    h = iso_power_horizons(_surface(), 0.8)
    assert h["inner"][0] not in set(_surface()["depths"])
    assert 0.3 < h["inner"][0] < 1.0


def test_comb_stays_habitable_further_when_it_should():
    h = iso_power_horizons(_surface(), 0.8)
    assert h["inner"][0] < h["inner"][1], "the comb should reach the band sooner here"


def test_build_surfaces_pivots_the_grid():
    rows = []
    for mpd in (0.3, 1.0, 2.5):
        for beta in (-1.9, 0.0):
            rows.append(
                {
                    "true_form": "linear",
                    "n_taxa": 32,
                    "clock_cv": 0.3,
                    "gamma_alpha": 1.0,
                    "p_inv": 0.0,
                    "seq_length": 200,
                    "sigma0": 0.02,
                    "sigma1": 0.0,
                    "mean_pw_distance": mpd,
                    "beta": beta,
                    "power_param_recovery": 0.5 + 0.1 * mpd,
                }
            )
    surfaces = build_surfaces(pd.DataFrame(rows))
    assert len(surfaces) == 1
    s = next(iter(surfaces.values()))
    assert s["power"].shape == (3, 2)
    assert np.allclose(s["depths"], [0.3, 1.0, 2.5])


def test_absent_boundary_is_nan_not_the_grid_edge():
    """Reporting the grid edge would invent a boundary that was never observed, and the
    boundary is the headline result."""
    s = _surface()
    s["power"] = np.stack(
        [
            np.full(7, 0.95),  # never falls: no outer boundary
            np.array([0.2, 0.4, 0.7, 0.9, 0.9, 0.5, 0.2]),  # both boundaries bracketed
            np.full(7, 0.1),  # never crosses at all
        ],
        axis=1,
    )
    h = iso_power_horizons(s, 0.8)
    assert np.isnan(h["inner"][0]) and np.isnan(h["outer"][0])
    assert h["censored_inner"][0] and h["censored_outer"][0]
    assert np.isfinite(h["inner"][1]) and np.isfinite(h["outer"][1])
    assert not h["censored_inner"][1] and not h["censored_outer"][1]
    assert np.isnan(h["inner"][2]) and not h["censored_inner"][2], "never crossing is not censoring"

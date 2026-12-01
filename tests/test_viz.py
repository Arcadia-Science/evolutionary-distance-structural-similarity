"""Smoke tests for the figures.

Charts are the M1 deliverable, so a crash here is as bad as a wrong number. These check
that each figure renders, and that the colour rules the palette depends on hold.
"""

import numpy as np
import pytest

from twilight_zone_explorer.surfaces import build_surfaces, iso_power_horizons
from twilight_zone_explorer.viz import style
from twilight_zone_explorer.viz.surfaces import (
    _spread_labels,
    plot_attenuation,
    plot_horizon_scatter,
    plot_power_heatmap,
    plot_power_vs_depth,
)


@pytest.fixture
def surface():
    return {
        "depths": np.array([0.1, 0.3, 1.0, 2.5, 5.0, 10.0, 20.0]),
        "betas": np.array([-1.9, 0.0, 10.0]),
        "power": np.stack(
            [
                np.array([0.2, 0.5, 0.9, 0.95, 0.85, 0.4, 0.1]),
                np.array([0.2, 0.4, 0.7, 0.9, 0.9, 0.5, 0.2]),
                np.array([np.nan, 0.2, 0.4, 0.5, 0.4, 0.2, 0.1]),
            ],
            axis=1,
        ),
        "value": "power_param_recovery",
    }


def test_heatmap_renders(surface, tmp_path):
    out = plot_power_heatmap(surface, iso_power_horizons(surface, 0.8), "t", tmp_path / "h.png")
    assert out.exists() and out.stat().st_size > 5000


def test_power_vs_depth_renders(surface, tmp_path):
    out = plot_power_vs_depth(surface, 0.8, "t", tmp_path / "d.png")
    assert out.exists() and out.stat().st_size > 5000


def test_attenuation_renders(tmp_path):
    d = np.array([0.1, 1.0, 10.0])
    series = {
        b: (d, np.array([0.05, 0.1, 0.08]), np.array([0.01, 0.01, 0.02])) for b in (-1.9, 0.0)
    }
    out = plot_attenuation(series, 0.1, "t", tmp_path / "a.png")
    assert out.exists() and out.stat().st_size > 5000


def test_horizon_scatter_renders(tmp_path, rng):
    panels = []
    for label, mpd in (("d = 1", 1.0), ("d = 20", 20.0)):
        x = np.abs(rng.normal(mpd, mpd * 0.5, 300))
        panels.append(
            {
                "x": x,
                "y": np.clip(0.1 * x + rng.normal(0, 0.05, 300), 0, 1),
                "label": label,
                "ceiling": 12.4,
                "curve": (np.linspace(0.01, 12.4, 50), 0.1 * np.linspace(0.01, 12.4, 50)),
            }
        )
    out = plot_horizon_scatter(panels, "t", tmp_path / "s.png")
    assert out.exists() and out.stat().st_size > 5000


def test_figures_tolerate_missing_cells(surface, tmp_path):
    """A beta column that never crosses the threshold yields NaN horizons; the figure must
    still render rather than raising."""
    h = iso_power_horizons(surface, 0.99)
    assert np.isnan(h["inner"]).all()
    assert plot_power_heatmap(surface, h, "t", tmp_path / "n.png").exists()


def test_labels_are_pushed_apart():
    ys = [0.867, 0.852, 0.800]
    out = _spread_labels(ys, 0.06)
    assert np.all(np.diff(sorted(out)) >= 0.06 - 1e-9), out
    # relative order must survive, or a label would point at the wrong series
    assert [sorted(out).index(v) for v in out] == [sorted(ys).index(v) for v in ys]


def test_labels_left_alone_when_already_separated():
    ys = [0.1, 0.5, 0.9]
    assert _spread_labels(ys, 0.06) == ys


def test_sequential_ramp_is_monotone_in_lightness():
    """Sequential encoding means one hue, light to dark: "darker" must read as "more"."""
    from matplotlib.colors import to_rgb

    lum = [
        0.2126 * r + 0.7152 * g + 0.0722 * b
        for r, g, b in (to_rgb(c) for c in style.SEQUENTIAL_STEPS)
    ]
    assert all(a > b for a, b in zip(lum, lum[1:], strict=False)), lum


def test_categorical_palette_is_fixed_order_and_finite():
    assert style.series_color(0) == style.CATEGORICAL[0]
    assert style.series_color(4) == style.CATEGORICAL[4]
    with pytest.raises(IndexError):
        style.series_color(len(style.CATEGORICAL))


def test_build_surfaces_titles_only_the_varying_fields(tmp_path):
    """A title naming every constant field stretches the canvas and squashes the plot."""
    import pandas as pd

    rows = []
    for form in ("linear", "ou_saturating"):
        for mpd in (1.0, 2.5):
            for beta in (0.0, 10.0):
                rows.append(
                    {
                        "true_form": form,
                        "n_taxa": 32,
                        "clock_cv": 0.3,
                        "gamma_alpha": 1.0,
                        "p_inv": 0.0,
                        "seq_length": 200,
                        "sigma0": 0.02,
                        "sigma1": 0.0,
                        "mean_pw_distance": mpd,
                        "beta": beta,
                        "power_param_recovery": 0.7,
                    }
                )
    surfaces = build_surfaces(pd.DataFrame(rows))
    labels = [s["label"] for s in surfaces.values()]
    assert all(lab.startswith("true_form=") for lab in labels)
    assert all("seq_length" not in lab for lab in labels), labels


def test_power_by_series_renders(tmp_path):
    """The cross-cut the outer-boundary question needs: one line per taxon count."""
    from twilight_zone_explorer.viz.surfaces import plot_power_by_series

    depths = np.array([0.1, 1.0, 10.0, 80.0])
    series = {
        8: [0.4, 1.0, 0.8, 0.55],
        16: [0.2, 1.0, 0.97, 0.9],
        32: [0.1, 1.0, 1.0, 0.99],
        64: [0.05, 1.0, 1.0, 1.0],
    }
    out = plot_power_by_series(depths, series, "n_taxa", 0.8, "t", tmp_path / "n.png", fmt="d")
    assert out.exists() and out.stat().st_size > 5000


def test_power_by_series_refuses_to_cycle_colours(tmp_path):
    from twilight_zone_explorer.viz.surfaces import plot_power_by_series

    depths = np.array([1.0, 2.0])
    series = {k: [0.5, 0.5] for k in range(6)}
    with pytest.raises(IndexError):
        plot_power_by_series(depths, series, "k", 0.8, "t", tmp_path / "x.png", fmt="d")


def test_vector_companions_and_background(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    style.save_figure(fig, tmp_path / "example.png")
    for suffix in ("png", "svg", "pdf"):
        assert (tmp_path / f"example.{suffix}").stat().st_size > 0
    assert fig.get_facecolor() == to_rgba(style.SURFACE)
    assert ax.get_facecolor() == to_rgba(style.SURFACE)
    assert style.SURFACE.lower() in (tmp_path / "example.svg").read_text().lower()
    plt.close(fig)

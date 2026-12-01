import numpy as np
import pytest

from twilight_zone_explorer.boundary_extension import wide_fit


@pytest.mark.parametrize("rate", [1e-8, 0.07, 70, 1e6])
def test_wide_search_recovers_resolved_curves_across_extension_rates(rate):
    x = np.geomspace(0.001, 100, 120) / rate
    y = 0.6 * -np.expm1(-rate * x)
    theta, loss, ok = wide_fit(x, y)
    assert ok and loss < 1e-14
    assert theta["k"] == pytest.approx(rate, rel=1e-6)
    assert theta["S_inf"] == pytest.approx(0.6, rel=1e-6)


def test_wide_search_improves_on_restrictive_rate_bound():
    x = np.geomspace(0.00001, 0.1, 120)
    y = 0.02 * -np.expm1(-1000 * x)
    theta, loss, ok = wide_fit(x, y, dict(S_inf=0.02, k=50))
    assert ok and theta["k"] > 999 and loss < 1e-14


def test_zero_distances_are_unresolved_not_successful():
    _, loss, ok = wide_fit(np.zeros(20), np.ones(20) * 0.01)
    assert not ok and np.isinf(loss)

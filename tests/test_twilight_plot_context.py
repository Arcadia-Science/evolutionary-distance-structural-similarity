"""The contextual strip counts families once and uses the declared identity band."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from twilight_plot_context import expected_boundaries, family_coverage

from twilight_zone_explorer.substitution import expected_identity


def test_expected_pairwise_boundaries():
    bounds = expected_boundaries()
    assert 0 < bounds[0] < bounds[1]
    np.testing.assert_allclose(
        expected_identity(np.array(bounds), matrix="WAG", alpha=1.0, p_inv=0.0),
        [0.35, 0.20],
        atol=1e-12,
    )


def test_inclusive_observed_band_and_unique_family_accounting():
    i, j = np.triu_indices(32, 1)
    q = np.full(496, 0.8)
    q[:4] = [0.20, 0.35, 0.199, 0.351]
    pair = pd.DataFrame(dict(parent_id="a", tip_i=i, tip_j=j, observed_identity=q))
    other = pair.assign(parent_id="b", observed_identity=0.25)
    pairs = pd.concat([pair, other], ignore_index=True)
    design = pd.DataFrame(dict(parent_id=["a", "b"], depth_index=0, beta=0))
    result = family_coverage(pairs, design)
    assert result.twilight_pairs.tolist() == [2, 496]
    assert result.twilight_fraction.mean() == pytest.approx((2 / 496 + 1) / 2)
    with pytest.raises(AssertionError):
        family_coverage(pairs, pd.concat([design, design]))
    with pytest.raises(AssertionError):
        family_coverage(pd.concat([pairs, pair.iloc[:1]]), design)

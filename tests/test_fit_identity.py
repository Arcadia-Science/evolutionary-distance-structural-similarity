"""Cached fitting results require complete code and numerical identities."""

import copy
from pathlib import Path

import pytest

from twilight_zone_explorer.fit_identity import fit_identity, require_fit_identity

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("module", ["relationships", "substitution"])
def test_changed_bounds_or_predictor_refuses_reuse(module):
    expected = fit_identity(ROOT)
    previous = copy.deepcopy(expected)
    previous["sources"][f"src/twilight_zone_explorer/{module}.py"] = "old-code"
    with pytest.raises(ValueError, match=module):
        require_fit_identity({"fit_identity": previous}, expected)


def test_missing_identity_or_numerical_change_refuses_reuse():
    expected = fit_identity(ROOT)
    for previous in [{}, {"fit_identity": {**expected, "numerical_environment": "different"}}]:
        with pytest.raises(ValueError, match="fresh output"):
            require_fit_identity(previous, expected)
    require_fit_identity({"fit_identity": copy.deepcopy(expected)}, expected)

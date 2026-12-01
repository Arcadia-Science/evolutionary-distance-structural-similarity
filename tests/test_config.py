import pytest
from pydantic import ValidationError

from twilight_zone_explorer.config import SweepConfig

from .conftest import make_cfg


def test_hash_is_stable_and_short():
    assert make_cfg().config_hash == make_cfg().config_hash
    assert len(make_cfg().config_hash) == 12


def test_hash_invariant_to_key_order():
    a = make_cfg()
    d = a.model_dump(mode="json")
    reordered = {k: d[k] for k in reversed(list(d))}
    assert SweepConfig.model_validate(reordered).config_hash == a.config_hash


def test_hash_invariant_to_explicit_defaults():
    """Two configs describing the same run must hash the same."""
    a = make_cfg()
    b = make_cfg(scoring={"param_rel_tol": 0.25, "ci_level": 0.95, "require_ci_coverage": False})
    assert a.config_hash == b.config_hash


def test_hash_changes_with_any_value():
    assert make_cfg().config_hash != make_cfg(noise={"sigma0": [0.03]}).config_hash


def test_beta_below_minus_two_rejected():
    """beta = -2 is Aldous' caterpillar limit; below it the weights are undefined."""
    with pytest.raises(ValidationError, match="beta must be >= -2"):
        make_cfg(
            tree_axes={"n_taxa": [24], "mean_pw_distance": [1.0], "beta": [-2.5], "clock_cv": [0.0]}
        )


def test_generating_form_must_be_a_candidate():
    """Otherwise the true form is never fit and parameter recovery is unscoreable."""
    with pytest.raises(ValidationError, match="not in candidate_forms"):
        make_cfg(inference={"candidate_forms": ["linear"], "bootstrap": 0, "block_target_count": 8})


def test_too_few_blocks_rejected():
    with pytest.raises(ValidationError, match="block_target_count must be >= 5"):
        make_cfg(
            inference={
                "candidate_forms": ["ou_saturating"],
                "bootstrap": 10,
                "block_target_count": 3,
            }
        )


def test_extra_keys_rejected():
    with pytest.raises(ValidationError):
        make_cfg(runtime={"replicates": 1, "results_dir": "x", "typo_field": 3})


def test_axis_a_reach_flags_a_grid_that_misses_the_horizon():
    from twilight_zone_explorer.config import axis_a_reach

    shallow = make_cfg(
        tree_axes={"n_taxa": [24], "mean_pw_distance": [0.1, 2.5], "beta": [0.0], "clock_cv": [0.0]}
    )
    deep = make_cfg(
        tree_axes={
            "n_taxa": [24],
            "mean_pw_distance": [0.1, 20.0],
            "beta": [0.0],
            "clock_cv": [0.0],
        }
    )
    assert not axis_a_reach(shallow)["reaches_outer_horizon"]
    assert axis_a_reach(deep)["reaches_outer_horizon"]


def test_deprecated_estimator_name_is_canonicalised():
    """`exact_ml` overstated what the estimator is (it inverts expected identity, i.e. the
    binomial MLE for the match count, not full amino-acid ML). Old configs still load."""
    cfg = make_cfg(
        inference={
            "candidate_forms": ["ou_saturating"],
            "bootstrap": 0,
            "block_target_count": 8,
            "distance_estimator": "exact_ml",
        }
    )
    assert cfg.inference.distance_estimator == "identity_inverse"


def test_two_compartment_rejected_as_a_generating_form():
    """Its four parameters enter through only three combinations, so recovery scoring on
    all four would measure nothing."""
    with pytest.raises(ValidationError, match="structurally unidentifiable"):
        make_cfg(
            relationships=[
                {
                    "name": "two_compartment",
                    "x_variable": "d",
                    "params": {
                        "w": [0.5],
                        "k_core": [1.0],
                        "s_periph": [0.05],
                        "S_core_inf": [0.6],
                    },
                }
            ],
            inference={
                "candidate_forms": ["two_compartment"],
                "bootstrap": 0,
                "block_target_count": 8,
            },
        )


def test_two_compartment_redundancy_is_real():
    """Demonstrates the redundancy rather than asserting it: two different parameter sets
    give identical curves at every distance."""
    import numpy as np

    from twilight_zone_explorer.relationships import two_compartment

    d = np.linspace(0, 20, 200)
    a = two_compartment(d, w=0.5, k_core=1.0, s_periph=0.1, S_core_inf=0.6)
    b = two_compartment(d, w=0.6, k_core=1.0, s_periph=0.125, S_core_inf=0.5)
    assert np.allclose(a, b)


def test_new_defaults_and_historical_hashes():
    from twilight_zone_explorer.config import load_config

    assert make_cfg().runtime.seed_policy == "scientific_v1"
    assert load_config("config/mvp.yaml").runtime.seed_policy == "scientific_v1"
    assert load_config("config/dense_core.yaml").config_hash == "50d6d93bd5cb"
    a = make_cfg(scoring={"require_ci_coverage": True})
    b = make_cfg(scoring={"require_ci_coverage": False})
    assert a.config_hash == b.config_hash
    assert a.seed_hash == b.seed_hash


@pytest.mark.parametrize(
    "bands",
    [
        {"twilight_rel_identity": [0.2, 0.1]},
        {"midnight_rel_identity": 0.2},
        {"midnight_rel_identity": 0.05},
        {"twilight_rel_identity": [0.1, float("nan")]},
        {"reliability_cuts": [1.1]},
    ],
)
def test_invalid_mediating_bands_rejected(bands):
    from twilight_zone_explorer.config import MediatingBands

    with pytest.raises(ValidationError):
        MediatingBands(**bands)

import numpy as np
import pytest

from twilight_zone_explorer.config import SweepConfig

MATRIX = "WAG"


def make_cfg(**over) -> SweepConfig:
    base = {
        "name": "test",
        "tree_axes": {
            "n_taxa": [24],
            "mean_pw_distance": [2.5],
            "beta": [0.0],
            "clock_cv": [0.3],
        },
        "substitution": {
            "matrix": MATRIX,
            "gamma_alpha": [1.0],
            "p_inv": [0.0],
            "seq_length": [200],
        },
        "relationships": [
            {"name": "ou_saturating", "x_variable": "d", "params": {"S_inf": [0.6], "k": [1.0]}}
        ],
        "noise": {"sigma0": [0.02], "sigma1": [0.0]},
        "inference": {
            "candidate_forms": ["ou_saturating", "chothia_lesk"],
            "bootstrap": 0,
            "block_target_count": 8,
        },
        "scoring": {},
        "runtime": {"replicates": 2, "results_dir": "results/test"},
    }
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = {**base[k], **v}
        else:
            base[k] = v
    return SweepConfig.model_validate(base)


@pytest.fixture
def cfg() -> SweepConfig:
    return make_cfg()


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20260101)

"""Fail-closed execution contract for the fixed, completed dense study."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .numerical_environment import numerical_environment
from .regimes import ALL_SCENARIOS


def validate_dense_config(cfg, grid):
    expected = {
        "tree_axes": {"n_taxa": [32], "clock_cv": [0.3], "height_model": "coalescent"},
        "substitution": {
            "matrix": "WAG",
            "gamma_alpha": [1.0],
            "p_inv": [0.0],
            "seq_length": [300],
        },
        "noise": {"sigma0": [0.02], "sigma1": [0.0], "sigma_max": 0.25},
        "inference": {
            "distance_estimator": "identity_inverse",
            "candidate_forms": ["ou_saturating"],
            "bootstrap": 0,
            "h_max_epsilon": 0.001,
            "saturation_policy": "censor",
        },
        "scoring": {
            "param_rel_tol": 0.25,
            "ci_level": 0.95,
            "power_threshold": 0.8,
        },
        "runtime": {"replicates": 50, "simulator": "native", "dump_pairs": False},
    }
    payload = cfg.model_dump(mode="json")
    for section, fields in expected.items():
        for key, value in fields.items():
            if payload[section][key] != value:
                raise ValueError(f"Fixed dense protocol requires {section}.{key}={value!r}")
    if len(cfg.tree_axes.beta) != 1 or len(cfg.relationships) != 1:
        raise ValueError("Fixed dense protocol requires one beta and one relationship")
    rel = cfg.relationships[0]
    if rel.name != "ou_saturating" or rel.x_variable != "d" or rel.params["S_inf"] != [0.6]:
        raise ValueError("Fixed dense protocol requires OU(d), S_inf=0.6")
    if cfg.resolution_scenarios != list(ALL_SCENARIOS):
        raise ValueError("Fixed dense protocol requires the three standard resolution scenarios")
    if len(grid) != 256 or grid.duplicated(["depth_index", "half_index"]).any():
        raise ValueError("Fixed dense protocol requires the complete 16 by 16 grid")
    depths, halves = np.geomspace(0.03, 120, 16), np.geomspace(0.1, 100, 16)
    for index, values, column in [
        ("depth_index", depths, "mean_pw_distance"),
        ("half_index", halves, "half_distance"),
    ]:
        if set(grid[index]) != set(range(16)):
            raise ValueError(f"Invalid {index}")
        np.testing.assert_allclose(grid[column], values[grid[index].to_numpy(dtype=int)])
    np.testing.assert_allclose(cfg.tree_axes.mean_pw_distance, depths)
    np.testing.assert_allclose(rel.params["k"], np.log(2) / halves)


def execution_metadata(cfg, metric_signature, runner_path, grid_path):
    payload = dict(
        config_hash=cfg.config_hash,
        metric_signature=metric_signature,
        numerical_signature=numerical_environment()["signature"],
        runner_sha256=hashlib.sha256(Path(runner_path).read_bytes()).hexdigest(),
        grid_sha256=hashlib.sha256(Path(grid_path).read_bytes()).hexdigest(),
    )
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {"dense_execution_signature": signature}


def require_matching_checkpoint(metadata, expected):
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError(
            "Dense checkpoint provenance differs or is missing; use a fresh results_dir "
            "to preserve the existing results."
        )

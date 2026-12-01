import numpy as np

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.dense_core import run_parent


def test_legacy_config_and_parent_replay():
    cfg = load_config("config/dense_core.yaml")
    assert cfg.config_hash == "50d6d93bd5cb"
    assert cfg.seed_hash == cfg.config_hash


def test_scientific_stream_survives_execution_and_analysis_changes():
    cfg = load_config("config/dense_core.yaml")
    cfg.runtime.seed_policy = "scientific_v1"
    before = cfg.seed_hash
    first = run_parent(0, 0, cfg, [0.1])[2]
    cfg.runtime.n_jobs = 17
    cfg.runtime.results_dir = "results/another_location"
    cfg.runtime.replicates = 60
    cfg.name = "renamed"
    # Bootstrap is unsupported by the worker; test seed stability separately.
    cfg.inference.bootstrap = 400
    cfg.scoring.param_rel_tol = 0.1
    assert cfg.seed_hash == before
    cfg.inference.bootstrap = 0
    second = run_parent(0, 0, cfg, [0.1])[2]
    for key in ["true_distance", "observed_identity", "standard_noise"]:
        np.testing.assert_array_equal(first[key], second[key])
    cfg.runtime.seed += 1
    assert cfg.seed_hash != before


def test_dense_protocol_rejects_ignored_axis_and_changed_noise():
    import pandas as pd
    import pytest

    from twilight_zone_explorer.dense_protocol import validate_dense_config

    cfg = load_config("config/dense_core.yaml")
    # Keep this unit test independent of generated, gitignored study results.
    grid = pd.DataFrame(
        {
            "depth_index": np.repeat(np.arange(16), 16),
            "half_index": np.tile(np.arange(16), 16),
            "mean_pw_distance": np.repeat(np.geomspace(0.03, 120, 16), 16),
            "half_distance": np.tile(np.geomspace(0.1, 100, 16), 16),
        }
    )
    validate_dense_config(cfg, grid)
    cfg.noise.sigma1 = [0.01]
    with pytest.raises(ValueError, match="sigma1"):
        validate_dense_config(cfg, grid)
    cfg.noise.sigma1 = [0.0]
    cfg.tree_axes.beta = [0.0, 2.0]
    with pytest.raises(ValueError, match="one beta"):
        validate_dense_config(cfg, grid)


def test_checkpoint_invalidated_by_runner_or_grid_change(tmp_path):
    import pytest

    from twilight_zone_explorer.dense_protocol import (
        execution_metadata,
        require_matching_checkpoint,
    )

    cfg = load_config("config/dense_core.yaml")
    runner, grid = tmp_path / "runner.py", tmp_path / "grid.csv"
    runner.write_text("original")
    grid.write_text("original")
    expected = execution_metadata(cfg, "metric", runner, grid)
    require_matching_checkpoint(expected, expected)
    with pytest.raises(ValueError, match="fresh results_dir"):
        require_matching_checkpoint({}, expected)
    for path in [runner, grid]:
        path.write_text("changed")
        changed = execution_metadata(cfg, "metric", runner, grid)
        with pytest.raises(ValueError, match="fresh results_dir"):
            require_matching_checkpoint(expected, changed)
        path.write_text("original")

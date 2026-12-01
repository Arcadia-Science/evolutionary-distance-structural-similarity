import importlib.util
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from twilight_zone_explorer import mixed_families as mf
from twilight_zone_explorer.rng import derive_seed


def config():
    spec = importlib.util.spec_from_file_location(
        "confirmation", "scripts/mixed_family_confirmation.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.configuration()


def test_anchor_and_sequence_streams_ignore_execution_settings():
    cfg = config()
    key = mf.namespace(cfg)
    anchors = [mf.select_anchor(cfg, 0, r) for r in range(50)]
    sequence_seed = derive_seed(key, 0, 0, "sequences")
    cfg.runtime.n_jobs = 1
    cfg.runtime.results_dir = "elsewhere"
    cfg.runtime.replicates = 500
    assert mf.namespace(cfg) == key
    assert anchors == [mf.select_anchor(cfg, 0, r) for r in range(50)]
    assert all(0 <= a < 32 for a in anchors) and len(set(anchors)) > 1
    assert derive_seed(mf.namespace(cfg), 0, 0, "sequences") == sequence_seed
    cfg.noise.sigma0 = [0.1]
    with pytest.raises(ValueError, match="noise"):
        mf.validate_config(cfg)


def test_no_hit_collection_keeps_singletons_and_same_groups_across_responses(tmp_path, monkeypatch):
    def no_hits(command, **kwargs):
        Path(command[4]).write_text("")

    monkeypatch.setattr(mf.subprocess, "run", no_hits)
    status = mf.run_collection(config().model_dump(mode="json"), 0, 0, tmp_path, Path.cwd())
    assert status["status"] == "passed"
    dest = tmp_path / "cell0_rep0"
    row = pd.read_csv(dest / "score.csv").iloc[0]
    assert row.target_pair_retention == 0 and row.anchor_recall == 1 / 32
    assert row.anchor_tip == status["anchor_tip"]
    assert row.predicted_joined_pairs == 0 and pd.isna(row.false_join_fraction)
    budget = pd.read_parquet(dest / "budgets.parquet")
    assert len(budget) == 12
    assert budget[budget.grouping == "mmseqs"].V_retained.eq(0).all()
    assert budget[budget.grouping == "mmseqs"].pair_retention.eq(0).all()


def test_search_failure_is_preserved_not_scored(tmp_path, monkeypatch):
    def failure(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(mf.subprocess, "run", failure)
    status = mf.run_collection(config().model_dump(mode="json"), 0, 0, tmp_path, Path.cwd())
    assert status["status"] == "failed"
    dest = tmp_path / "cell0_rep0"
    assert json.loads((dest / "status.json").read_text())["status"] == "failed"
    assert not (dest / "score.csv").exists()


def test_expanded_identity_anchors_and_seed_separation():
    import numpy as np

    from twilight_zone_explorer.config import SweepConfig
    from twilight_zone_explorer.substitution import expected_identity

    original = config()
    raw = original.model_dump(mode="json")
    raw["name"] = "mixed_family_identity_expansion_v1"
    raw["runtime"]["seed"] = 20260928
    raw["tree_axes"]["mean_pw_distance"] = list(mf.EXPANDED_DISTANCES)
    expanded = SweepConfig.model_validate(raw)
    mf.validate_config(expanded)
    np.testing.assert_allclose(
        expected_identity(mf.EXPANDED_DISTANCES, matrix="WAG", alpha=1, p_inv=0),
        mf.IDENTITY_TARGETS,
        atol=1e-12,
        rtol=0,
    )
    assert mf.namespace(expanded) != mf.namespace(original)
    expanded.tree_axes.mean_pw_distance[0] += 0.01
    with pytest.raises(ValueError, match="depth"):
        mf.validate_config(expanded)


def test_expanded_last_cell_uses_correct_beta_and_distance(tmp_path, monkeypatch):
    import numpy as np

    from twilight_zone_explorer.config import SweepConfig

    def no_hits(command, **kwargs):
        Path(command[4]).write_text("")

    monkeypatch.setattr(mf.subprocess, "run", no_hits)
    raw = config().model_dump(mode="json")
    raw["name"] = "mixed_family_identity_expansion_v1"
    raw["tree_axes"]["mean_pw_distance"] = list(mf.EXPANDED_DISTANCES)
    cfg = SweepConfig.model_validate(raw)
    status = mf.run_collection(cfg.model_dump(mode="json"), 17, 0, tmp_path, Path.cwd())
    assert status["status"] == "passed"
    assert status["beta"] == 10
    pairs = pd.read_parquet(tmp_path / "cell17_rep0/target_pairs.parquet")
    assert np.isclose(pairs.true_distance.mean(), mf.EXPANDED_DISTANCES[-1])

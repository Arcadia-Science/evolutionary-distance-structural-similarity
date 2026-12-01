import numpy as np
import pytest

from twilight_zone_explorer.pipeline import run_replicate
from twilight_zone_explorer.sweep import enumerate_cells

from .conftest import make_cfg

CELL = {
    "cell_id": 0,
    "n_taxa": 24,
    "mean_pw_distance": 2.5,
    "beta": 0.0,
    "clock_cv": 0.3,
    "gamma_alpha": 1.0,
    "p_inv": 0.0,
    "seq_length": 200,
    "sigma0": 0.02,
    "sigma1": 0.0,
    "true_form": "ou_saturating",
    "true_params": {"S_inf": 0.6, "k": 1.0},
}


def test_one_row_per_candidate_form():
    cfg = make_cfg()
    rows = run_replicate(CELL, 0, cfg)
    assert len(rows) == len(cfg.inference.candidate_forms)
    assert {r["fitted_form"] for r in rows} == set(cfg.inference.candidate_forms)


def test_every_row_shares_the_replicate_verdict():
    rows = run_replicate(CELL, 0, make_cfg())
    assert len({r["selected_form"] for r in rows}) == 1


def test_common_pair_count_across_forms():
    rows = run_replicate(CELL, 0, make_cfg())
    assert len({r["n_pairs_used"] for r in rows}) == 1


def test_recovers_the_truth_at_mid_depth():
    import json

    rows = run_replicate(CELL, 0, make_cfg())
    truth = next(r for r in rows if r["fitted_form"] == "ou_saturating")
    theta = json.loads(truth["fitted_params"])
    assert abs(theta["S_inf"] - 0.6) / 0.6 < 0.25
    assert abs(theta["k"] - 1.0) / 1.0 < 0.35


@pytest.mark.reproducibility
def test_byte_identical_reproduction():
    """Same-session determinism; historical replay uses a separate frozen fixture."""
    cfg = make_cfg()
    a = run_replicate(CELL, 0, cfg)
    b = run_replicate(CELL, 0, cfg)
    assert [r["fitted_params"] for r in a] == [r["fitted_params"] for r in b]


def test_statistically_reproducible_within_a_session():
    """The CI gate: same seed gives the same answer, without depending on numpy's exact
    distribution streams."""
    cfg = make_cfg()
    a = run_replicate(CELL, 0, cfg)
    b = run_replicate(CELL, 0, cfg)
    assert np.isclose(a[0]["aic"], b[0]["aic"], rtol=1e-12)
    assert np.isclose(a[0]["dist_mean"], b[0]["dist_mean"], rtol=1e-12)


def test_different_replicates_differ():
    cfg = make_cfg()
    assert run_replicate(CELL, 0, cfg)[0]["aic"] != run_replicate(CELL, 1, cfg)[0]["aic"]


def test_config_hash_enters_the_seed():
    """Otherwise two different configs would share stochastic draws.

    Asserted on dist_cv, not dist_mean: the mean is pinned to the target exactly by
    rescale_to_mean_pairwise, so it is identical by construction and could never detect
    this. The CV reflects the topology and ages that were actually drawn.
    """
    a = run_replicate(CELL, 0, make_cfg())
    b = run_replicate(CELL, 0, make_cfg(noise={"sigma0": [0.02001]}))
    assert a[0]["dist_mean"] == b[0]["dist_mean"] == CELL["mean_pw_distance"]
    assert a[0]["dist_cv"] != b[0]["dist_cv"]


def test_enumerate_cells_is_stable_and_covers_the_grid():
    cfg = make_cfg(
        tree_axes={
            "n_taxa": [16, 32],
            "mean_pw_distance": [1.0, 2.5],
            "beta": [0.0, 10.0],
            "clock_cv": [0.3],
        }
    )
    cells = enumerate_cells(cfg)
    assert len(cells) == 8
    assert [c["cell_id"] for c in cells] == list(range(8))
    assert enumerate_cells(cfg) == cells


def test_drop_policy_removes_pairs_censor_keeps_them():
    deep = {**CELL, "mean_pw_distance": 40.0}
    censor = run_replicate(deep, 0, make_cfg())
    drop = run_replicate(
        deep,
        0,
        make_cfg(
            inference={
                "candidate_forms": ["ou_saturating", "chothia_lesk"],
                "bootstrap": 0,
                "block_target_count": 8,
                "saturation_policy": "drop",
            }
        ),
    )
    assert censor[0]["saturated_frac"] > 0.0
    assert drop[0]["n_pairs_used"] < censor[0]["n_pairs_used"]


def test_resume_checks_provenance_not_just_existence(tmp_path):
    """A cell file from a *different* config occupies the same path, and a truncated write
    would otherwise be accepted silently."""
    import pandas as pd

    from twilight_zone_explorer.io import write_parquet
    from twilight_zone_explorer.sweep import _is_reusable

    cfg = make_cfg()
    other = make_cfg(noise={"sigma0": [0.09]})
    cell = {"cell_id": 3}
    assert not _is_reusable(tmp_path, cell, cfg), "absent file"

    write_parquet(pd.DataFrame({"a": [1]}), tmp_path / "cell_00003.parquet", cfg)
    assert _is_reusable(tmp_path, cell, cfg)
    assert not _is_reusable(tmp_path, cell, other), "different config must not be reused"

    (tmp_path / "cell_00003.parquet").write_bytes(b"not parquet")
    assert not _is_reusable(tmp_path, cell, cfg), "corrupt file must not be reused"

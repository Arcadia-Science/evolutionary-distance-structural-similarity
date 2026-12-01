import numpy as np
import pandas as pd

from twilight_zone_explorer.estimands import aggregate_targets, ou_metrics, target_metrics


def test_slope_accuracy_does_not_require_parameter_accuracy():
    row = ou_metrics(dict(S_inf=0.3, k=2.0), dict(S_inf=0.6, k=1.0), {}, True)
    assert row["target__slope__error"] == 0
    assert abs(row["target__k__relative_error"]) > 0.25
    assert np.isnan(row["target__slope__ci_covers"])
    summary = aggregate_targets(pd.DataFrame([row]))
    assert summary["target__slope__accuracy_10pct"] == 1
    assert summary["target__slope__n_intervals"] == 0
    assert np.isnan(summary["target__slope__coverage_conditional"])


def test_failed_estimates_count_as_failures_not_conditional_success():
    rows = []
    for estimate in (0.6, np.nan):
        rows.append({"target__slope__" + k: v for k, v in target_metrics(0.6, estimate).items()})
    out = aggregate_targets(pd.DataFrame(rows))
    assert out["target__slope__n_failed"] == 1
    assert out["target__slope__accuracy_25pct"] == 0.5
    assert aggregate_targets(pd.DataFrame(rows) * np.nan) == {}


def test_joint_bootstrap_transform_preserves_parameter_dependence(monkeypatch):
    from twilight_zone_explorer import inference, trees

    rng = np.random.default_rng(9)
    tree = trees.make_tree(8, 0.0, 0.3, 0.3, rng)
    _, d = trees.true_pairwise_distances(tree)
    iu = np.triu_indices(8, 1)
    count = 0

    def fake_fit(*args, **kwargs):
        nonlocal count
        a = 0.2 + 0.01 * (count % 20)
        count += 1
        return dict(S_inf=a, k=0.6 / a), 1.0, True

    monkeypatch.setattr(inference, "_fit_one", fake_fit)
    result = inference.block_bootstrap_ci(
        tree,
        d[iu],
        d[iu],
        d[iu],
        *iu,
        "ou_saturating",
        B=20,
        target_blocks=4,
        ci_level=0.95,
        rng=rng,
        theta_hat=dict(S_inf=0.6, k=1.0),
    )
    draws = np.asarray(result["parameter_draws_block"])
    np.testing.assert_allclose(result["coupling_draws_block"], draws[:, 0] * draws[:, 1])
    np.testing.assert_allclose(result["coupling_ci"], [0.6, 0.6])
    assert result["ci"]["S_inf"][0] * result["ci"]["k"][0] < 0.5


def test_pipeline_persists_joint_draws_and_target_intervals(tmp_path):
    import json

    from twilight_zone_explorer.io import read_parquet, write_parquet
    from twilight_zone_explorer.pipeline import run_replicate

    from .conftest import make_cfg
    from .test_pipeline import CELL

    cfg = make_cfg()
    cfg.inference.bootstrap = 20
    rows = run_replicate(CELL, 0, cfg)
    path = write_parquet(pd.DataFrame(rows), tmp_path / "fits.parquet", cfg)
    frame, meta = read_parquet(path)
    row = frame[frame.fitted_form == "ou_saturating"].iloc[0]
    draws = json.loads(row.bootstrap_joint_draws)
    joint = np.asarray(draws["parameter_draws_block"])
    np.testing.assert_allclose(draws["coupling_draws_block"], joint[:, 0] * joint[:, 1])
    np.testing.assert_allclose(
        [row["target__slope__ci_lo"], row["target__slope__ci_hi"]],
        np.percentile(draws["coupling_draws_block"], [2.5, 97.5]),
    )
    assert meta["estimand_version"] == "estimands/v3-relative-eligibility"


def test_nonconverged_finite_fit_cannot_count_as_success_or_coverage():
    rows = [
        ou_metrics(dict(S_inf=0.6, k=1.0), dict(S_inf=0.6, k=1.0), {"coupling_ci": [0.5, 0.7]}, ok)
        for ok in [True, False]
    ]
    result = aggregate_targets(pd.DataFrame(rows))
    assert result["target__slope__accuracy_25pct"] == 0.5
    assert result["target__slope__n_failed"] == 1
    assert result["target__slope__n_intervals"] == 1
    assert result["target__slope__interval_availability"] == 0.5


def test_bootstrap_excludes_finite_nonconverged_refits(monkeypatch):
    from twilight_zone_explorer import inference, trees

    rng = np.random.default_rng(5)
    tree = trees.make_tree(8, 0.0, 0.3, 0.3, rng)
    _, D = trees.true_pairwise_distances(tree)
    iu = np.triu_indices(8, 1)
    calls = 0

    def fit(*args, **kwargs):
        nonlocal calls
        calls += 1
        ok = calls % 2 == 0
        return {"S_inf": 0.6, "k": 1.0 if ok else 40.0}, 1.0, ok

    monkeypatch.setattr(inference, "_fit_one", fit)
    out = inference.block_bootstrap_ci(
        tree,
        D[iu],
        D[iu],
        D[iu],
        *iu,
        "ou_saturating",
        B=20,
        target_blocks=4,
        ci_level=0.95,
        rng=rng,
        theta_hat={"S_inf": 0.6, "k": 1.0},
    )
    assert out["bootstrap_valid_block"] == 10
    assert out["bootstrap_valid_naive"] == 10
    np.testing.assert_allclose(out["coupling_ci"], [0.6, 0.6])

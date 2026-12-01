import numpy as np
import pandas as pd
import pytest

from twilight_zone_explorer.separate_group_recovery import (
    component_masks,
    diagnostics,
    family_draw_summary,
    fit_group,
)


def test_bridge_removal_and_singletons_partition_pairs():
    edges = np.array([[0, 1], [1, 2], [2, 3], [4, 5]])
    target = np.arange(6)
    full, _, _ = component_masks(edges, target, np.ones(6, bool), 6)
    assert [len(m) for m, _ in full] == [4, 2]
    assert sum(mask.sum() for _, mask in full) == 7
    present = np.array([True, False, True, True, True, True])
    parts, _, _ = component_masks(edges, target, present, 6)
    assert [m.tolist() for m, _ in parts] == [[0], [2, 3], [4, 5]]
    assert sum(mask.sum() for _, mask in parts) == 2
    assert np.max(np.sum([mask for _, mask in parts], axis=0)) == 1


def test_background_bridges_are_preserved():
    parts, _, _ = component_masks([[0, 3], [3, 1]], [0, 1, 2], [True, True, False], 4)
    assert parts[0][0].tolist() == [0, 1]
    assert parts[0][1].sum() == 1


def test_noiseless_group_fit_and_evaluation():
    d = np.geomspace(0.01, 20, 40)
    h = 2.0
    y = 0.6 * (-np.expm1(-np.log(2) * d / h))
    mask = np.arange(len(d)) < 30
    fitted = fit_group(d, y, mask, h)
    assert fitted["whole_success"] and fitted["initial_success"]
    out = diagnostics(d, d, y, mask, ~mask, h, fitted)
    assert out["between_outside_fraction"] == 1.0
    assert out["local_clean_rmse"] < 1e-6
    assert out["common_domain_rmse"] < 1e-6
    assert out["between_clean_rmse"] < 1e-6


def test_insufficient_groups_are_not_silently_dropped():
    d = np.array([1.0, 2.0, 3.0])
    mask = np.zeros(3, bool)
    fit = fit_group(d, d, mask, 1.0)
    assert fit["status"] == "insufficient_pairs" and not fit["whole_success"]
    stats = diagnostics(d, d, d, mask, ~mask, 1.0, fit)
    assert np.isnan(stats["local_clean_rmse"])
    assert stats["between_pairs"] == 3


def test_group_and_protein_weights_and_dispersion(monkeypatch):
    rows = []
    for rep, sizes, success in [(0, [5, 3], [True, False]), (1, [8], [True])]:
        for gid, (n, ok) in enumerate(zip(sizes, success, strict=True)):
            rows.append(
                dict(
                    cell=0,
                    replicate=rep,
                    size=8,
                    draw=0,
                    half_distance=1.0,
                    predictor="true",
                    group_id=gid,
                    n_proteins=n,
                    status="fitted",
                    initial_success=ok,
                    whole_success=ok,
                    initial_relative_error=0.0 if ok else 1.0,
                    amplitude_relative_error=0.0,
                    rate_relative_error=0.0 if ok else 1.0,
                    local_clean_rmse=0.0,
                    common_domain_rmse=0.0,
                    between_clean_rmse=np.nan,
                    between_outside_fraction=np.nan,
                )
            )
    result = family_draw_summary(pd.DataFrame(rows))
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from group_summary_parallel import summarize_frames

    checkpoints = [g.copy() for _, g in pd.DataFrame(rows).groupby("replicate", sort=False)]
    pd.testing.assert_frame_equal(summarize_frames(checkpoints, jobs=2), result, check_exact=True)
    with pytest.raises(ValueError, match="Duplicate family"):
        summarize_frames([checkpoints[0], checkpoints[0]], jobs=2)
    assert result.initial_group_success.tolist() == [0.5, 1.0]
    assert result.initial_protein_success.tolist() == [5 / 8, 1.0]
    assert result.initial_group_success.mean() == 0.75  # not 2/3 by pooling groups
    assert result.loc[0, "initial_log10_sd"] > 0
    assert np.isnan(result.loc[1, "initial_log10_sd"])
    with pytest.raises(ValueError, match="Duplicate"):
        family_draw_summary(pd.DataFrame(rows + rows[:1]))
    rows[0]["n_proteins"] = 4
    with pytest.raises(ValueError, match="partition"):
        family_draw_summary(pd.DataFrame(rows))

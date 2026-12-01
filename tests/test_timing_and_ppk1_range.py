"""Check equal family weighting, signed losses, pair completeness and range support."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "timing_range",
    Path(__file__).resolve().parents[1] / "scripts/summarize_timing_and_ppk1_range.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sampling_fixture():
    design = pd.DataFrame(dict(cell=[0, 1], beta=[-1.9, 10.0], mean_pw_distance=[1.0, 1.0]))
    rows = []
    for condition in design.to_dict("records"):
        for replicate in range(2):
            for h in module.HALF_DISTANCES:
                for size in module.SIZES:
                    for draw in [-1] if size == 32 else range(2):
                        # Family means at n=8: [0.5, 0.5, 1, 1]; at n=32: [0, 0, 1, 1].
                        initial = condition["cell"] == 1 or draw == 0
                        rows.append(
                            dict(
                                **condition,
                                replicate=replicate,
                                half_distance=h,
                                size=size,
                                draw=draw,
                                stage="sampled",
                                predictor="inferred",
                                initial_success=initial,
                                whole_success=not initial,
                            )
                        )
    raw = pd.DataFrame(rows)
    # Neither alternate predictors nor grouped fits belong in the estimand.
    excluded = pd.concat([raw.assign(predictor="true"), raw.assign(stage="grouped")])
    excluded[module.TARGETS] = False
    return pd.concat([raw, excluded], ignore_index=True), design


def test_family_weighting_and_signed_loss_match_hand_calculation():
    raw, design = sampling_fixture()
    summary, losses = module.timing_summary(raw, design, replicates=2, draws=2)
    assert summary.families.eq(4).all()
    assert summary.conditions.eq(2).all()
    assert len(summary) == 12 and len(losses) == 3
    np.testing.assert_allclose(summary.loc[summary["size"].eq(8), module.RECOVERY], [[75, 25]] * 3)
    np.testing.assert_allclose(summary.loc[summary["size"].eq(32), module.RECOVERY], [[50, 50]] * 3)
    np.testing.assert_allclose(losses.initial_rate_loss_pp, -25)
    np.testing.assert_allclose(losses.whole_curve_loss_pp, 25)


@pytest.mark.parametrize("change", ["missing_draw", "duplicate", "missing_family", "missing_flag"])
def test_sampling_rejects_changed_denominators(change):
    raw, design = sampling_fixture()
    if change == "missing_draw":
        raw = raw.drop(index=0)
    elif change == "duplicate":
        raw = pd.concat([raw, raw.iloc[:1]])
    elif change == "missing_family":
        raw = raw.loc[~(raw.cell.eq(0) & raw.replicate.eq(0))]
    else:
        raw["initial_success"] = raw.initial_success.astype(object)
        raw.loc[0, "initial_success"] = None
    with pytest.raises(ValueError):
        module.timing_summary(raw, design, replicates=2, draws=2)


def ppk_fixture():
    distances = pd.DataFrame(
        dict(
            protein_a=["a", "a", "a", "b", "b", "c"],
            protein_b=["b", "c", "d", "c", "d", "d"],
            distance=[0, 1, 2, 3, 4, 10],
        )
    )
    scores = distances[module.PAIR_KEYS].assign(
        symmetric_full_length_tm=[0.99, 0.54, 0.95, 0.94, 0.93, 0.92]
    )
    benchmark = pd.DataFrame(dict(distance=[0.1, 5, 9], score=[0.98, 0.93, 0.89]))
    return distances, scores, benchmark


def test_distance_quantile_pair_alignment_and_benchmark_interpolation():
    distances, scores, benchmark = ppk_fixture()
    result = module.distance_summary(
        distances, scores.iloc[::-1], benchmark, expected_proteins=4
    ).iloc[0]
    assert result.unique_pairs == 6
    assert result.distance_max == 10
    assert result.distance_p95 == 8.5
    assert result.observed_tm_min == 0.54
    assert result.observed_tm_min_distance == 1
    assert result.observed_tm_at_max_distance_min == 0.92
    assert result.benchmark_tm_at_p95 == pytest.approx(0.895)
    # Do not mislabel the last grid point as an estimate at the observed maximum.
    assert result.benchmark_last_distance == 9
    assert result.benchmark_last_distance < result.distance_max


@pytest.mark.parametrize(
    "change",
    ["missing_score", "missing_distance", "duplicate", "reverse", "invalid_tm", "unsupported_p95"],
)
def test_ppk_rejects_incomplete_pairs_and_extrapolation(change):
    distances, scores, benchmark = ppk_fixture()
    if change == "missing_score":
        scores = scores.iloc[1:]
    elif change == "missing_distance":
        distances = distances.iloc[1:]
    elif change == "duplicate":
        scores = pd.concat([scores, scores.iloc[:1]])
    elif change == "reverse":
        scores.loc[0, module.PAIR_KEYS] = ["b", "a"]
    elif change == "invalid_tm":
        scores.loc[0, "symmetric_full_length_tm"] = np.nan
    else:
        benchmark = benchmark.iloc[:-1]
    with pytest.raises(ValueError):
        module.distance_summary(distances, scores, benchmark, expected_proteins=4)

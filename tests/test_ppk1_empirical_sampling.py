"""Controls for pair completeness, protein nesting, and selective comparison loss."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    spec = importlib.util.spec_from_file_location(
        "ppk1_empirical", SCRIPTS / "ppk1_empirical_sampling.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
finally:
    sys.path.pop(0)


def fixture_data():
    ids = np.array([f"p{i:02}" for i in range(20)])
    a, b = np.triu_indices(len(ids), 1)
    distance = (b - a) / 20
    pairs = pd.DataFrame(
        dict(
            protein_a=ids[a],
            protein_b=ids[b],
            distance=distance,
            symmetric_full_length_tm=1 - 0.2 * distance,
        )
    )
    groups = pd.DataFrame(
        dict(accession=ids, identity_threshold=0.5, group=np.arange(len(ids)) // 5)
    )
    config = dict(
        seed=6,
        repeats=3,
        sample_sizes=[5, 10, 20],
        grid_points=30,
        bandwidth_fraction=0.3,
        minimum_local_points=3,
        early_interval_fractions=[0.05, 0.25],
        identity_thresholds=[0.5],
    )
    return pairs, groups, config


def test_group_representation_uses_fixed_denominator_and_counts_pairs():
    pairs, groups, config = fixture_data()
    groups["group"] = [0] * 17 + [1, 2, 3]
    pooled, _, orders, _ = module.analyze(pairs, groups, config)
    counts, _ = module.group_representation(groups, orders, config)
    full = counts[counts.draw.eq(-1)].iloc[0]
    assert full.total_groups == 4
    assert full.represented_group_fraction == 1
    assert full.pair_contributing_group_fraction == 0.25
    assert full.within_group_pairs == 17 * 16 / 2
    expected = pooled[pooled.arm.eq("within_groups_0.5")].set_index(["draw", "n_proteins"])
    actual = counts.set_index(["draw", "n_proteins"])
    np.testing.assert_array_equal(
        actual.loc[expected.index, "within_group_pairs"], expected.n_pairs
    )
    assert counts.pair_contributing_groups.le(counts.represented_groups).all()
    assert counts.total_groups.eq(4).all()
    for _, series in counts[counts.draw.ge(0)].groupby("draw"):
        assert series.represented_groups.is_monotonic_increasing
        assert series.pair_contributing_groups.is_monotonic_increasing
    orders.loc[0, "accession"] = orders.loc[1, "accession"]
    with pytest.raises(ValueError, match="every protein once"):
        module.group_representation(groups, orders, config)


def test_singleton_groups_are_represented_but_never_contribute_pairs():
    pairs, groups, config = fixture_data()
    groups["group"] = np.arange(len(groups))
    _, _, orders, _ = module.analyze(pairs, groups, config)
    counts, _ = module.group_representation(groups, orders, config)
    np.testing.assert_allclose(counts.represented_group_fraction, counts.n_proteins / len(groups))
    assert counts.pair_contributing_group_fraction.eq(0).all()
    assert counts.within_group_pairs.eq(0).all()


def test_full_recovery_nesting_and_linear_control():
    pairs, groups, config = fixture_data()
    draws, _, orders, _ = module.analyze(pairs, groups, config)
    full = draws[draws.n_proteins.eq(20) & draws.arm.eq("all_pairs")]
    assert full.supported_grid_fraction.eq(1).all()
    assert draws.supported_curve_rmse.dropna().max() < 1e-10
    assert draws.early_slope.notna().any()
    np.testing.assert_allclose(draws.early_slope.dropna(), -0.2, atol=1e-10)
    assert draws.early_slope_absolute_error.dropna().max() < 1e-10
    for n in [5, 10, 20]:
        assert (
            draws[draws.arm.eq("all_pairs") & draws.n_proteins.eq(n)]
            .n_pairs.eq(n * (n - 1) // 2)
            .all()
        )
    for _, order in orders.groupby("draw"):
        assert order.accession.nunique() == 20
        assert set(order.head(5).accession) < set(order.head(10).accession) < set(order.accession)


def test_grouping_can_lose_range_without_inventing_error():
    pairs, groups, config = fixture_data()
    draws, _, _, _ = module.analyze(pairs, groups, config)
    full_grouped = draws[draws.draw.eq(-1) & draws.arm.eq("within_groups_0.5")].iloc[0]
    assert full_grouped.n_pairs == 40
    assert 0 < full_grouped.supported_grid_fraction < 0.5
    assert full_grouped.supported_curve_rmse < 1e-10
    groups["group"] = np.arange(len(groups))
    draws, _, _, _ = module.analyze(pairs, groups, config)
    empty = draws[draws.arm.eq("within_groups_0.5")]
    assert empty.n_pairs.eq(0).all()
    assert empty.supported_grid_fraction.eq(0).all()
    assert empty.supported_curve_rmse.isna().all()
    assert empty.early_slope.isna().all()
    assert empty.early_slope_available.eq(0).all()
    assert empty.supported_distance_min.isna().all()
    assert empty.supported_distance_max.isna().all()


def test_incomplete_pair_matrix_is_rejected():
    pairs, groups, config = fixture_data()
    with pytest.raises(ValueError, match="complete canonical"):
        module.analyze(pairs.iloc[1:], groups, config)


def test_early_slope_requires_entire_fixed_interval():
    grid = np.linspace(0, 1, 21)
    baseline = 1 - 0.2 * grid
    mask = module.early_interval(grid, baseline, [0.1, 0.3])
    fitted = baseline.copy()
    fitted[np.flatnonzero(mask)[1]] = np.nan
    diagnostics = module.curve_diagnostics(grid, fitted, baseline, mask)
    assert np.isnan(diagnostics["early_slope"])
    assert diagnostics["early_slope_available"] == 0
    assert diagnostics["supported_curve_rmse"] == 0
    assert diagnostics["supported_grid_fraction"] == 20 / 21
    # Endpoints alone must not hide an unsupported interior grid point.
    assert diagnostics["supported_distance_min"] == 0
    assert diagnostics["supported_distance_max"] == 1


def test_slope_shift_and_distance_units():
    grid = np.linspace(0, 1, 21)
    baseline = 1 - 0.2 * grid
    fitted = 0.9 - 0.1 * grid
    mask = module.early_interval(grid, baseline, [0.1, 0.3])
    diagnostics = module.curve_diagnostics(grid, fitted, baseline, mask)
    assert diagnostics["early_slope"] == pytest.approx(-0.1)
    assert diagnostics["early_slope_signed_error"] == pytest.approx(0.1)
    assert diagnostics["early_slope_absolute_error"] == pytest.approx(0.1)
    # A slope has units, unlike an arbitrary visual angle.
    assert module.early_slope(2 * grid, fitted, mask) == pytest.approx(-0.05)


def test_availability_uses_all_draws_and_errors_only_measurable_draws():
    grid = np.linspace(0, 1, 21)
    baseline = 1 - 0.2 * grid
    mask = module.early_interval(grid, baseline, [0.1, 0.3])
    rows = [
        dict(
            arm="all_pairs", n_proteins=10, **module.curve_diagnostics(grid, fitted, baseline, mask)
        )
        for fitted in [baseline, 1 - 0.1 * grid, np.full_like(grid, np.nan)]
    ]
    summary = module.summarize(pd.DataFrame(rows)).set_index("metric")
    slope = summary.loc["early_slope"]
    assert slope.eligible_draws == 2
    assert slope.total_draws == 3
    assert slope.available_fraction == pytest.approx(2 / 3)
    assert summary.loc["early_slope_absolute_error", "median"] == pytest.approx(0.05)


def test_unsupported_benchmark_interval_is_rejected():
    grid = np.linspace(0, 1, 21)
    baseline = 1 - 0.2 * grid
    baseline[3] = np.nan
    with pytest.raises(ValueError, match="supported benchmark"):
        module.early_interval(grid, baseline, [0.1, 0.3])


def test_example_tail_flags_use_each_retained_pair_set():
    pairs, groups, config = fixture_data()
    config.update(
        display_tail_fraction=0.05,
        primary_identity_threshold=0.5,
        display_draw=0,
        example_sizes=[10],
    )
    orders = pd.DataFrame(dict(draw=0, rank=np.arange(20), accession=groups.accession))
    support = module.example_support(pairs, groups, orders, config)
    full = support[support.draw.eq(-1)].iloc[0]
    assert full.n_pairs == 190
    assert full.distance_q_high == pairs.distance.quantile(0.95)
    grouped = support[support.arm.eq("within_groups_0.5") & support.n_proteins.eq(10)].iloc[0]
    assert grouped.n_pairs == 20
    assert grouped.distance_q_high < full.distance_q_high
    # A group with no usable pairs has no invented tail boundary.
    groups["group"] = np.arange(20)
    empty = module.example_support(pairs, groups, orders, config)
    empty = empty[empty.arm.eq("within_groups_0.5")].iloc[0]
    assert empty.n_pairs == 0
    assert pd.isna(empty.distance_q_high)


def test_explorer_summarizes_all_repeats_and_uses_fixed_axes():
    from ppk1_curve_explorer import explorer_data

    pairs, groups, config = fixture_data()
    config.update(display_tail_fraction=0.05, primary_identity_threshold=0.5, display_draw=0)
    _, curves, orders, baseline = module.analyze(pairs, groups, config)
    support = module.example_support(pairs, groups, orders, config)
    payload = explorer_data(curves, baseline, support, config)
    rounded = baseline.copy()
    rounded["distance"] = rounded.distance.round(15)
    explorer_data(curves, rounded, support, config)
    assert payload["sizes"] == [5, 10, 20]
    assert payload["ylim"][1] == 1.0
    assert payload["full"]["pairs"] == 190
    for n in payload["sizes"]:
        for arm, key in [("all_pairs", "all"), ("within_groups_0.5", "grouped_0.5")]:
            expected = (
                curves[curves.arm.eq(arm) & curves.n_proteins.eq(n) & curves.draw.ge(0)]
                .groupby("distance")
                .score.median()
            )
            actual = payload["samples"][str(n)][key]["score"]
            np.testing.assert_allclose(np.array(actual, dtype=float), expected, equal_nan=True)
            finite = [x for x in actual if x is not None]
            assert min(finite) >= payload["ylim"][0]
            assert max(finite) <= payload["ylim"][1]
    broken = curves.copy()
    broken.loc[broken.draw.eq(0), "distance"] += 0.01
    with pytest.raises(ValueError, match="identical curve grid"):
        explorer_data(broken, baseline, support, config)


def test_explorer_spread_and_counts_exclude_unavailable_fits():
    from ppk1_curve_explorer import explorer_data

    pairs, groups, config = fixture_data()
    config.update(display_tail_fraction=0.05, primary_identity_threshold=0.5, display_draw=0)
    _, curves, orders, baseline = module.analyze(pairs, groups, config)
    support = module.example_support(pairs, groups, orders, config)
    chosen = curves.arm.eq("all_pairs") & curves.n_proteins.eq(5) & curves.draw.ge(0)
    for draw, score in enumerate([0.7, 0.8, 0.9]):
        curves.loc[chosen & curves.draw.eq(draw), "score"] = score
    grid = sorted(curves.distance.unique())
    curves.loc[chosen & curves.distance.eq(grid[0]), "score"] = np.nan
    curves.loc[chosen & curves.distance.eq(grid[1]) & curves.draw.gt(0), "score"] = np.nan
    curves.loc[chosen & curves.distance.eq(grid[2]) & curves.draw.eq(2), "score"] = np.nan
    payload = explorer_data(curves, baseline, support, config)
    result = payload["samples"]["5"]["all"]
    assert result["count"][:4] == [0, 1, 2, 3]
    assert result["score"][:2] == [None, 0.7]
    assert result["low"][:2] == [None, None]
    assert result["high"][:2] == [None, None]
    np.testing.assert_allclose(result["score"][2:4], [0.75, 0.8])
    np.testing.assert_allclose(result["low"][2:4], [0.705, 0.71])
    np.testing.assert_allclose(result["high"][2:4], [0.795, 0.89])
    assert payload["ylim"][0] <= 0.7
    assert payload["ylim"][1] >= 0.89
    with pytest.raises(ValueError, match="every configured sampling repeat"):
        explorer_data(curves[~curves.draw.eq(2)], baseline, support, config)


def test_explorer_thresholds_share_samples_and_handle_empty_grouped_curves():
    from ppk1_curve_explorer import explorer_data

    pairs, groups, config = fixture_data()
    config.update(display_tail_fraction=0.05, primary_identity_threshold=0.5, display_draw=0)
    old_draws, old_curves, old_orders, _ = module.analyze(pairs, groups, config)
    stricter = groups.copy()
    stricter["identity_threshold"] = 0.7
    stricter["group"] = np.arange(len(stricter))  # All singletons: no invented curve.
    groups = pd.concat([groups, stricter], ignore_index=True)
    config.update(identity_thresholds=[0.5, 0.7], explorer_identity_thresholds=[0.5, 0.7])
    draws, curves, orders, baseline = module.analyze(pairs, groups, config)
    pd.testing.assert_frame_equal(orders, old_orders)
    for old, new in [(old_draws, draws), (old_curves, curves)]:
        pd.testing.assert_frame_equal(
            new[~new.arm.eq("within_groups_0.7")].reset_index(drop=True), old
        )
    support = module.example_support(pairs, groups, orders, config)
    payload = explorer_data(curves, baseline, support, config)
    assert payload["thresholds"] == [0.5, 0.7]
    for sample in payload["samples"].values():
        assert set(sample) == {"all", "grouped_0.5", "grouped_0.7"}
        assert any(value is not None for value in sample["grouped_0.5"]["score"])
        assert sample["grouped_0.7"]["score"] == [None] * config["grid_points"]
        assert sample["grouped_0.7"]["low"] == [None] * config["grid_points"]
        assert sample["grouped_0.7"]["count"] == [0] * config["grid_points"]

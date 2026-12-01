import numpy as np
import pytest

from twilight_zone_explorer.grouping import identity_components, partition_scores, retention_budget


def test_transitive_links_and_inclusive_boundary():
    # AB and BC link; AC does not, yet all three co-cluster.
    groups = identity_components([0.3, 0.1, 0.3], 3, 0.3)
    assert len(set(groups)) == 1
    assert len(set(identity_components([0.3, 0.1, 0.3], 3, 0.31))) == 3
    with pytest.raises(ValueError):
        identity_components([0.5], 3, 0.3)


def test_perfect_split_and_fused_partitions():
    truth = ["a", "a", "b", "b"]
    perfect = partition_scores(truth, [0, 0, 1, 1], "a", 0)
    assert perfect["target_pair_retention"] == 1 and perfect["false_join_fraction"] == 0
    split = partition_scores(truth, [0, 1, 2, 3], "a", 0)
    assert split["target_pair_retention"] == 0 and np.isnan(split["false_join_fraction"])
    assert split["anchor_recall"] == 0.5
    fused = partition_scores(truth, [0, 0, 0, 0], "a", 0)
    assert fused["target_pair_retention"] == 1 and fused["false_join_fraction"] == 4 / 6
    assert fused["anchor_precision"] == 0.5
    missing = partition_scores(truth, [None, None, 1, 1], "a", 0)
    assert missing["target_pair_retention"] == 0 and np.isnan(missing["anchor_recall"])
    assert missing["target_fragment_count"] == 2


def test_budget_conserves_original_spread_not_within_group_variance():
    y = np.array([0.0, 1.0, 2.0])
    out = retention_budget(y, [True, False, False])
    assert out["V_all"] == np.var(y)
    assert out["V_retained"] == 1 / 3
    assert out["V_retained"] + out["V_lost"] == out["V_all"]
    assert out["retained_variance_share"] == 0.5
    for mask, share in [([True] * 3, 1), ([False] * 3, 0)]:
        assert retention_budget(y, mask)["retained_variance_share"] == share
    assert np.isnan(retention_budget([0.6] * 3, [True, False, False])["retained_variance_share"])

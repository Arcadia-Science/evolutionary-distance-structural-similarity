import numpy as np

from twilight_zone_explorer.sampling import deletion_partitions, matched_masks


def test_chain_leaf_and_common_survivors():
    original, deleted, eligible = deletion_partitions(5, [(0, 1), (1, 2), (2, 3), (3, 4)], range(5))
    assert eligible == [1, 2, 3]
    common, targeted, random = matched_masks(original, deleted, range(5), 2, 0)
    assert common.sum() == 3
    assert targeted.sum() == 2 and random.sum() == 0
    common, targeted, random = matched_masks(original, deleted, range(5), 2, 2)
    assert common.sum() == 6
    np.testing.assert_array_equal(targeted, random)


def test_clique_and_disconnected_groups():
    edges = list(zip(*np.triu_indices(4, 1), strict=True))
    assert deletion_partitions(4, edges, range(4))[2] == []
    original, deleted, eligible = deletion_partitions(6, [(0, 1), (1, 2), (3, 4)], range(6))
    assert eligible == [1]
    common, targeted, random = matched_masks(original, deleted, range(6), 1, 5)
    assert targeted.sum() == 1 and random.sum() == 0
    assert common.sum() == 6

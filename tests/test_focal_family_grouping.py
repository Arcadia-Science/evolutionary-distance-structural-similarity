import numpy as np

from twilight_zone_explorer.sampling_recovery import nested_masks
from twilight_zone_explorer.separate_group_recovery import component_masks


def test_focal_only_thinning_recomputes_groups_without_extra_vertices():
    # Protein 1 bridges proteins 0 and 2. All other family members are singletons.
    edges = np.array([[0, 1], [1, 2]])
    target = np.arange(32)
    order = np.array([0, 2, *range(3, 32), 1])
    masks = list(nested_masks(edges, target, order, n_vertices=32))
    assert [size for size, _, _ in masks] == [8, 16, 24, 32]
    assert [int(retained.sum()) for _, _, retained in masks] == [0, 0, 0, 3]
    present = np.ones(32, bool)
    present[1] = False
    components, groups, remaining = component_masks(edges, target, present, n_vertices=32)
    assert len(groups) == 32
    assert remaining.size == 0
    assert len(components) == 31
    assert sum(mask.sum() for _, mask in components) == 0

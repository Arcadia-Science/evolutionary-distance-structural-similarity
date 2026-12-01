"""Fixed-link removal: separate deleted comparisons from lost survivor connections."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def partition(n, edges, removed=None):
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    if n < 1 or np.any(edges < 0) or np.any(edges >= n):
        raise ValueError("Invalid graph vertices")
    if removed is not None:
        if not 0 <= removed < n:
            raise ValueError("Invalid removed vertex")
        edges = edges[np.all(edges != removed, axis=1)]
    graph = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False, return_labels=True)[1]


def deletion_partitions(n, edges, target):
    """Return partitions and graph-only articulation eligibility for target vertices."""
    target = np.asarray(target, dtype=int)
    if len(set(target)) != len(target) or np.any(target < 0) or np.any(target >= n):
        raise ValueError("Invalid target vertices")
    original = partition(n, edges)
    deleted, eligible = {}, []
    for vertex in target:
        groups = partition(n, edges, int(vertex))
        deleted[int(vertex)] = groups
        survivors = np.flatnonzero((original == original[vertex]) & (np.arange(n) != vertex))
        if len(set(groups[survivors])) > 1:
            eligible.append(int(vertex))
    return original, deleted, eligible


def matched_masks(original, deleted, target, targeted, random):
    target = np.asarray(target, dtype=int)
    i, j = np.triu_indices(len(target), 1)
    common = ~np.isin(target[i], [targeted, random]) & ~np.isin(target[j], [targeted, random])
    before = original[target[i]] == original[target[j]]
    target_after = deleted[targeted][target[i]] == deleted[targeted][target[j]]
    random_after = deleted[random][target[i]] == deleted[random][target[j]]
    if np.any(target_after[common] & ~before[common]) or np.any(
        random_after[common] & ~before[common]
    ):
        raise ValueError("Deletion cannot create new connections")
    return common, before & ~target_after & common, before & ~random_after & common

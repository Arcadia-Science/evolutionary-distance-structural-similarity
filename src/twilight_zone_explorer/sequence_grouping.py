"""Sequence-search interface: no evolutionary or structural truth enters grouping."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SEARCH_FLAGS = [
    "--threads",
    "1",
    "-s",
    "7.5",
    "--max-seqs",
    "1000",
    "-e",
    "0.001",
    "--min-seq-id",
    "0.3",
    "-c",
    "0.8",
    "--cov-mode",
    "0",
    "--alignment-mode",
    "3",
    "--format-output",
    "query,target,fident,qcov,tcov",
]


def search_components(ids, hit_text):
    """Union of qualifying directed hits; absent hits remain separate singletons.

    Recheck rounded output against the declared identity and both-coverage cutoffs.
    A missing hit is never treated as a zero identity measurement.
    """
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Require unique nonempty input identifiers")
    index = {label: i for i, label in enumerate(ids)}
    edges = set()
    for line in hit_text.splitlines():
        row = line.split("\t")
        if len(row) != 5 or row[0] not in index or row[1] not in index:
            raise ValueError("Malformed search output or unknown identifier")
        identity, qc, tc = map(float, row[2:])
        if not all(np.isfinite(x) and 0 <= x <= 1 for x in (identity, qc, tc)):
            raise ValueError("Identity and coverage must be finite fractions")
        a, b = index[row[0]], index[row[1]]
        if a != b and identity >= 0.3 and min(qc, tc) >= 0.8:
            edges.add(tuple(sorted((a, b))))
    ordered = sorted(edges)
    rows = [e[0] for e in ordered]
    cols = [e[1] for e in ordered]
    graph = csr_matrix((np.ones(len(ordered)), (rows, cols)), shape=(len(ids), len(ids)))
    groups = connected_components(graph, directed=False, return_labels=True)[1]
    return groups, ordered

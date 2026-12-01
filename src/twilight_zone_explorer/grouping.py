"""Sequence-only grouping and truth-based diversity accounting, kept separate."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

VERSION = "grouping-baseline/v1"


def identity_components(q, n, threshold):
    """Connected components from all known-alignment identities; inclusive edge cutoff."""
    q = np.asarray(q, dtype=float)
    if n < 1 or q.shape != (n * (n - 1) // 2,) or not np.isfinite(q).all():
        raise ValueError("Require all finite upper-triangle identities in canonical order")
    if np.any((q < 0) | (q > 1)) or not 0 <= threshold <= 1:
        raise ValueError("Identity and threshold must lie in [0,1]")
    i, j = np.triu_indices(n, 1)
    edges = q >= threshold
    graph = csr_matrix((np.ones(edges.sum()), (i[edges], j[edges])), shape=(n, n))
    return connected_components(graph, directed=False, return_labels=True)[1]


def partition_scores(truth, groups, target, anchor=None):
    """Pair scores over an input collection and anchor recall for one target family.

    None assignments become separate singletons. An absent anchor has unavailable
    precision/recall; no output fragment is chosen using truth.
    """
    truth, groups = list(truth), list(groups)
    if not truth or len(truth) != len(groups):
        raise ValueError("Require aligned nonempty truth and assignment vectors")
    assigned = [("singleton", i) if g is None else ("group", g) for i, g in enumerate(groups)]
    i, j = np.triu_indices(len(truth), 1)
    same = np.array([assigned[a] == assigned[b] for a, b in zip(i, j, strict=True)])
    correct = np.array([truth[a] == truth[b] for a, b in zip(i, j, strict=True)])
    target_mask = np.array([t == target for t in truth])
    if not target_mask.any():
        raise ValueError("Target must be present in the input")
    tp = target_mask[i] & target_mask[j]
    joins = int(same.sum())
    out = dict(
        predicted_joined_pairs=joins,
        false_joined_pairs=int((same & ~correct).sum()),
        false_join_fraction=float((same & ~correct).sum() / joins) if joins else np.nan,
        target_pair_retention=float(same[tp].mean()) if tp.any() else np.nan,
        target_fragment_count=len({assigned[k] for k in np.flatnonzero(target_mask)}),
        anchor_recall=np.nan,
        anchor_precision=np.nan,
    )
    if anchor is not None:
        if not 0 <= anchor < len(truth) or not target_mask[anchor]:
            raise ValueError("Anchor must index a target member")
        if groups[anchor] is not None:
            selected = np.array([g == assigned[anchor] for g in assigned])
            out["anchor_recall"] = float((selected & target_mask).sum() / target_mask.sum())
            out["anchor_precision"] = float((selected & target_mask).sum() / selected.sum())
    return out


def retention_budget(response, retained):
    response, retained = np.asarray(response, dtype=float), np.asarray(retained, dtype=bool)
    if (
        response.ndim != 1
        or not response.size
        or response.shape != retained.shape
        or not np.isfinite(response).all()
    ):
        raise ValueError("Require aligned nonempty finite responses and retention mask")
    # Preserve exactly zero variance for constant floating-point responses.
    shifted = response - response[0]
    square = (shifted - shifted.mean()) ** 2
    total = float(square.mean())
    kept = float(np.mean(square * retained))
    return dict(
        V_all=total,
        V_retained=kept,
        V_lost=float(np.mean(square * ~retained)),
        retained_variance_share=kept / total if total > 0 else np.nan,
        pair_retention=float(retained.mean()),
        mean_separation_all=float(response.mean()),
        mean_separation_retained=float(response[retained].mean()) if retained.any() else np.nan,
        mean_separation_excluded=float(response[~retained].mean()) if (~retained).any() else np.nan,
    )

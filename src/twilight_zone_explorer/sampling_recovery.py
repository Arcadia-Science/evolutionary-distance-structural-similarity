"""Paired fitting after sampling and fixed-link grouping of known target families."""

import numpy as np

from .inference import fit_ou_profile
from .relationships import PARAM_BOUNDS
from .sampling import partition

HALF_DISTANCES = (0.1, 3.981071705534973, 100.0)
SIZES = (8, 16, 24, 32)


def nested_masks(edges, target, order, sizes=SIZES, n_vertices=320):
    """Yield sampled and within-component pair masks in target tip order."""
    target, order = np.asarray(target, dtype=int), np.asarray(order, dtype=int)
    n = len(target)
    if len(np.unique(target)) != n or sorted(order.tolist()) != list(range(n)):
        raise ValueError("Require unique target vertices and a complete tip permutation")
    if any(size < 1 or size > n for size in sizes) or list(sizes) != sorted(set(sizes)):
        raise ValueError("Require distinct increasing sample sizes within family size")
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    original = partition(n_vertices, edges)
    i, j = np.triu_indices(n, 1)
    before = original[target[i]] == original[target[j]]
    previous = np.zeros(len(i), dtype=bool)
    for size in sizes:
        present = np.zeros(n, dtype=bool)
        present[order[:size]] = True
        sampled = present[i] & present[j]
        keep = np.ones(n_vertices, dtype=bool)
        keep[target[~present]] = False
        groups = partition(n_vertices, edges[keep[edges].all(axis=1)])
        retained = sampled & (groups[target[i]] == groups[target[j]])
        if np.any(retained & ~before) or np.any(previous & ~retained):
            raise AssertionError("Fixed-link thinning cannot create connections")
        previous = retained
        yield size, sampled, retained


def fit_selected(x, y, mask, half_distance):
    """Score one subset without dropping unsuccessful fits from the denominator."""
    x, y, mask = np.asarray(x), np.asarray(y), np.asarray(mask, dtype=bool)
    if x.ndim != 1 or y.shape != x.shape or mask.shape != x.shape:
        raise ValueError("Require aligned predictor, response and mask vectors")
    xp, yp = x[mask], y[mask]
    if not np.isfinite(xp).all() or not np.isfinite(yp).all() or np.any(xp < 0):
        raise ValueError("Selected observations must be finite and distances nonnegative")
    result = dict(
        n_pairs=int(mask.sum()),
        status="insufficient_pairs",
        converged=False,
        amplitude=np.nan,
        rate=np.nan,
        sse=np.nan,
        at_bound=False,
        initial_success=False,
        whole_success=False,
        initial_relative_error=np.nan,
        amplitude_relative_error=np.nan,
        rate_relative_error=np.nan,
    )
    if len(xp) < 3:
        return result
    if np.unique(xp[xp > 0]).size < 2:
        result["status"] = "insufficient_distance_variation"
        return result
    params, sse, converged = fit_ou_profile(xp, yp)
    a, k = params["S_inf"], params["k"]
    valid = bool(converged and np.isfinite([a, k, sse]).all())
    truth_a, truth_k = 0.6, np.log(2) / half_distance
    ae, ke, ce = a / truth_a - 1, k / truth_k - 1, a * k / (truth_a * truth_k) - 1
    lower, upper = PARAM_BOUNDS["ou_saturating"]
    bound = bool(
        np.any(np.isclose([a, k], lower, rtol=1e-6, atol=1e-12))
        or np.any(np.isclose([a, k], upper, rtol=1e-6, atol=1e-12))
    )
    result.update(
        status="fitted" if valid else "numerical_failure",
        converged=valid,
        amplitude=a,
        rate=k,
        sse=sse,
        at_bound=bound,
        initial_success=bool(valid and abs(ce) <= 0.25),
        whole_success=bool(valid and abs(ae) <= 0.25 and abs(ke) <= 0.25),
        initial_relative_error=ce,
        amplitude_relative_error=ae,
        rate_relative_error=ke,
    )
    return result

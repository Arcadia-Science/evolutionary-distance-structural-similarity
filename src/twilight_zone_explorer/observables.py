"""What the analyst can measure (spec §6.3).

The primary fitting observable is ``H_obs = 1 - q`` (spec §6.6a), which is always finite.
Distance estimates are needed *inside* the d-native forms and for the
naive-versus-corrected study, and they are the things that blow up at saturation.
"""

from typing import NamedTuple

import numpy as np

# Identity at which the Kimura correction's argument reaches zero: solving
# p + 0.2 p^2 = 1 gives p* = 0.854102, so q* = 0.145898.
KIMURA_Q_FLOOR = 1.0 - (-1.0 + np.sqrt(1.8)) / 0.4


class DistanceEstimate(NamedTuple):
    d_hat: np.ndarray
    saturated: np.ndarray
    saturated_frac: float
    ceiling: float


def pairwise_identity(seqs: dict[str, str], labels: tuple[str, ...] | list[str]) -> np.ndarray:
    """``q[i,j]`` = fraction of identical positions. Symmetric, unit diagonal."""
    arr = np.array([np.frombuffer(seqs[str(lab)].encode(), dtype="S1") for lab in labels])
    n = arr.shape[0]
    q = np.eye(n)
    for i in range(n - 1):
        same = (arr[i + 1 :] == arr[i]).mean(axis=1)
        q[i, i + 1 :] = same
        q[i + 1 :, i] = same
    return q


def kimura_protein_distance(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``d = -ln(1 - p - 0.2 p^2)``, ``p = 1 - q`` (Kimura 1983).

    Deliberately approximate. Kept only as the naive comparator for the
    naive-versus-corrected horizon: it stacks approximation error on top of sampling
    error, so it is never the primary estimator.
    """
    p = 1.0 - np.asarray(q, dtype=float)
    arg = 1.0 - p - 0.2 * p**2
    saturated = arg <= 0.0
    out = np.full(arg.shape, np.inf)
    np.log(arg, out=out, where=~saturated)
    np.negative(out, out=out, where=~saturated)
    out[saturated] = np.inf
    return out, saturated


def estimate_distance(q: np.ndarray, cfg) -> DistanceEstimate:
    """Dispatch on ``cfg.inference.distance_estimator``.

    Every estimator returns ``inf`` plus a mask past its own floor rather than clipping
    silently -- the overflow *is* the saturation signal, and the policy for handling it is
    applied separately and recorded.
    """
    sub_cfg = cfg.substitution
    matrix = sub_cfg.matrix
    alpha = cfg._alpha if hasattr(cfg, "_alpha") else sub_cfg.gamma_alpha[0]
    p_inv = cfg._p_inv if hasattr(cfg, "_p_inv") else sub_cfg.p_inv[0]
    est = cfg.inference.distance_estimator

    from .inference import h_space_predictors

    _, d_hat, saturated, ceiling = h_space_predictors(
        np.asarray(q, dtype=float),
        matrix=matrix,
        alpha=alpha,
        p_inv=p_inv,
        h_max_epsilon=cfg.inference.h_max_epsilon,
        distance_estimator=est,
    )
    d_hat = apply_saturation_policy(d_hat, saturated, cfg.inference.saturation_policy, ceiling)
    iu = np.triu_indices(d_hat.shape[0], 1) if d_hat.ndim == 2 else (slice(None),)
    return DistanceEstimate(
        d_hat=d_hat,
        saturated=saturated,
        saturated_frac=float(np.asarray(saturated)[iu].mean()),
        ceiling=ceiling,
    )


def h_to_distance_ceiling(cfg, matrix: str, alpha: float, p_inv: float) -> float:
    """The finite distance that the clamped ``H_max`` maps to.

    This is the censoring ceiling, and it is a *modelling choice*, not a constant: d_hat
    diverges continuously as ``q -> q_floor`` (for Kimura, 12.85 at q = 0.14590 but 8.90
    at q = 0.146), so the value depends entirely on ``h_max_epsilon``. Hence it lives in
    config and is recorded in every fit row.
    """
    from .inference import h_space_predictors

    return h_space_predictors(
        np.array([1.0]),
        matrix=matrix,
        alpha=alpha,
        p_inv=p_inv,
        h_max_epsilon=cfg.inference.h_max_epsilon,
        distance_estimator=cfg.inference.distance_estimator,
    )[3]


def apply_saturation_policy(
    d_hat: np.ndarray, saturated: np.ndarray, policy: str, ceiling: float
) -> np.ndarray:
    """Resolve infinite distance estimates.

    ``censor`` (default) caps at ``ceiling``. This is what a real analyst does, and
    crucially it *preserves* the many-to-one smear that constitutes the outer horizon.

    ``drop`` is available as a sensitivity only, and is a trap if used as the default:
    dropping saturated pairs removes exactly the pairs whose x-noise exploded, so the
    recovered slope goes flat across a 200x depth range and no horizon appears at all.
    The missingness is also informative *about the response* -- a pair is dropped iff its
    true distance is large, hence iff its structural divergence is large -- so it is
    selection on the outcome, not just on the predictor.
    """
    out = np.array(d_hat, dtype=float, copy=True)
    if policy == "censor":
        out[saturated] = ceiling
        np.clip(out, 0.0, ceiling, out=out)
    elif policy == "drop":
        out[saturated] = np.nan  # downstream masks NaN out of the common pair set
    else:  # pragma: no cover
        raise ValueError(f"unknown saturation policy {policy!r}")
    return out

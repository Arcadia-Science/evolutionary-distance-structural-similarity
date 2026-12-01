"""Distance-distribution summaries: the transfer coordinates (spec §6.8, approach doc §5).

Bands are defined on **reliability**, not on raw identity. The identity floor is
``p_inv + (1 - p_inv) * sum(pi^2)``, so an absolute "midnight zone" at ``q < 0.10`` is
unreachable for any ``p_inv > 0.043``, and at ``p_inv = 0.2`` the floor (0.2476) sits
*inside* the conventional twilight band -- so ``midnight_frac`` would be identically zero
and ``twilight_frac`` would tend to 1 exactly where the sweep gets interesting. Reliability
is comparable across ``p_inv`` and ``alpha`` because it is derived from the model curve.

``twilight_frac`` / ``midnight_frac`` are retained as secondary columns, but defined on
*floor-relative* identity ``(q - q_floor) / (1 - q_floor)`` for the same reason.
"""

import numpy as np
from scipy.stats import skew

from . import substitution
from .relationships import distance_reliability

BAND_VERSION = "floor-relative-identity/v1"


def distance_summaries(
    D_true: np.ndarray,
    q_obs: np.ndarray,
    *,
    seq_length: int,
    matrix: str = "WAG",
    alpha: float = 1.0,
    p_inv: float = 0.0,
    reliability_cuts: tuple[float, ...] = (0.5, 0.1),
    twilight_rel_identity: tuple[float, float] = (0.10, 0.30),
    midnight_rel_identity: float = 0.10,
) -> dict[str, float]:
    """Dataset-level distance summaries.

    ``seq_length`` is REQUIRED and is the *actual* simulated length. An earlier version
    omitted it, so ``distance_reliability`` fell back to its 300-residue reference length
    whatever the simulation used. That was invisible while every run used 300 and would have
    silently corrupted any run varying length. The reference length stays available in
    :func:`relationships.distance_reliability` for phi_recoverable, which is deliberately a
    property of the relationship rather than of a dataset -- these are different quantities
    and must not share a code path by accident.
    """
    n = D_true.shape[0]
    iu = np.triu_indices(n, 1)
    d = D_true[iu]
    q = np.asarray(q_obs)[iu]

    rel = distance_reliability(d, matrix, alpha, p_inv, L_ref=seq_length)
    floor = substitution.q_floor(matrix, p_inv)
    q_rel = np.clip((q - floor) / (1.0 - floor), 0.0, 1.0)

    out: dict[str, float] = {
        "dist_mean": float(d.mean()),
        "dist_cv": float(d.std() / d.mean()) if d.mean() > 0 else float("nan"),
        # skew is undefined for a degenerate distribution (a strict clock on a balanced
        # tree gives near-identical distances) and scipy warns about the cancellation.
        "dist_skew": float(skew(d)) if d.std() > 1e-12 else float("nan"),
        "mean_reliability": float(rel.mean()),
        "twilight_frac": float(
            ((q_rel >= twilight_rel_identity[0]) & (q_rel < twilight_rel_identity[1])).mean()
        ),
        "midnight_frac": float((q_rel < midnight_rel_identity).mean()),
    }
    # Deprecated aliases above retain their historical floor-relative meaning.
    for band in ("twilight", "midnight"):
        out[f"floor_relative_identity__{band}_frac"] = out[f"{band}_frac"]
    for cut in reliability_cuts:
        out[f"frac_rel_below_{cut}"] = float((rel < cut).mean())
    out["seq_length_actual"] = float(seq_length)
    return out

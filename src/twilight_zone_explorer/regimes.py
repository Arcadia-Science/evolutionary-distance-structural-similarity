"""Information regimes: how well can distance be estimated, and where does that fail?

Zones are defined **only** from the ability to estimate sequence-based evolutionary
distance at a declared resolution -- never from structural outcomes. Fixing the definition
before looking at structural recovery is what stops the explanation becoming circular
(FORWARD-PLAN §1).

For true distance ``d``, the estimate is a deterministic decreasing function of the match
count ``K``, and ``K ~ Binomial(L, q(d))`` under independent sites. So

    r(d) = P(|d_hat - d| <= delta_abs + delta_rel * d)

is an **exact** binomial probability over the acceptable match counts -- no simulation.
That also means the ``K -> d_hat`` table depends only on the model and the length, not on
``d``, so it must be cached: recomputing it inside a loop is what made a first attempt at
this take minutes instead of milliseconds.

Two things to hold onto:

* An unresolved estimate (identity at or below the model floor) counts as **failure**. It is
  never rescued by clamping. This differs deliberately from the fitting path, which does
  clamp -- both decisions are recorded rather than reconciled.
* ``r(d)`` is **not monotone**: finite ``L`` makes the match count a small integer, so the
  acceptance set moves in steps. Nothing here smooths that away; :func:`zone_boundaries`
  reports every crossing instead of pretending there is one.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.stats import binom

from . import substitution

BAND_SPEC_VERSION = "r-of-d/v1"

# The table maps match counts to distances with no clamping; unresolved stays infinite.
INVERSION_POLICY = "unresolved-is-failure/v1"

DAYLIGHT, TWILIGHT, MIDNIGHT = "daylight", "twilight", "midnight"
ZONES = (DAYLIGHT, TWILIGHT, MIDNIGHT)


@dataclass(frozen=True)
class ToleranceSpec:
    """A declared analytical resolution. Not a biological constant.

    ``delta_rel`` has no default on purpose. The plan requires the resolution scenario to be
    stated in configuration, and 0.05 and 0.25 are both primary scenarios -- picking one as
    a silent default was an earlier mistake, made worse by having chosen it because its
    boundaries happened to fit the grid in use.
    """

    delta_rel: float
    delta_abs: float = 0.1
    daylight_min_r: float = 0.8
    midnight_max_r: float = 0.2
    label: str = ""

    def __post_init__(self) -> None:
        if not np.all(
            np.isfinite([self.delta_rel, self.delta_abs, self.daylight_min_r, self.midnight_max_r])
        ):
            raise ValueError("tolerances and thresholds must be finite")
        if self.delta_rel < 0 or self.delta_abs < 0:
            raise ValueError("tolerances must be non-negative")
        if not 0.0 < self.midnight_max_r <= self.daylight_min_r < 1.0:
            raise ValueError(
                "need 0 < midnight_max_r <= daylight_min_r < 1; got "
                f"{self.midnight_max_r} and {self.daylight_min_r}"
            )
        if self.delta_abs == 0 and self.delta_rel == 0:
            raise ValueError("a zero-width tolerance can never be met")

    def tolerance_at(self, d):
        return self.delta_abs + self.delta_rel * np.asarray(d, dtype=float)

    def named(self) -> "ToleranceSpec":
        if self.label:
            return self
        return replace(self, label=f"abs{self.delta_abs:g}_rel{self.delta_rel:g}")

    def provenance(self) -> dict[str, str]:
        return {
            "band_spec_version": BAND_SPEC_VERSION,
            "inversion_policy": INVERSION_POLICY,
            "tolerance_label": self.named().label,
            "delta_abs": f"{self.delta_abs:g}",
            "delta_rel": f"{self.delta_rel:g}",
            "daylight_min_r": f"{self.daylight_min_r:g}",
            "midnight_max_r": f"{self.midnight_max_r:g}",
        }


# Both primary resolution scenarios, plus the absolute-only sensitivity arm.
SCENARIO_FINE = ToleranceSpec(delta_rel=0.05, label="fine_5pct")
SCENARIO_COARSE = ToleranceSpec(delta_rel=0.25, label="coarse_25pct")
SCENARIO_ABSOLUTE = ToleranceSpec(delta_rel=0.0, label="absolute_only")
PRIMARY_SCENARIOS = (SCENARIO_FINE, SCENARIO_COARSE)
ALL_SCENARIOS = (SCENARIO_FINE, SCENARIO_COARSE, SCENARIO_ABSOLUTE)


@lru_cache(maxsize=64)
def dhat_table(
    L: int,
    matrix: str = "WAG",
    alpha: float = 1.0,
    p_inv: float = 0.0,
    model_version: str = substitution.MODEL_VERSION,
    inversion_policy: str = INVERSION_POLICY,
) -> np.ndarray:
    """``K -> d_hat`` for every match count ``K`` in ``0..L``. ``inf`` where unresolved.

    ``model_version`` and ``inversion_policy`` are part of the cache key so that a change
    to either cannot silently reuse a stale table.
    """
    if L < 1:
        raise ValueError(f"sequence length must be >= 1; got {L}")
    if inversion_policy != INVERSION_POLICY:
        raise ValueError(f"unknown inversion policy {inversion_policy!r}")
    q_hat = np.arange(L + 1, dtype=float) / L
    out = np.full(L + 1, np.inf)
    floor = substitution.q_floor(matrix, p_inv)
    resolvable = q_hat > floor
    if resolvable.any():
        d, _ = substitution.distance_from_identity(q_hat[resolvable], matrix, alpha, p_inv)
        out[resolvable] = d
    out.setflags(write=False)
    return out


def r_of_d(
    d, L: int, tol: ToleranceSpec, matrix: str = "WAG", alpha: float = 1.0, p_inv: float = 0.0
) -> np.ndarray:
    """Exact probability that the distance estimate lands inside the declared tolerance."""
    d_arr = np.asarray(d, dtype=float)
    if np.any(~np.isfinite(d_arr)) or np.any(d_arr < 0):
        raise ValueError("distance must be finite and non-negative")
    flat = d_arr.ravel()
    table = dhat_table(L, matrix, alpha, p_inv)
    # Reversed lookup increases from d_hat=0 to infinity. An acceptable distance
    # interval therefore maps to a contiguous interval of integer match counts.
    width = tol.tolerance_at(flat)
    first = np.searchsorted(table[::-1], flat - width, side="left")
    stop = np.searchsorted(table[::-1], flat + width, side="right")
    low_k, high_k = L - stop + 1, L - first
    q = substitution.expected_identity(flat, matrix, alpha, p_inv)
    # Use survival probabilities in the upper tail to avoid subtracting two CDFs
    # both rounded to 1. No inversion is repeated for the evaluation distances.
    cdf = binom.cdf(high_k, L, q) - binom.cdf(low_k - 1, L, q)
    sf = binom.sf(low_k - 1, L, q) - binom.sf(high_k, L, q)
    out = np.where(low_k > L * q, sf, cdf)
    out = np.where(first < stop, out, 0.0)
    return np.clip(out, 0.0, 1.0).reshape(d_arr.shape)


def dhat_error_summary(
    d, L: int, tol: ToleranceSpec, matrix: str = "WAG", alpha: float = 1.0, p_inv: float = 0.0
) -> dict:
    """Decompose the estimator's behaviour at one distance.

    ``r(d)`` is the decision metric. This separates how often the estimate is
    unresolved, how often it lands inside the tolerance, and how often it misses low versus
    high, plus conditional moments over the resolvable outcomes only.

    Conditional summaries are explicitly labelled: they exclude unresolved outcomes, so
    they describe the estimate *given that one exists*.
    """
    dv = float(d)
    if not np.isfinite(dv) or dv < 0:
        raise ValueError("distance must be finite and non-negative")
    table = dhat_table(L, matrix, alpha, p_inv)
    counts = np.arange(L + 1)
    q = float(substitution.expected_identity(dv, matrix, alpha, p_inv))
    w = binom.pmf(counts, L, q)
    finite = np.isfinite(table)
    tolerance = float(tol.tolerance_at(dv))

    p_unresolved = float(w[~finite].sum())
    inside = finite & (np.abs(table - dv) <= tolerance)
    under = finite & (table < dv - tolerance)
    over = finite & (table > dv + tolerance)

    out = {
        "d": dv,
        "seq_length": int(L),
        "tolerance": tolerance,
        "p_unresolved": p_unresolved,
        "p_success": float(w[inside].sum()),
        "p_under_tol": float(w[under].sum()),
        "p_over_tol": float(w[over].sum()),
    }
    mass = float(w[finite].sum())
    if mass <= 0.0:
        out.update(
            conditional_mean=float("nan"),
            conditional_bias=float("nan"),
            conditional_sd=float("nan"),
            conditional_q10=float("nan"),
            conditional_median=float("nan"),
            conditional_q90=float("nan"),
            conditional_mass=0.0,
        )
        return out
    ww = w[finite] / mass
    vals = table[finite]
    order = np.argsort(vals)
    cdf = np.cumsum(ww[order])
    mean = float((vals * ww).sum())
    out.update(
        conditional_mean=mean,
        conditional_bias=mean - dv,
        conditional_sd=float(np.sqrt((ww * (vals - mean) ** 2).sum())),
        conditional_q10=float(vals[order][np.searchsorted(cdf, 0.10)]),
        conditional_median=float(vals[order][np.searchsorted(cdf, 0.50)]),
        conditional_q90=float(vals[order][min(np.searchsorted(cdf, 0.90), vals.size - 1)]),
        conditional_mass=mass,
    )
    return out


def assign_zones(
    d, L: int, tol: ToleranceSpec, matrix: str = "WAG", alpha: float = 1.0, p_inv: float = 0.0
) -> np.ndarray:
    """Zone label per pair, from ``r`` evaluated at that pair's own true distance.

    Pointwise, not by comparing against a boundary distance: ``r`` is not monotone, so a
    boundary would misclassify pairs in the step region.
    """
    r = np.atleast_1d(r_of_d(d, L, tol, matrix, alpha, p_inv))
    out = zones_from_recovery(r, tol)
    return out.reshape(np.shape(d)) if np.ndim(d) else out


def zones_from_recovery(r, tol: ToleranceSpec) -> np.ndarray:
    """Shared pointwise classification, also usable with already computed recovery."""
    r = np.asarray(r, dtype=float)
    if np.any(~np.isfinite(r)) or np.any((r < 0) | (r > 1)):
        raise ValueError("recovery probabilities must be finite and in [0, 1]")
    out = np.full(r.shape, MIDNIGHT, dtype=object)
    out[r >= tol.midnight_max_r] = TWILIGHT
    out[r >= tol.daylight_min_r] = DAYLIGHT
    return out


def pair_distance_error_moments(
    d, L: int, matrix: str = "WAG", alpha: float = 1.0, p_inv: float = 0.0
) -> dict:
    """Uniformly sample a family pair, then a match count under its binomial law.

    Condition on the resulting estimate being finite. Pair contributions to these
    conditional moments are weighted by their finite-estimate probabilities, not
    equally weighted averages of per-pair conditional means or standard deviations.
    Error SD measures spread of (estimate - that pair's truth); estimate SD also
    includes real between-pair distance variation. Unresolved outcomes have no
    finite error moments and their unconditional probability is reported separately.
    """
    distances = np.asarray(d, dtype=float).ravel()
    if not distances.size or np.any(~np.isfinite(distances)) or np.any(distances < 0):
        raise ValueError("distances must be nonempty, finite and non-negative")
    table = dhat_table(L, matrix, alpha, p_inv)
    finite = np.isfinite(table)
    counts, values = np.flatnonzero(finite), table[finite]
    count_weights = np.zeros(values.size)
    mass = estimate = truth = error2 = estimate2 = 0.0
    for start in range(0, distances.size, 512):
        x = distances[start : start + 512]
        q = substitution.expected_identity(x, matrix, alpha, p_inv)
        weights = binom.pmf(counts[None, :], L, q[:, None])
        count_weights += weights.sum(axis=0)
        m = weights.sum(axis=1)
        mass += float(m.sum())
        estimate += float((weights * values).sum())
        truth += float((m * x).sum())
        error2 += float((weights * (values[None, :] - x[:, None]) ** 2).sum())
        estimate2 += float((weights * values**2).sum())
    p_finite = float(np.clip(mass / distances.size, 0, 1))
    out = dict(
        n_pairs=int(distances.size),
        mean_true_distance=float(distances.mean()),
        p_unresolved=1 - p_finite,
        conditional_mass=p_finite,
    )
    mean_est = estimate / mass if mass > 0 else np.nan
    mean_true = truth / mass if mass > 0 else np.nan
    bias = mean_est - mean_true
    out.update(
        conditional_mean_estimate=mean_est,
        conditional_mean_true_distance=mean_true,
        conditional_bias=bias,
        conditional_error_sd=float(np.sqrt(max(0.0, error2 / mass - bias**2)))
        if mass > 0
        else np.nan,
        conditional_estimate_sd=float(np.sqrt(max(0.0, estimate2 / mass - mean_est**2)))
        if mass > 0
        else np.nan,
    )
    order = np.argsort(values)
    cdf = np.cumsum(count_weights[order]) / mass if mass > 0 else np.zeros(values.size)
    for label, quantile in (("q10", 0.1), ("median", 0.5), ("q90", 0.9)):
        out[f"conditional_estimate_{label}"] = (
            float(values[order[min(np.searchsorted(cdf, quantile), values.size - 1)]])
            if mass > 0
            else np.nan
        )
    return out


def pair_error_tail_probabilities(
    d, L: int, tol: ToleranceSpec, matrix: str = "WAG", alpha: float = 1.0, p_inv: float = 0.0
) -> dict:
    """Unconditional finite under/over-tolerance probabilities for a uniform pair."""
    d = np.asarray(d, dtype=float).ravel()
    if not d.size or np.any(~np.isfinite(d)) or np.any(d < 0):
        raise ValueError("distances must be nonempty, finite and non-negative")
    table = dhat_table(L, matrix, alpha, p_inv)
    width = tol.tolerance_at(d)
    first = np.searchsorted(table[::-1], d - width, side="left")
    stop = np.searchsorted(table[::-1], d + width, side="right")
    unresolved_max_k = np.flatnonzero(np.isfinite(table))[0] - 1
    q = substitution.expected_identity(d, matrix, alpha, p_inv)
    under = binom.sf(L - first, L, q)
    over = binom.cdf(L - stop, L, q) - binom.cdf(unresolved_max_k, L, q)
    return dict(
        p_under_tol=float(np.clip(under, 0, 1).mean()), p_over_tol=float(np.clip(over, 0, 1).mean())
    )


def zone_boundaries(
    L: int,
    tol: ToleranceSpec,
    grid: np.ndarray,
    matrix: str = "WAG",
    alpha: float = 1.0,
    p_inv: float = 0.0,
) -> dict:
    """Every threshold crossing on ``grid``, not "the" boundary.

    ``r`` steps up as well as down (finite-``L`` discreteness), so first and last crossings
    differ and either alone would be a made-up number. Reports both, flags disagreement,
    and records the domain and its resolution so a crossing outside the evaluated range is
    never mistaken for an absent one.
    """
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("grid must be 1-D, strictly increasing and have >= 2 points")
    r = np.atleast_1d(r_of_d(grid, L, tol, matrix, alpha, p_inv))

    out = {
        "domain_min": float(grid[0]),
        "domain_max": float(grid[-1]),
        "domain_step_max": float(np.diff(grid).max()),
        "n_upward_steps": int((np.diff(r) > 1e-12).sum()),
        "monotone": bool(np.all(np.diff(r) <= 1e-12)),
    }
    for name, thr in (("daylight", tol.daylight_min_r), ("midnight", tol.midnight_max_r)):
        above = r >= thr
        downs = np.flatnonzero(above[:-1] & ~above[1:])
        ups = np.flatnonzero(~above[:-1] & above[1:])
        crossing_indices = np.sort(np.concatenate([downs, ups]))
        out[f"{name}_crossings"] = [
            {
                "lo": float(grid[i]),
                "hi": float(grid[i + 1]),
                "direction": "down" if above[i] else "up",
            }
            for i in crossing_indices
        ]
        first = float(grid[downs[0] + 1]) if downs.size else float("nan")
        last = float(grid[np.flatnonzero(above)[-1]]) if above.any() else float("nan")
        out[f"{name}_first_below"] = first
        out[f"{name}_last_above"] = last
        out[f"{name}_n_down_crossings"] = int(downs.size)
        out[f"{name}_n_up_crossings"] = int(ups.size)
        out[f"{name}_crossings_disagree"] = bool(
            np.isfinite(first) and np.isfinite(last) and last > first + out["domain_step_max"]
        )
        out[f"{name}_above_at_domain_max"] = bool(above[-1])
        out[f"{name}_below_at_domain_min"] = bool(not above[0])
    return out

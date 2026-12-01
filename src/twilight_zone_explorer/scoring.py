"""Parameter recovery and shape discrimination (spec §6.7).

Two deviations from the spec's signatures, both forced:

* ``score_replicate`` takes ``fits: list[dict]``, not a single ``fit: dict``. It has to
  compute ``selected_form = argmin AIC over candidate forms``, which is not derivable
  from one form's record.
* ``classify_boundary`` returns one tag per depth rather than a single string, and adds a
  ``never_habitable`` case for cells whose power never crosses the threshold. Without that
  case, a grid that does not reach the outer horizon has nowhere to put its cells.

``power_param_recovery`` and ``ci_coverage_rate`` are reported separately rather than
multiplied together. Marginal coverage should approach ``ci_level`` for calibrated intervals;
joint coverage
need not equal that level. Recovery and coverage are dependent events, so their joint
frequency must be measured directly. The horizon threshold uses recovery alone.
"""

import numpy as np
import pandas as pd

from .estimands import aggregate_targets
from .inference import valid_fit
from .relationships import coupling


def score_replicate(
    fits: list[dict],
    true_form: str,
    true_params: dict,
    cfg,
) -> dict:
    """Score one replicate's set of candidate fits against the known truth."""
    by_form = {f["fitted_form"]: f for f in fits}
    eligible = {k: v for k, v in by_form.items() if valid_fit(v)}
    selected = min(eligible, key=lambda k: eligible[k]["aic"]) if eligible else ""
    truth_fit = by_form.get(true_form)
    param_recovered = False
    ci_covers = ci_covers_marginal = float("nan")
    if truth_fit is not None and truth_fit.get("converged", False):
        theta_hat = truth_fit["params"]
        param_recovered = all(
            np.isfinite(theta_hat.get(k, np.nan))
            and abs(theta_hat[k] - v) / max(abs(v), 1e-12) <= cfg.scoring.param_rel_tol
            for k, v in true_params.items()
        )
        ci = truth_fit.get("ci") or {}
        marginal = []
        for key, truth in true_params.items():
            interval = ci.get(key, [np.nan, np.nan])
            lo, hi = interval
            marginal.append(
                float(lo <= truth <= hi) if np.isfinite([lo, hi]).all() and lo <= hi else np.nan
            )
        available = np.isfinite(marginal)
        if available.any():
            ci_covers_marginal = float(np.mean(np.asarray(marginal)[available]))
        if available.all():
            ci_covers = bool(all(marginal))
    return {
        "param_recovered": bool(param_recovered),
        "ci_covers": ci_covers,
        "ci_covers_marginal": ci_covers_marginal,
        "selected_form": selected,
    }


CELL_COORDS = (
    "n_taxa",
    "mean_pw_distance",
    "beta",
    "clock_cv",
    "gamma_alpha",
    "p_inv",
    "seq_length",
    "sigma0",
    "sigma1",
    "true_form",
    # The generating parameters have to travel with the power record. Without them a sweep
    # that varies the relationship (which is now the main axis -- the speed of structural
    # change decides which limitation applies) produces power rows that cannot be told
    # apart. coupling_true is the scale-free summary; true_params is the full setting.
    "true_params",
    "coupling_true",
    "phi_recoverable",
)

_MEDIATING = (
    "dist_mean",
    "dist_cv",
    "dist_skew",
    "mean_reliability",
    "frac_rel_below_0.5",
    "frac_rel_below_0.1",
    "floor_relative_identity__twilight_frac",
    "floor_relative_identity__midnight_frac",
    "twilight_frac",
    "midnight_frac",
    "saturated_frac",
    "clipped_frac",
    "sigma_at_median_d",
    "ess_pairs",
    "coupling_hat",
    "phi_recoverable",
)


def aggregate_cell(fit_rows: pd.DataFrame, cfg) -> dict:
    """Collapse one cell's replicates into a power record (spec §5.2)."""
    true_form = fit_rows["true_form"].iloc[0]
    # one row per replicate for the replicate-level verdicts
    per_rep = fit_rows.drop_duplicates(subset=["replicate"])
    R = len(per_rep)

    recovered = per_rep["param_recovered"].astype(bool)
    covers = pd.to_numeric(per_rep["ci_covers"], errors="coerce")
    # Missing historical marginal coverage cannot be replaced by joint coverage.
    covers_marg = (
        pd.to_numeric(per_rep["ci_covers_marginal"], errors="coerce")
        if "ci_covers_marginal" in per_rep.columns
        else pd.Series(np.nan, index=per_rep.index)
    )
    shape_ok = per_rep["selected_form"] == true_form

    def se(p: float) -> float:
        return float(np.sqrt(max(p * (1.0 - p), 0.0) / R)) if R else float("nan")

    power_recovery = float(recovered.mean()) if R else float("nan")
    power_shape = float(shape_ok.mean()) if R else float("nan")

    out = {c: fit_rows[c].iloc[0] for c in CELL_COORDS}
    out.update(
        {
            "cell_id": int(fit_rows["cell_id"].iloc[0]),
            "replicates": R,
            "power_param_recovery": power_recovery,
            # Joint coverage has no universal product-of-marginals nominal target.
            "ci_coverage_rate_simultaneous": float(covers.mean()) if R else float("nan"),
            # marginal (averaged over parameters) -- this is what should sit near ci_level
            "ci_coverage_rate": float(covers_marg.mean()) if R else float("nan"),
            "ci_joint_availability": float(covers.notna().mean()),
            "power_param_recovery_and_coverage": float(
                (recovered & covers.eq(1)).where(covers.notna()).mean()
            )
            if R
            else float("nan"),
            "power_shape_discrim": power_shape,
            "mc_stderr_recovery": se(power_recovery),
            "mc_stderr_shape": se(power_shape),
        }
    )
    # mediating summaries averaged over replicates, from the true-form rows only
    truth_rows = fit_rows[fit_rows["fitted_form"] == true_form]
    src = truth_rows if len(truth_rows) else fit_rows
    out.update(aggregate_targets(src))
    for col in _MEDIATING:
        if col in src.columns:
            out[col] = float(pd.to_numeric(src[col], errors="coerce").mean())
    # Scenario columns describe the same datasets, not independent replicates. Use
    # true-form rows once. Preserve valid-denominator counts when averaging shares.
    for col in src.columns:
        if col.startswith("regime__") and pd.api.types.is_numeric_dtype(src[col]):
            values = pd.to_numeric(src[col], errors="coerce")
            out[col] = float(values.mean())
            out[col + "__n_defined"] = int(values.notna().sum())
    return out


def classify_boundary(depths: np.ndarray, power: np.ndarray, threshold: float = 0.8) -> list[str]:
    """Label measured success, preserving failures inside disconnected ranges.

    Interior failures are ``below_threshold`` and missing outcomes ``unavailable``.
    Inner/outer describe positions outside the observed successful depths, not
    inferred guarantees of a unimodal response.
    """
    depths = np.asarray(depths, dtype=float)
    power = np.asarray(power, dtype=float)
    order = np.argsort(depths)
    p_sorted = power[order]

    above = np.flatnonzero(p_sorted >= threshold)
    if above.size == 0:
        return ["never_habitable" if np.isfinite(p) else "unavailable" for p in power]

    lo, hi = above[0], above[-1]
    tags_sorted = []
    for i in range(depths.size):
        if not np.isfinite(p_sorted[i]):
            tags_sorted.append("unavailable")
        elif i < lo:
            tags_sorted.append("inner")
        elif i > hi:
            tags_sorted.append("outer")
        elif p_sorted[i] >= threshold:
            tags_sorted.append("habitable")
        else:
            tags_sorted.append("below_threshold")
    tags = [""] * depths.size
    for pos, idx in enumerate(order):
        tags[idx] = tags_sorted[pos]
    return tags


def coupling_of(form: str, theta: dict) -> float:
    """Convenience re-export so callers need not reach into :mod:`.relationships`."""
    return coupling(form, theta)

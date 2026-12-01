"""Truth-specific target diagnostics; unavailable intervals never imply coverage."""

import numpy as np
import pandas as pd

from .relationships import PARAM_BOUNDS, PARAM_NAMES

VERSION = "estimands/v3-relative-eligibility"


def target_metrics(truth, estimate, interval=None):
    finite = bool(np.isfinite(estimate))
    lo, hi = interval if interval is not None else (np.nan, np.nan)
    available = bool(np.isfinite(lo) and np.isfinite(hi) and lo <= hi)
    error = estimate - truth if finite else np.nan
    return dict(
        truth=float(truth),
        estimate=float(estimate),
        finite=finite,
        error=float(error),
        absolute_error=float(abs(error)),
        relative_error=float(error / abs(truth)) if truth != 0 else np.nan,
        relative_eligible=bool(np.isfinite(truth) and truth != 0),
        ci_available=available,
        ci_lo=float(lo),
        ci_hi=float(hi),
        ci_width=float(hi - lo) if available else np.nan,
        ci_relative_width=float((hi - lo) / abs(truth)) if available and truth != 0 else np.nan,
        ci_covers=float(lo <= truth <= hi) if available else np.nan,
    )


def ou_metrics(theta, truth, bootstrap, converged):
    """Only compare parameters within the OU generating form."""
    targets = {**truth, "slope": truth["S_inf"] * truth["k"]}
    estimates = {**theta, "slope": theta["S_inf"] * theta["k"]}
    intervals = {**bootstrap.get("ci", {}), "slope": bootstrap.get("coupling_ci")}
    out = {"estimand_version": VERSION}
    lower, upper = PARAM_BOUNDS["ou_saturating"]
    bound_flags = {
        name: bool(
            np.isclose(theta[name], lo, rtol=1e-5, atol=1e-10)
            or np.isclose(theta[name], hi, rtol=1e-5, atol=1e-10)
        )
        for name, lo, hi in zip(PARAM_NAMES["ou_saturating"], lower, upper, strict=True)
    }
    for name, value in targets.items():
        metrics = target_metrics(value, estimates[name], intervals.get(name))
        metrics["converged"] = bool(converged)
        metrics["fit_at_bound"] = (
            any(bound_flags.values()) if name == "slope" else bound_flags[name]
        )
        metrics["units"] = (
            "response"
            if name == "S_inf"
            else ("response/(substitution/site)" if name == "slope" else "1/(substitution/site)")
        )
        out.update({f"target__{name}__{key}": val for key, val in metrics.items()})
    return out


def aggregate_targets(frame, *, absolute_tolerance=None):
    """Relative accuracy excludes zero/nonfinite truths and reports its denominator.

    Eligible failed fits count as failures. An optional explicitly chosen absolute
    tolerance supports zero-truth controls without inventing a relative scale.
    """
    if absolute_tolerance is not None and (
        not np.isfinite(absolute_tolerance) or absolute_tolerance < 0
    ):
        raise ValueError("absolute_tolerance must be finite and nonnegative")
    out = {}
    names = [
        c[: -len("__error")] for c in frame if c.startswith("target__") and c.endswith("__error")
    ]
    for prefix in names:
        if not frame[prefix + "__truth"].notna().any():
            continue  # A different generating form has no corresponding target.
        converged = (
            frame[prefix + "__converged"].eq(True).fillna(False)
            if prefix + "__converged" in frame
            else pd.Series(True, index=frame.index)
        )
        valid = (
            converged
            & np.isfinite(frame[prefix + "__error"])
            & np.isfinite(frame[prefix + "__estimate"])
        )
        errors = frame.loc[valid, prefix + "__error"].to_numpy()
        estimates = frame.loc[valid, prefix + "__estimate"].to_numpy()
        coverage = frame.loc[valid, prefix + "__ci_covers"].dropna().to_numpy()
        relative = frame[prefix + "__relative_error"].where(valid).to_numpy()
        eligible = np.isfinite(frame[prefix + "__truth"]) & frame[prefix + "__truth"].ne(0)
        relative_eligible = relative[eligible.to_numpy()]
        values = dict(
            n_relative_eligible=int(eligible.sum()),
            n_relative_ineligible=int((~eligible).sum()),
            n_total=len(frame),
            n_finite=len(errors),
            n_failed=len(frame) - len(errors),
            bias_conditional=float(errors.mean()) if errors.size else np.nan,
            mae_conditional=float(np.abs(errors).mean()) if errors.size else np.nan,
            rmse_conditional=float(np.sqrt(np.mean(errors**2))) if errors.size else np.nan,
            empirical_sd_conditional=float(estimates.std(ddof=1)) if estimates.size > 1 else np.nan,
            estimate_q025_conditional=float(np.quantile(estimates, 0.025))
            if estimates.size
            else np.nan,
            estimate_q975_conditional=float(np.quantile(estimates, 0.975))
            if estimates.size
            else np.nan,
            n_intervals=len(coverage),
            coverage_conditional=float(coverage.mean()) if coverage.size else np.nan,
            interval_availability=float(len(coverage) / len(frame)),
            mean_ci_width_conditional=float(frame.loc[valid, prefix + "__ci_width"].mean()),
            accuracy_10pct=float(np.mean(np.abs(relative_eligible) <= 0.1))
            if relative_eligible.size
            else np.nan,
            accuracy_25pct=float(np.mean(np.abs(relative_eligible) <= 0.25))
            if relative_eligible.size
            else np.nan,
        )
        if absolute_tolerance is not None:
            absolute_eligible = np.isfinite(frame[prefix + "__truth"])
            absolute_errors = frame[prefix + "__error"].where(valid)[absolute_eligible]
            values.update(
                absolute_tolerance=float(absolute_tolerance),
                n_absolute_eligible=int(absolute_eligible.sum()),
                accuracy_absolute=float((absolute_errors.abs() <= absolute_tolerance).mean())
                if len(absolute_errors)
                else np.nan,
            )
        if coverage.size:
            p, n, z = float(coverage.mean()), coverage.size, 1.959963984540054
            center = (p + z * z / (2 * n)) / (1 + z * z / n)
            half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            values.update(
                coverage_mc_se=float(np.sqrt(p * (1 - p) / n)),
                coverage_wilson_lo=float(center - half),
                coverage_wilson_hi=float(center + half),
            )
        for flag in ("converged", "fit_at_bound"):
            col = prefix + "__" + flag
            if col in frame:
                values[flag + "_fraction"] = float(frame[col].mean())
        out.update({prefix + "__" + key: value for key, value in values.items()})
    return out

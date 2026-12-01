"""Profiled OU sensitivity fit with explicit study-specific rate bounds."""

import numpy as np
from scipy.optimize import minimize_scalar

RATE_BOUNDS = (1e-11, 1e9)


def wide_fit(x, y, incumbent=None, grid_points=257):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or (x < 0).any()
    ):
        raise ValueError("Aligned finite observations and nonnegative distances required")
    if not (x > 0).any():
        return dict(S_inf=np.nan, k=np.nan), np.inf, False
    grid = np.linspace(*np.log(RATE_BOUNDS), grid_points)

    def evaluate(t):
        k = np.exp(t)
        z = -np.expm1(-k * x)
        a = np.clip(z @ y / (z @ z), 1e-6, 1)
        return float(a), float(k), float(np.sum((a * z - y) ** 2))

    z = -np.expm1(-np.exp(grid)[:, None] * x)
    amplitudes = np.clip((z @ y) / np.sum(z * z, axis=1), 1e-6, 1)
    losses = np.sum((amplitudes[:, None] * z - y) ** 2, axis=1)
    local = (
        np.flatnonzero(
            (losses[1:-1] <= losses[:-2])
            & (losses[1:-1] <= losses[2:])
            & ((losses[1:-1] < losses[:-2]) | (losses[1:-1] < losses[2:]))
        )
        + 1
    )
    candidates = [evaluate(grid[i]) for i in [0, len(grid) - 1, int(losses.argmin())]]
    for i in np.unique(np.r_[0, local, len(grid) - 1]):
        result = minimize_scalar(
            lambda t: evaluate(t)[2],
            bounds=(grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        if result.success:
            candidates.append(evaluate(result.x))
    if incumbent is not None and np.isfinite(list(incumbent.values())).all():
        a, k = incumbent["S_inf"], incumbent["k"]
        if 1e-6 <= a <= 1 and RATE_BOUNDS[0] <= k <= RATE_BOUNDS[1]:
            candidates.append((a, k, float(np.sum((a * -np.expm1(-k * x) - y) ** 2))))
    a, k, loss = min(candidates, key=lambda c: c[2])
    return dict(S_inf=a, k=k), loss, bool(np.isfinite(loss))


def fit_record(x, y, half, incumbent=None):
    theta, loss, ok = wide_fit(x, y, incumbent)
    truth_k = np.log(2) / half
    a, k = theta["S_inf"], theta["k"]
    return dict(
        **sensitivity_diagnostics(x, a, k),
        fitted_A=a,
        fitted_k=k,
        sse=loss,
        converged=ok,
        slope_success=bool(ok and abs(a * k / (0.6 * truth_k) - 1) <= 0.25),
        both_success=bool(ok and abs(a / 0.6 - 1) <= 0.25 and abs(k / truth_k - 1) <= 0.25),
        rate_bound=bool(ok and (k <= RATE_BOUNDS[0] * 1.001 or k >= RATE_BOUNDS[1] / 1.001)),
        amplitude_bound=bool(ok and (a <= 1e-6 * 1.001 or a >= 1 / 1.001)),
    )


def sensitivity_diagnostics(x, amplitude, rate):
    """Local log-parameter sensitivity, not an identifiability decision rule.

    The singular-value ratio is scale-free but not noise-calibrated. The norm
    retains absolute response sensitivity. Small k*d confounds A and k; large
    k*d removes rate sensitivity while amplitude can remain estimable.
    """
    x = np.asarray(x, dtype=float)
    if not x.size or not np.isfinite([amplitude, rate]).all():
        return dict(kd_min=np.nan, kd_max=np.nan, sensitivity_ratio=np.nan, sensitivity_norm=np.nan)
    kd = rate * x
    jac = np.column_stack((amplitude * -np.expm1(-kd), amplitude * kd * np.exp(-kd)))
    singular = np.linalg.svd(jac, compute_uv=False)
    ratio = singular[-1] / singular[0] if len(singular) == 2 and singular[0] > 0 else 0.0
    return dict(
        kd_min=float(kd.min()),
        kd_max=float(kd.max()),
        sensitivity_ratio=float(ratio),
        sensitivity_norm=float(singular[0]),
    )

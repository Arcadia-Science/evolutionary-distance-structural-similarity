"""Two-step fit, non-independence CIs, and effective sample size (spec §6.6).

Two rules here are fatal to get wrong, and both are corrections the spec calls out:

**(a) Every candidate form is fit in one common observable space, on one common pair
set.** Fitting some forms on ``H_obs`` and others on ``d_hat`` looks harmless but is not:
``d_hat`` goes infinite at saturation while ``H_obs`` never does, so a d-space fit would
silently drop saturated pairs and be scored on a different ``n``. AIC scales with ``n``
(at equal per-point SSE, n = 2016 gives -13922 against n = 1200's -8285, a gap of 5637),
so ``power_shape_discrim`` would read out *how many pairs saturated* -- i.e. depth --
rather than shape. So: fit everything as ``S = g(H_obs; theta)``, and let d-native forms
convert internally.

**(b) The bootstrap needs enough blocks.** Handled in ``trees.clade_blocks`` by targeting
a block count instead of a height fraction.

The bootstrap is weighted (Dirichlet) rather than index-resampling. Drawing block ids with
replacement duplicates tips, and a duplicated tip pairs with its own clone at ``d = 0``,
``q = 1``, against the undefined diagonal of ``S_obs`` -- measured at 16-32 such
self-pairs per resample with only 40-57% of distinct real pairs retained. Weighting each
pair by ``w[block_i] * w[block_j]`` has no self-pairs by construction, keeps the pair set
fixed (so it is a vector multiply rather than index rebuilding), and gives a smooth
bootstrap distribution instead of one drawn from a handful of discrete multisets.
"""

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from . import substitution
from .relationships import FORM_JAC, FORM_X, FORMS, PARAM_BOUNDS, PARAM_NAMES, coupling
from .trees import Tree, clade_blocks

# Multi-start grids. Non-linear least squares on these forms has local minima, especially
# for OU at shallow depth where (S_inf, k) are only jointly identifiable.
_P0_GRID = {
    "linear": [(0.05,), (0.2,), (1.0,)],
    "ou_saturating": [(0.3, 0.3), (0.6, 1.0), (0.6, 3.0), (0.9, 0.1)],
    "chothia_lesk": [(0.4, 1.87), (0.05, 5.0), (1.0, 0.5)],
    "sigmoid": [(0.6, 3.0, 1.0), (0.6, 1.0, 3.0), (0.3, 10.0, 6.0)],
    "two_compartment": [(0.5, 1.0, 0.05, 0.6), (0.8, 3.0, 0.01, 0.4)],
}

OU_FIT_VERSION = "ou-amplitude-profile/v1"


def fit_ou_profile(x, response, weights=None, *, grid_points=129):
    """Profile amplitude exactly and refine every sampled log-rate minimum.

    The amplitude bound is [1e-6, 1], so the response clip never changes this
    least-squares profile. Check both rate endpoints explicitly. A full-domain
    scan is also used for bootstrap weights; a warm start alone can miss another
    basin. This is a numerical search, not a proof of global optimality.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(response, dtype=float)
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=float)
    if (
        x.ndim != 1
        or y.shape != x.shape
        or w.shape != x.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isfinite(w).all()
        or np.any(x < 0)
        or np.any(w < 0)
    ):
        raise ValueError("Require aligned finite observations, nonnegative distances and weights")
    if not np.any((x > 0) & (w > 0)):
        return {"S_inf": np.nan, "k": np.nan}, np.inf, False
    lower, upper = PARAM_BOUNDS["ou_saturating"]
    grid = np.linspace(np.log(lower[1]), np.log(upper[1]), grid_points)
    wy = w * y

    def profile(logk):
        k = float(np.exp(logk))
        z = -np.expm1(-k * x)
        amplitude = float(np.clip(z @ wy / ((z * z) @ w), lower[0], upper[0]))
        loss = float(((amplitude * z - y) ** 2) @ w)
        return amplitude, k, loss

    z = -np.expm1(-np.exp(grid)[:, None] * x)
    amplitudes = np.clip((z @ wy) / ((z * z) @ w), lower[0], upper[0])
    losses = ((amplitudes[:, None] * z - y) ** 2) @ w
    local = (
        np.flatnonzero(
            (losses[1:-1] <= losses[:-2])
            & (losses[1:-1] <= losses[2:])
            & ((losses[1:-1] < losses[:-2]) | (losses[1:-1] < losses[2:]))
        )
        + 1
    )
    candidates = [profile(grid[0]), profile(grid[-1]), profile(grid[int(losses.argmin())])]
    # Refine the endpoint cells too: a narrow minimum can lie between the
    # boundary and its nearest grid point without making an interior grid minimum.
    for index in np.unique(np.r_[0, local, grid_points - 1]):
        optimum = minimize_scalar(
            lambda value: profile(value)[2],
            bounds=(grid[max(0, index - 1)], grid[min(grid_points - 1, index + 1)]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        if optimum.success:
            candidates.append(profile(optimum.x))
    amplitude, k, loss = min(candidates, key=lambda value: value[2])
    return {"S_inf": amplitude, "k": k}, loss, bool(np.isfinite(loss))


def valid_fit(fit):
    """A converged finite parameter vector; negative-infinite AIC allows exact fits."""
    return bool(
        fit.get("converged", False)
        and fit["params"]
        and np.isfinite(list(fit["params"].values())).all()
        and not np.isnan(fit["aic"])
        and fit["aic"] < np.inf
    )


def aic_gaussian(sse: float, n: int, n_params: int) -> float:
    """Gaussian AIC from the residual sum of squares.

    ``k = n_params + 1`` counts the residual variance. That is a uniform ``+2`` shift and
    cannot change the ranking, but it is the correct count and matters for reporting.
    The additive ``n*ln(2*pi/n) + n`` constant is dropped -- consistently for every form,
    which is the part that actually matters.
    """
    if n <= 0 or not np.isfinite(sse) or sse < 0.0:
        return np.inf  # non-convergence: the worst possible score
    if sse == 0.0:
        return -np.inf  # an exact fit is the *best* score, not a failure
    return n * np.log(sse / n) + 2.0 * (n_params + 1)


def h_space_predictors(
    q_pairs: np.ndarray,
    *,
    matrix: str,
    alpha: float,
    p_inv: float,
    h_max_epsilon: float,
    distance_estimator: str = "identity_inverse",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build both predictors from observed identity, on one common pair set.

    Returns ``(H_obs, d_hat, saturated, ceiling)``. ``H_obs`` is clamped so the converted
    distance stays finite; the clamp *is* the censoring, and ``ceiling`` records where it
    lands so the choice is never invisible.
    """
    from .observables import KIMURA_Q_FLOOR, kimura_protein_distance

    if distance_estimator == "identity_raw":
        return 1.0 - q_pairs, 1.0 - q_pairs, np.zeros_like(q_pairs, dtype=bool), 1.0
    if distance_estimator not in ("identity_inverse", "exact_ml", "kimura"):
        raise ValueError(f"Unsupported distance estimator: {distance_estimator}")
    floor = (
        KIMURA_Q_FLOOR if distance_estimator == "kimura" else substitution.q_floor(matrix, p_inv)
    )
    q_min = floor + h_max_epsilon
    if not floor < q_min < 1:
        raise ValueError("Floor offset must give an identity strictly between the floor and one")
    saturated = q_pairs <= q_min
    q_clamped = np.clip(q_pairs, q_min, 1.0)
    if distance_estimator == "kimura":
        d_hat, _ = kimura_protein_distance(q_clamped)
        ceiling = float(kimura_protein_distance(np.array([q_min]))[0][0])
        return 1.0 - q_pairs, d_hat, saturated, ceiling
    d_hat, _ = substitution.distance_from_identity(q_clamped, matrix, alpha, p_inv)
    ceiling = float(
        substitution.distance_from_identity(np.array([q_min]), matrix, alpha, p_inv)[0][0]
    )
    return 1.0 - q_pairs, d_hat, saturated, ceiling


def fit_single_form(
    form_name: str,
    x: np.ndarray,
    S: np.ndarray,
    weights: np.ndarray | None = None,
    p0_override: tuple | None = None,
) -> tuple[dict, float, bool]:
    """Fit one form on supplied aligned predictors and responses; return theta, SSE, ok.

    Predictor units must match the form's declared x-variable. Weights, if supplied,
    apply to the same observations. Do not compare AIC from independently filtered
    calls: use fit_all_forms for a common observation set across candidate forms.
    Numerical convergence does not establish parameter identification.

    For non-OU forms, ``p0_override`` selects a single bootstrap warm start.
    OU ignores this argument and always runs the full amplitude-profile search,
    including weighted bootstrap refits, to search for competing minima.
    """
    if form_name == "two_compartment":
        raise ValueError(
            "two_compartment is structurally unidentifiable; reparameterise before fitting"
        )
    if form_name == "ou_saturating":
        return fit_ou_profile(x, S, weights)
    names = PARAM_NAMES[form_name]
    lo, hi = PARAM_BOUNDS[form_name]
    fn = FORMS[form_name]
    jfn = FORM_JAC[form_name]
    sw = None if weights is None else np.sqrt(weights)

    def resid(p):
        r = fn(x, **dict(zip(names, p, strict=True))) - S
        return r if sw is None else r * sw

    def jac(p):
        J = jfn(x, **dict(zip(names, p, strict=True)))
        return J if sw is None else J * sw[:, None]

    starts = [p0_override] if p0_override is not None else _P0_GRID[form_name]
    best_theta, best_sse, ok = None, np.inf, False
    for p0 in starts:
        p0c = np.clip(p0, lo, hi)
        try:
            res = least_squares(resid, p0c, jac=jac, bounds=(lo, hi), max_nfev=2000)
        except (ValueError, RuntimeError):
            continue
        sse = float(2.0 * res.cost)
        if np.isfinite(sse) and sse < best_sse:
            best_sse, best_theta, ok = sse, dict(zip(names, res.x, strict=True)), res.success
    if best_theta is None:
        return {n: float("nan") for n in names}, float("inf"), False
    return best_theta, best_sse, ok


# Compatibility for external callers of the former private entry point.
_fit_one = fit_single_form


def fit_all_forms(
    H_obs: np.ndarray,
    d_hat: np.ndarray,
    S_pairs: np.ndarray,
    candidate_forms: list[str],
    weights: np.ndarray | None = None,
) -> dict[str, dict]:
    """Fit every candidate on the SAME pairs, returning per-form results.

    ``H_obs`` and ``d_hat`` are two parameterisations of one predictor -- with an exact-ML
    or Kimura estimator, ``d_hat`` is a strictly monotone 1-1 function of ``H`` -- so the
    forms are curves in the same 1-D covariate expressed in different units, on the same
    response and the same ``n``. AIC comparison is then well posed, in the same way that
    comparing ``y ~ x`` against ``y ~ log x`` is. Two caveats worth a footnote: the forms
    are non-nested, so delta-AIC has no calibrated Type-I error; and with n_pairs >> ESS
    the ``2k`` penalty is weak, so AIC will tend to favour the most flexible form.
    """
    n = int(S_pairs.size)
    out: dict[str, dict] = {}
    for form in candidate_forms:
        x = H_obs if FORM_X[form] == "H" else d_hat
        theta, sse, ok = _fit_one(form, x, S_pairs, weights)
        out[form] = {
            "params": theta,
            "sse": sse,
            "aic": aic_gaussian(sse, n, len(PARAM_NAMES[form])),
            "converged": bool(ok),
            "n_pairs_used": n,
            "coupling": coupling(form, theta) if np.isfinite(sse) else float("nan"),
        }
    n_used = {r["n_pairs_used"] for r in out.values()}
    if len(n_used) != 1:
        raise AssertionError(f"AIC requires a common n across forms; got {n_used}")
    return out


def effective_sample_size(
    n_pairs: int, var_naive: float, var_block: float
) -> tuple[float, float, bool]:
    """``ess = n_pairs * var_naive / var_block``, clipped. Returns ``(ess, raw, degenerate)``.

    The raw ratio is unbounded and routinely degenerate: ``var_block < var_naive`` happens
    by chance when blocking barely matters, giving ess > n_pairs; ``var_block == 0``
    happens when every resample hits a parameter bound (which it does at shallow depth
    where OU is unidentifiable), giving inf; ``var_naive == 0`` gives 0 and hence
    ``log(ess) = -inf`` in the collapse model. So clip, and keep the raw ratio and a flag.

    The ratio is parameter-specific and not invariant to reparameterisation, so taking the
    minimum across parameters (per spec) is defensible but arbitrary.
    """
    if (
        not np.isfinite(var_naive)
        or not np.isfinite(var_block)
        or var_block <= 0.0
        or var_naive <= 0.0
    ):
        return float("nan"), float("nan"), True
    raw = n_pairs * var_naive / var_block
    ess = float(np.clip(raw, 1.0, n_pairs))
    return ess, float(raw), bool(raw > n_pairs or raw < 1.0)


def block_bootstrap_ci(
    tree: Tree,
    H_obs: np.ndarray,
    d_hat: np.ndarray,
    S_pairs: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    form_name: str,
    *,
    B: int,
    target_blocks: int,
    ci_level: float,
    rng: np.random.Generator,
    theta_hat: dict,
    scheme: str = "dirichlet",
) -> dict:
    """Percentile CIs from a weighted phylogenetic block bootstrap, plus the naive
    iid-pair bootstrap for comparison. Their ratio gives the variance inflation.

    ``scheme`` selects how blocks are resampled: ``dirichlet`` (default) draws smooth
    weights, ``index`` draws integer multiplicities the classic way. Both are expressed as
    per-pair weights, which is what keeps self-pairs out; see the comment inline.

    A caveat this does not fix: clade blocks are not automatically independent sampling
    units. Pairs cross clade boundaries and share ancestral history, so between-block pairs
    are treated as independent when they are not -- which is the likeliest reason coverage
    comes out below nominal (see docs/scientific-provenance.md). The variance inflation this
    reports is a diagnostic for a specified estimator, not a universal tree sample size.
    """
    names = PARAM_NAMES[form_name]
    p0 = tuple(theta_hat[k] for k in names)
    block_of_leaf, n_blocks = clade_blocks(tree, target_blocks)
    bi, bj = block_of_leaf[pair_i], block_of_leaf[pair_j]
    n = int(S_pairs.size)

    def run(kind: str) -> np.ndarray:
        draws = np.full((B, len(names)), np.nan)
        for b in range(B):
            if kind == "block":
                if scheme == "index":
                    # Classic index resampling, expressed as weights. Drawing block ids
                    # with replacement gives block b a multiplicity c[b]; an original pair
                    # (i, j) with i != j then appears c[b(i)] * c[b(j)] times -- including
                    # when i and j share a block, where the c copies of each pair up c**2
                    # ways. Writing it as a weight is what makes the self-pair problem
                    # disappear: tip-vs-its-own-clone pairs simply never enter, whereas
                    # materialising the tip multiset and taking all pairs would create
                    # 16-32 of them per resample at d = 0, q = 1, against the undefined
                    # diagonal of S_obs. The cost is granularity: multiplicities are
                    # integers, so with few blocks the CI is drawn from a handful of
                    # discrete outcomes.
                    counts = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks))
                    w = counts[bi].astype(float) * counts[bj].astype(float)
                    if not w.any():
                        continue
                else:
                    w_blocks = rng.dirichlet(np.ones(n_blocks)) * n_blocks
                    w = w_blocks[bi] * w_blocks[bj]
            else:  # naive: pairs treated as independent
                w = rng.dirichlet(np.ones(n)) * n
            theta, sse, converged = _fit_one(
                form_name,
                H_obs if FORM_X[form_name] == "H" else d_hat,
                S_pairs,
                w,
                p0_override=None if form_name == "ou_saturating" else p0,
            )
            if converged and np.isfinite(sse):
                draws[b] = [theta[k] for k in names]
        return draws

    lo_q, hi_q = (1.0 - ci_level) / 2.0 * 100.0, (1.0 + ci_level) / 2.0 * 100.0
    result: dict = {"n_blocks": n_blocks}
    var = {}
    for kind in ("block", "naive"):
        draws = run(kind)
        # Transform matched parameter vectors, preserving their dependence.
        slope_draws = np.asarray(
            [
                coupling(form_name, dict(zip(names, row, strict=True)))
                if np.isfinite(row).all()
                else np.nan
                for row in draws
            ]
        )
        finite_slopes = slope_draws[np.isfinite(slope_draws)]
        result[f"parameter_draws_{kind}"] = draws.tolist()
        result[f"coupling_draws_{kind}"] = slope_draws.tolist()
        result[f"bootstrap_valid_{kind}"] = int(finite_slopes.size)
        result["coupling_ci" if kind == "block" else "coupling_ci_naive"] = (
            np.percentile(finite_slopes, [lo_q, hi_q]).tolist()
            if finite_slopes.size >= max(10, B // 20)
            else [float("nan"), float("nan")]
        )
        result["parameter_names"] = list(names)
        ci, variances = {}, []
        for idx, name in enumerate(names):
            col = draws[:, idx]
            col = col[np.isfinite(col)]
            if col.size < max(10, B // 20):
                ci[name] = [float("nan"), float("nan")]
                variances.append(float("nan"))
                continue
            ci[name] = [float(np.percentile(col, lo_q)), float(np.percentile(col, hi_q))]
            variances.append(float(col.var(ddof=1)))
        key = "ci" if kind == "block" else "ci_naive"
        result[key] = ci
        var[kind] = variances
        result[f"ci_width_{kind}"] = float(
            np.nanmean([c[1] - c[0] for c in ci.values()]) if ci else np.nan
        )

    # min ESS across parameters, per spec
    ess_vals = [
        effective_sample_size(n, vn, vb) for vn, vb in zip(var["naive"], var["block"], strict=True)
    ]
    finite = [e for e in ess_vals if np.isfinite(e[0])]
    if finite:
        ess, raw, degen = min(finite, key=lambda t: t[0])
    else:
        ess, raw, degen = float("nan"), float("nan"), True
    result.update({"ess_pairs": ess, "ess_raw_ratio": raw, "ess_degenerate": degen})
    return result

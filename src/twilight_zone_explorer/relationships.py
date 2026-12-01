"""The posited relationships f(x; theta), the reliability curve, and phi_recoverable.

``S`` is structural dissimilarity in [0, 1] (read as ``1 - TM-score``) and every form
clips to that range.

**Why the clip is load-bearing, not incidental.** ``phi_recoverable`` divides by "all the
structural change that ever happens", which is only well defined when ``S`` is bounded.
On this project's scale it always is: ``S = 1 - TM-score`` cannot exceed 1 by
construction, so an unbounded response is not a coherent relationship here but an
extrapolation past the metric's ceiling. Keeping the clip therefore makes
``phi_recoverable`` a genuine parameter-free fraction with an exact reading:

    phi = E[reliability(d)]  under the probability measure induced by dS

i.e. *sample a random unit of structural change from this relationship; what is the
expected reliability of the distance measurement where it happened?* No ``d_max``, no
grid constant -- only a convergence assertion that the grid is long enough to capture
the total change.

One consequence, and it corrects the spec: spec §6.4 says the ``linear`` null "has a
divergent denominator, so its phi_recoverable -> 0 as the grid extends". With the clip in
place that is false -- ``linear`` is bounded, its integral converges, and

    phi_linear == mean reliability over [0, 1/s]

exactly (verified to 4 dp), which is stable in the grid and decreasing in the clip point.
The hopeless limit is therefore ``s -> 0``, not ``d_max -> inf``: a *slowly* growing
response is the one that puts its signal in the dark. So phi_recoverable orders over
``(form, theta)`` pairs, never over form names -- which is the same lesson that retired
the earlier threshold-based ``phi_light``.
"""

from typing import NamedTuple

import numpy as np

from . import substitution

# Reference sequence length for reliability, so phi_recoverable is a property of the
# relationship rather than of any one dataset (spec §6.4).
L_REF_DEFAULT = 300
# Starting integration grid; extended automatically until the total structural change
# has converged (see phi_recoverable), so this is a starting point, not a tuned constant.
D_GRID_MAX_DEFAULT = 30.0
D_GRID_POINTS_DEFAULT = 20_000
# The last 10% of the grid must contribute less than this share of the total structural
# change, or the total has not converged and phi would be a truncation artifact.
TAIL_TOLERANCE = 1e-3
# Hard ceiling on grid extension. A form still unconverged here is genuinely pathological
# (essentially all of its structural change sits past any observable distance).
D_GRID_MAX_CEILING = 1e4


def linear(d, s):
    return np.clip(s * np.asarray(d, dtype=float), 0.0, 1.0)


def ou_saturating(d, S_inf, k):
    return np.clip(S_inf * (1.0 - np.exp(-k * np.asarray(d, dtype=float))), 0.0, 1.0)


def chothia_lesk(H, a, b):
    """Chothia-Lesk exponential in ``H = 1 - identity``, squashed onto [0, 1].

    Written with ``expm1`` (equivalent to ``1 - exp(-(a*exp(b*H) - a))``) for accuracy near
    ``H = 0``, where the naive form differences two nearly-equal numbers.

    The x-domain assertion is deliberate. Feeding this form a *distance* instead of ``H``
    both breaks the common-``n`` AIC rule (spec §6.6a) and blows up numerically:
    ``exp(1.87 * 12) = exp(22.4)``, and it fits ~37x slower.
    """
    H = np.asarray(H, dtype=float)
    if H.size and H.max() > 1.0 + 1e-9:
        raise ValueError(
            f"chothia_lesk consumes H = 1 - identity, bounded by 1, but got max {H.max():.4g}. "
            "This is almost certainly a distance -- dispatch x by FORM_X."
        )
    return np.clip(1.0 - np.exp(-a * np.expm1(b * H)), 0.0, 1.0)


def sigmoid(d, S_inf, r, d0):
    # The exponent is clipped because a far-off threshold (large d0) or a steep r drives
    # exp() to overflow, which turns a legitimately-tiny value into a warning and a NaN.
    z = np.exp(np.clip(-r * (np.asarray(d, dtype=float) - d0), -700.0, 700.0))
    return np.clip(S_inf / (1.0 + z), 0.0, 1.0)


def two_compartment(d, w, k_core, s_periph, S_core_inf):
    d = np.asarray(d, dtype=float)
    core = S_core_inf * (1.0 - np.exp(-k_core * d))
    periph = s_periph * d
    return np.clip(w * core + (1.0 - w) * periph, 0.0, 1.0)


FORMS = {
    "linear": linear,
    "ou_saturating": ou_saturating,
    "chothia_lesk": chothia_lesk,
    "sigmoid": sigmoid,
    "two_compartment": two_compartment,
}

# Which quantity each form is native in.
FORM_X = {
    "linear": "d",
    "ou_saturating": "d",
    "chothia_lesk": "H",
    "sigmoid": "d",
    "two_compartment": "d",
}

PARAM_NAMES = {
    "linear": ("s",),
    "ou_saturating": ("S_inf", "k"),
    "chothia_lesk": ("a", "b"),
    "sigmoid": ("S_inf", "r", "d0"),
    "two_compartment": ("w", "k_core", "s_periph", "S_core_inf"),
}

# Bounds for fitting. `b <= 20` on chothia keeps exp(b*H) from overflowing.
PARAM_BOUNDS = {
    "linear": ((1e-6,), (100.0,)),
    "ou_saturating": ((1e-6, 1e-4), (1.0, 50.0)),
    "chothia_lesk": ((1e-6, 1e-3), (10.0, 20.0)),
    "sigmoid": ((1e-6, 1e-3, 0.0), (1.0, 100.0, 100.0)),
    "two_compartment": ((0.0, 1e-4, 0.0, 1e-6), (1.0, 50.0, 100.0, 1.0)),
}


def coupling(form_name: str, theta: dict) -> float:
    """One scale-free coupling scalar per form: ``dS/dx`` at ``x = 0``.

    Needed because a form's individual parameters are not always separately identifiable.
    An OU curve observed only at small ``d`` is entirely inside its linear regime, where
    just the *product* ``S_inf * k`` is estimable -- fitting it there returns wild
    ``(S_inf, k)`` pairs with a perfectly sensible product. Attenuation assertions and
    boundary classification therefore run on this scalar, with the raw parameters kept
    alongside for diagnosis.
    """
    if form_name == "linear":
        return float(theta["s"])
    if form_name == "ou_saturating":
        return float(theta["S_inf"] * theta["k"])
    if form_name == "chothia_lesk":
        return float(theta["a"] * theta["b"])
    if form_name == "sigmoid":
        z = np.exp(np.clip(theta["r"] * theta["d0"], -700, 700))
        return float(theta["S_inf"] * theta["r"] * z / (1.0 + z) ** 2)
    if form_name == "two_compartment":
        return float(
            theta["w"] * theta["S_core_inf"] * theta["k_core"]
            + (1.0 - theta["w"]) * theta["s_periph"]
        )
    raise KeyError(form_name)


def distance_reliability(
    d,
    matrix: str = "WAG",
    alpha: float = 1.0,
    p_inv: float = 0.0,
    L_ref: int = L_REF_DEFAULT,
) -> np.ndarray:
    """Per-distance reliability of a sequence-based distance estimate (spec §6.4).

    The Fisher information a length-``L`` pair carries about ``d`` is
    ``SNR(d) = L * q'(d)^2 / (q(d)(1 - q(d)))``, and ``reliability = SNR / (1 + SNR)``.
    The estimator Jacobian cancels, so this is estimator-agnostic to first order.

    ``q`` and ``q'`` come from the exact model curve, with ``q'`` computed *analytically*
    rather than by ``np.gradient``. The spec's sketch used ``np.gradient(q, d)``, which
    silently requires a sorted multi-point grid -- it raises on a scalar and is wrong on
    unsorted input. Analytic derivatives make this callable pointwise.
    """
    d_arr = np.atleast_1d(np.asarray(d, dtype=float))
    q = substitution.expected_identity(d_arr, matrix, alpha, p_inv)
    qp = substitution.d_identity_derivative(d_arr, matrix, alpha, p_inv)
    snr = L_ref * qp**2 / np.clip(q * (1.0 - q), 1e-12, None)
    rel = snr / (1.0 + snr)
    rel[d_arr <= 0.0] = 1.0
    return rel.reshape(np.shape(d))


class PhiResult(NamedTuple):
    """phi_recoverable plus the evidence that it means anything.

    Returning the convergence state rather than a bare float is deliberate: a truncated
    integral yields a plausible-looking number, and silently reporting one would be the
    same class of error as the retired ``phi_light``'s ``d_max`` sensitivity.
    """

    value: float
    converged: bool
    tail_fraction: float
    d_grid_max: float


def phi_recoverable(
    form_name: str,
    theta: dict,
    *,
    matrix: str = "WAG",
    alpha: float = 1.0,
    p_inv: float = 0.0,
    L_ref: int = L_REF_DEFAULT,
    d_grid_max: float = D_GRID_MAX_DEFAULT,
    n_points: int = D_GRID_POINTS_DEFAULT,
) -> PhiResult:
    """``phi = int (dS/dd) * reliability(d) dd / int (dS/dd) dd``.

    Equivalently the reliability-weighted mean over the structural change itself. High for
    front-loaded / fast-saturating relationships, low for back-loaded ones.

    The grid extends itself until the total structural change converges, so no caller has
    to guess ``d_grid_max``. Some forms need a lot of room: an H-native form approaches
    ``H = 1 - q_floor`` only asymptotically, and a slow OU (``k = 0.1``) or a shallow
    linear (``s = 0.02``) accrues change well past d = 30.
    """
    d_max = d_grid_max
    while True:
        dg = np.linspace(1e-6, d_max, n_points)
        x = (
            1.0 - substitution.expected_identity(dg, matrix, alpha, p_inv)
            if FORM_X[form_name] == "H"
            else dg
        )
        S = FORMS[form_name](x, **theta)
        dS = np.clip(np.gradient(S, dg), 0.0, None)
        total = float(np.trapezoid(dS, dg))
        # A flat initial window may precede a delayed transition. Extend before
        # declaring the response numerically unresolved; never certify a flat grid.
        span = float(np.max(S) - np.min(S))
        if total <= 0.0 or span < 1e-9:
            if d_max < D_GRID_MAX_CEILING:
                d_max = min(d_max * 4.0, D_GRID_MAX_CEILING)
                continue
            return PhiResult(float("nan"), False, float("nan"), d_max)

        cut = int(0.9 * n_points)
        tail = float(np.trapezoid(dS[cut:], dg[cut:])) / total
        if tail < TAIL_TOLERANCE or d_max >= D_GRID_MAX_CEILING:
            rel = distance_reliability(dg, matrix, alpha, p_inv, L_ref)
            value = float(np.trapezoid(dS * rel, dg) / total)
            return PhiResult(value, tail < TAIL_TOLERANCE, tail, d_max)
        d_max = min(d_max * 4.0, D_GRID_MAX_CEILING)


# --------------------------------------------------------------------------------------
# Analytic Jacobians.
#
# Not an optimisation detail: with finite differences a bounded `least_squares` costs
# 0.60 ms per fit against 0.43 ms with an analytic Jacobian, and the bootstrap runs
# ~1000 fits per replicate over 9000 replicates -- so this is the difference between a
# ~13 minute sweep and a ~40 minute one, on top of better convergence.
#
# Each returns d(unclipped f)/d(theta), zeroed wherever the clip is active (the clipped
# region is genuinely flat in every parameter).
# --------------------------------------------------------------------------------------


def _clip_mask(v):
    return ((v >= 0.0) & (v <= 1.0)).astype(float)[:, None]


def jac_linear(d, s):
    d = np.asarray(d, dtype=float)
    return np.stack([d], axis=1) * _clip_mask(s * d)


def jac_ou_saturating(d, S_inf, k):
    d = np.asarray(d, dtype=float)
    e = np.exp(-k * d)
    return np.stack([1.0 - e, S_inf * d * e], axis=1) * _clip_mask(S_inf * (1.0 - e))


def jac_chothia_lesk(H, a, b):
    H = np.asarray(H, dtype=float)
    ebh = np.exp(b * H)
    u = a * (ebh - 1.0)
    eu = np.exp(-u)
    return np.stack([eu * (ebh - 1.0), eu * a * H * ebh], axis=1) * _clip_mask(1.0 - eu)


def jac_sigmoid(d, S_inf, r, d0):
    d = np.asarray(d, dtype=float)
    z = np.exp(np.clip(-r * (d - d0), -700.0, 700.0))
    g = 1.0 / (1.0 + z)
    return np.stack([g, S_inf * g**2 * z * (d - d0), -S_inf * g**2 * z * r], axis=1) * _clip_mask(
        S_inf * g
    )


def jac_two_compartment(d, w, k_core, s_periph, S_core_inf):
    d = np.asarray(d, dtype=float)
    e = np.exp(-k_core * d)
    core = S_core_inf * (1.0 - e)
    periph = s_periph * d
    return np.stack(
        [core - periph, w * S_core_inf * d * e, (1.0 - w) * d, w * (1.0 - e)], axis=1
    ) * _clip_mask(w * core + (1.0 - w) * periph)


FORM_JAC = {
    "linear": jac_linear,
    "ou_saturating": jac_ou_saturating,
    "chothia_lesk": jac_chothia_lesk,
    "sigmoid": jac_sigmoid,
    "two_compartment": jac_two_compartment,
}

"""The exact substitution model: its identity curve, its inverse, and the simulator.

This module exists to close a correctness trap (spec §6.2). Grishin's analytic curve
``q(d) = q_floor + (1-q_floor)*ln(1+2d)/(2d)`` is *not* the curve sequences simulated
under an empirical matrix + Gamma + I actually obey -- it reads ~0.29 at d = 5 where
WAG+G(1) gives ~0.23. If the analytic curve used downstream (for ``reliability(d)``,
``phi_recoverable``, and the H <-> d map) disagrees with the simulator, then parameter
recovery measures *approximation error* rather than the errors-in-variables attenuation
the study is about.

So: the expected identity is computed exactly from the same rate-matrix
eigendecomposition the simulator samples from, and they agree by construction.

Two implementation choices worth stating, because they are what make that agreement
*exact* rather than approximate:

* Per-site rates are drawn from a **continuous** Gamma(alpha, alpha), not from discrete
  rate categories. ``expected_identity`` uses the continuous Gamma MGF, so discretising
  the simulator would reintroduce a small mismatch for no benefit.
* Invariant sites are handled as ``rate = 0`` rather than as a separate code path, which
  makes ``p_inv + (1-p_inv)*variable_part`` exact instead of nearly-exact.
"""

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

if TYPE_CHECKING:  # pragma: no cover
    from .trees import Tree

# PAML amino-acid order.
# Bumped whenever build_Q, the eigendecomposition, or the vendored matrices change in a
# way that alters expected_identity. Cached tables keyed on this so a model change cannot
# silently reuse stale zone assignments.
MODEL_VERSION = "exact-identity/v1"

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
N_STATES = 20

_MODEL_DIR = Path(__file__).parent / "data" / "models"

# Largest distance we will search when inverting the identity curve. Identity approaches
# its floor asymptotically, so any finite bracket is a choice; this one is far past the
# point where reliability is numerically zero.
_D_SEARCH_MAX = 1e4


def available_matrices() -> list[str]:
    return sorted(p.stem.upper() for p in _MODEL_DIR.glob("*.paml"))


@lru_cache(maxsize=8)
def load_paml(matrix: str) -> tuple[np.ndarray, np.ndarray]:
    """Load lower-triangular exchangeabilities and stationary frequencies.

    Returns ``(S, pi)`` with ``S`` symmetric 20x20 (zero diagonal) and ``pi`` summing to 1.
    """
    path = _MODEL_DIR / f"{matrix.lower()}.paml"
    if not path.exists():
        raise FileNotFoundError(
            f"no vendored model file for matrix {matrix!r} (looked for {path}). "
            f"Available: {available_matrices()}. See {_MODEL_DIR / 'README.md'} "
            "for how to add LG or JTT."
        )
    nums: list[float] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            nums.extend(float(tok) for tok in line.split())
        except ValueError:
            continue  # trailing label / citation lines in some distributions
        if len(nums) >= 210:
            break
    if len(nums) < 210:
        raise ValueError(f"{path} holds {len(nums)} numbers; PAML format needs 190 + 20 = 210")

    S = np.zeros((N_STATES, N_STATES))
    k = 0
    for i in range(1, N_STATES):
        for j in range(i):
            S[i, j] = S[j, i] = nums[k]
            k += 1
    pi = np.asarray(nums[190:210], dtype=float)
    if pi.min() <= 0:
        raise ValueError(f"{path}: stationary frequencies must be positive; got min {pi.min()}")
    pi = pi / pi.sum()
    return S, pi


@lru_cache(maxsize=8)
def build_Q(matrix: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(Q, pi)``: the instantaneous rate matrix, scaled to one expected
    substitution per unit distance, and the stationary frequencies.

    Scaling means ``-sum_i pi_i Q_ii == 1``, so branch lengths read as subs/site.
    """
    S, pi = load_paml(matrix)
    Q = S * pi[None, :]
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    scale = -float(pi @ np.diag(Q))
    Q = Q / scale
    return Q, pi


@lru_cache(maxsize=8)
def _eig(matrix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Eigendecompose the symmetrised generator.

    For a reversible Q, ``B = Pi^{1/2} Q Pi^{-1/2}`` is real symmetric, so ``eigh`` gives
    a numerically clean orthogonal decomposition (no complex eigenvalues, no inversion of
    an ill-conditioned eigenvector matrix).

    Returns ``(lam, V, pi, c)`` where ``c[k] = sum_i pi_i V[i,k]**2`` are the weights in
    the identity sum ``sum_k c_k exp(lam_k t)``. ``lam`` is sorted descending, so
    ``lam[0] == 0`` and ``c[0] == sum(pi**2)`` -- the identity floor.
    """
    Q, pi = build_Q(matrix)
    r = np.sqrt(pi)
    B = (Q * r[:, None]) / r[None, :]
    B = (B + B.T) / 2.0  # symmetrise away round-off
    lam, V = eigh(B)
    order = np.argsort(-lam)
    lam, V = lam[order], V[:, order]
    c = (pi[:, None] * V**2).sum(axis=0)
    return lam, V, pi, c


def q_floor(matrix: str = "WAG", p_inv: float = 0.0) -> float:
    """Asymptotic expected identity between unrelated sequences.

    Note this is ``p_inv + (1-p_inv)*sum(pi**2)``, *not* ``sum(pi**2)``: invariant sites
    never diverge, so they hold the floor up. With ``sum(pi**2) ~ 0.06``, any
    ``p_inv > 0.043`` puts the floor above 0.10 -- which is why the mediating bands are
    defined on reliability and on floor-relative identity rather than on raw identity.
    """
    _, _, pi, _ = _eig(matrix)
    return float(p_inv + (1.0 - p_inv) * (pi**2).sum())


def expected_identity(d, matrix: str = "WAG", alpha: float = 1.0, p_inv: float = 0.0) -> np.ndarray:
    """Exact expected fraction of identical sites at true distance ``d``.

    Variable sites contribute ``sum_k c_k (1 - lam_k d_eff / alpha)^(-alpha)``, the
    Gamma(alpha, alpha) mixture of ``exp(lam_k r d_eff)``. All ``lam_k <= 0``, so the base
    is ``>= 1`` and the expression is well defined for every ``d >= 0``. As ``d -> inf`` it
    tends to the floor ``p_inv + (1 - p_inv) * sum(pi**2)``.

    ``d_eff = d / (1 - p_inv)`` is the invariant-site rate normalisation, and it is not
    cosmetic. Gamma(alpha, alpha) has mean 1 over *variable* sites, so with a fraction
    ``p_inv`` of sites frozen the mean rate over the whole alignment would be
    ``1 - p_inv`` -- meaning a branch of length ``d`` would deliver only ``(1 - p_inv) d``
    substitutions per alignment site and ``d`` would no longer be in subs/site. Scaling
    variable-site rates by ``1/(1 - p_inv)`` restores a mean rate of 1 over all sites,
    which is the standard ``+I+G`` convention. ``simulate_columns`` applies the same
    factor, so curve and simulator stay consistent.
    """
    lam, _, _, c = _eig(matrix)
    d_arr = np.asarray(d, dtype=float)
    if np.any(d_arr < 0):
        raise ValueError("distance must be non-negative")
    d_eff = d_arr / (1.0 - p_inv)
    base = 1.0 - lam[None, :] * d_eff.reshape(-1, 1) / alpha
    variable = (c[None, :] * np.power(base, -alpha)).sum(axis=1)
    out = p_inv + (1.0 - p_inv) * variable
    return out.reshape(d_arr.shape)


def d_identity_derivative(
    d, matrix: str = "WAG", alpha: float = 1.0, p_inv: float = 0.0
) -> np.ndarray:
    """Analytic ``dq/dd``. Used by ``relationships.distance_reliability``.

    Analytic rather than ``np.gradient`` so reliability is exact at a single point and
    does not silently depend on a grid's spacing.
    """
    lam, _, _, c = _eig(matrix)
    d_arr = np.asarray(d, dtype=float)
    scale = 1.0 / (1.0 - p_inv)
    d_eff = d_arr * scale
    base = 1.0 - lam[None, :] * d_eff.reshape(-1, 1) / alpha
    # d/dd (1 - lam d_eff/alpha)^(-alpha) = lam * scale * (1 - lam d_eff/alpha)^(-alpha-1)
    deriv = (c[None, :] * lam[None, :] * scale * np.power(base, -alpha - 1.0)).sum(axis=1)
    out = (1.0 - p_inv) * deriv
    return out.reshape(d_arr.shape)


def distance_from_identity(
    q, matrix: str = "WAG", alpha: float = 1.0, p_inv: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Invert :func:`expected_identity` -- the identity-based distance estimate.

    This is the constrained binomial MLE for the match count under known model parameters
    (equivalently a method-of-moments estimator), **not** the full amino-acid ML distance,
    which also uses *which* residues matched and mismatched and therefore carries strictly
    more information. The estimator name in config is ``identity_inverse`` for that reason.
    It still has finite-sample bias even though the forward curve is exact.

    Returns ``(d_hat, saturated)``. ``d_hat`` is ``inf`` where ``q <= q_floor`` -- the
    pair carries no information about how far apart it is, and that overflow *is* the
    saturation signal. Do not clip it here; the policy for what to do about it belongs to
    :mod:`.observables`, which records the fraction affected.
    """
    q_arr = np.atleast_1d(np.asarray(q, dtype=float))
    floor = q_floor(matrix, p_inv)
    out = np.empty_like(q_arr)
    saturated = q_arr <= floor
    out[saturated] = np.inf
    out[q_arr >= 1.0] = 0.0

    todo = ~saturated & (q_arr < 1.0)
    if todo.any():
        # Identity is strictly decreasing in d, so each target has exactly one root.
        def solve(target: float) -> float:
            f = lambda x: float(expected_identity(x, matrix, alpha, p_inv)) - target  # noqa: E731
            hi = 1.0
            while f(hi) > 0.0:
                hi *= 4.0
                if hi > _D_SEARCH_MAX:
                    return np.inf
            return float(brentq(f, 0.0, hi, xtol=1e-10, rtol=1e-12))

        uniq, inverse = np.unique(q_arr[todo], return_inverse=True)
        out[todo] = np.asarray([solve(float(t)) for t in uniq])[inverse]

    shape = np.shape(q)
    return out.reshape(shape), saturated.reshape(shape)


def transition_matrix(t: float, matrix: str = "WAG") -> np.ndarray:
    """``P(t) = exp(Q t)`` via the cached symmetric eigendecomposition."""
    lam, V, pi, _ = _eig(matrix)
    r = np.sqrt(pi)
    M = (V * np.exp(lam * t)[None, :]) @ V.T
    return (M / r[:, None]) * r[None, :]


def simulate_columns(
    tree: "Tree",
    *,
    matrix: str = "WAG",
    alpha: float = 1.0,
    p_inv: float = 0.0,
    length: int = 300,
    seed: int,
) -> dict[str, str]:
    """Simulate amino-acid sequences down ``tree``. No indels (alignment == columns).

    Vectorised over sites rather than looping matrix exponentials. For one edge of length
    ``b`` we only ever need the *row* of ``P(b * rate_s)`` selected by the parent's state
    at site ``s``, and

        P(t)[i, j] = (r_j / r_i) * sum_k V[i,k] V[j,k] exp(lam_k t)

    so all ``length`` rows come from one ``(length x 20) @ (20 x 20)`` product. That turns
    ``n_edges * length`` eigen-operations into ``n_edges`` small matmuls.
    """
    lam, V, pi, _ = _eig(matrix)
    r = np.sqrt(pi)
    rng = np.random.default_rng(seed)

    # rate = 0 for invariant sites makes P = I, so they simply never change. Variable-site
    # rates carry the 1/(1 - p_inv) factor so the mean rate over ALL sites is 1 and branch
    # lengths stay in substitutions per alignment site -- the same normalisation
    # expected_identity uses, which is what keeps them consistent.
    rates = rng.gamma(shape=alpha, scale=1.0 / alpha, size=length) / (1.0 - p_inv)
    if p_inv > 0.0:
        rates[rng.random(length) < p_inv] = 0.0

    n_nodes = tree.parent.size
    states = np.empty((n_nodes, length), dtype=np.int8)
    states[0] = rng.choice(N_STATES, size=length, p=pi)

    # tree.parent is guaranteed parent-before-child, so one forward pass suffices.
    for node in range(1, n_nodes):
        parent_states = states[tree.parent[node]]
        t_eff = tree.edge_length[node] * rates  # (length,)
        if not np.any(t_eff > 0.0):
            states[node] = parent_states
            continue
        expo = np.exp(np.outer(t_eff, lam))  # (length, 20)
        M = (V[parent_states, :] * expo) @ V.T  # (length, 20)
        probs = M * (r[None, :] / r[parent_states][:, None])
        np.clip(probs, 0.0, None, out=probs)
        probs /= probs.sum(axis=1, keepdims=True)
        cdf = np.cumsum(probs, axis=1)
        u = rng.random((length, 1))
        states[node] = (u > cdf).sum(axis=1).clip(0, N_STATES - 1)

    lut = np.frombuffer(AA_ORDER.encode(), dtype="S1")
    return {
        label: lut[states[idx]].tobytes().decode()
        for label, idx in zip(tree.labels, tree.leaf_indices, strict=True)
    }

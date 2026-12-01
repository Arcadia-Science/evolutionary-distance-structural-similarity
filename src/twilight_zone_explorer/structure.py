"""Assign the posited structural divergence (spec §6.5).

The load-bearing asymmetry: ``S`` is a function of the *true* distance, while inference
only ever sees the saturating observable. That is what imports the real difficulty of
deep-time inference instead of assuming it away -- do not "fix" it.
"""

from typing import NamedTuple

import numpy as np

from . import substitution
from .relationships import FORM_X, FORMS


class StructureAssignment(NamedTuple):
    S_obs: np.ndarray
    S_true: np.ndarray
    clipped_frac: float
    sigma_at_median_d: float


def sigma_of_d(d, sigma0: float, sigma1: float, sigma_max: float = np.inf) -> np.ndarray:
    """Heteroscedastic structural scatter, capped at ``sigma_max``.

    The cap matters once the depth axis extends past d ~ 10: with ``sigma1 = 0.05`` the
    noise sd there (0.52) approaches and then exceeds the entire structural signal (0.60),
    so the deep end would flatten from y-noise swamping and [0,1]-clip bias on top of the
    errors-in-variables attenuation, and the three could not be told apart.
    """
    return np.minimum(sigma0 + sigma1 * np.asarray(d, dtype=float), sigma_max)


def assign_structure(
    D_true: np.ndarray,
    form_name: str,
    theta: dict,
    *,
    sigma0: float,
    sigma1: float,
    sigma_max: float,
    rng: np.random.Generator,
    matrix: str = "WAG",
    alpha: float = 1.0,
    p_inv: float = 0.0,
) -> StructureAssignment:
    """``S_true = f(x)`` keyed to the true distance; ``S_obs = clip(S_true + noise, 0, 1)``.

    For H-native forms the ``d -> H`` map uses the *exact, noise-free* model identity
    curve -- the same curve the simulator obeys and the same one ``phi_recoverable`` uses.
    Using Grishin's approximation here instead would offset ``H_true`` from the measured
    ``H_obs`` by ~0.05-0.07 at every depth, which for a form as steep as Chothia-Lesk is a
    ~0.08 *bias* in S. That is bias, not attenuation, and it would contaminate the horizon.
    """
    x = (
        1.0 - substitution.expected_identity(D_true, matrix, alpha, p_inv)
        if FORM_X[form_name] == "H"
        else D_true
    )
    S_true = FORMS[form_name](x, **theta)

    sigma = sigma_of_d(D_true, sigma0, sigma1, sigma_max)
    raw = S_true + rng.normal(0.0, 1.0, S_true.shape) * sigma
    S_obs = np.clip(raw, 0.0, 1.0)

    iu = np.triu_indices(D_true.shape[0], 1)
    # Preserve legacy upper-triangle draws while exposing a symmetric pair matrix.
    S_obs[(iu[1], iu[0])] = S_obs[iu]
    np.fill_diagonal(S_obs, 0.0)
    np.fill_diagonal(S_true, 0.0)
    clipped = ((raw[iu] < 0.0) | (raw[iu] > 1.0)).mean()
    return StructureAssignment(
        S_obs=S_obs,
        S_true=S_true,
        clipped_frac=float(clipped),
        sigma_at_median_d=float(np.median(sigma[iu])),
    )


def assign_structure_oracle(*args, **kwargs):  # pragma: no cover
    """Expansion (approach doc §11.3): draw structure from an external source instead of a
    formula, to confirm the horizon is not an artifact of the analytic form.

    Signature reserved so the interface stays stable.
    """
    raise NotImplementedError("oracle-mode structural readout is a Phase-3 expansion")

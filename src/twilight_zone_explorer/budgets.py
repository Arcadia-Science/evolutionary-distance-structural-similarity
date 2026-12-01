"""Where the structural variation sits, and whether it is large enough to use.

All primary metrics use the **noise-free generating response**, so measurement scatter and
observation clipping are never counted as interesting variation (FORWARD-PLAN §2).

Three distinctions this module keeps separate, because collapsing any of them has already
caused a wrong conclusion in this project:

* **Amount versus share.** 90% of almost no variation is not much variation. Every budget
  reports both, and shares are ``nan`` rather than misleading when the total is zero.
* **Zone contribution versus within-zone variance.** ``V_z`` is a zone's contribution to the
  *global* variance and therefore includes between-zone mean differences; ``W_z`` is the
  variance *within* a zone about its own mean. They answer different questions and are
  never merged.
* **Variation versus separation.** A plateaued family can be far from its starting structure
  while having almost no spread between pairs. Keeping both stops either reading being lost.
"""

import numpy as np

BUDGET_VERSION = "variation-budget/v2"

ZONES = ("daylight", "twilight", "midnight")


def _squared_deviations(s):
    """Center after an exact common-offset subtraction; no small-signal cutoff.

    A constant array then has exactly zero variance, while representable differences
    far below 1e-11 are preserved. Use this for every variance-based descriptor.
    """
    shifted = s - s[0]
    return (shifted - shifted.mean()) ** 2


def _variance(s):
    return float(_squared_deviations(s).mean()) if s.size else float("nan")


def _check(s_true, zones=None):
    s = np.asarray(s_true, dtype=float).ravel()
    if s.size and not np.all(np.isfinite(s)):
        raise ValueError("structural responses must all be finite")
    if zones is None:
        return s, None
    z = np.asarray(zones, dtype=object).ravel()
    if z.size != s.size:
        raise ValueError(f"shape mismatch: {s.size} responses against {z.size} zone labels")
    unknown = set(z.tolist()) - set(ZONES)
    if unknown:
        raise ValueError(f"unknown zone labels: {sorted(unknown)}")
    return s, z


def variation_budget(s_true, zones) -> dict:
    """Allocate the spread of pairwise structural responses across zones.

    ``V_total`` is the population variance of the responses. ``V_z`` is the part of it
    contributed by pairs in zone ``z`` -- it is *not* within-zone variance, and is never
    labelled as such. The three ``V_z`` sum to ``V_total`` exactly, so shares sum to one.
    """
    s, z = _check(s_true, zones)
    M = s.size
    out: dict[str, float | int | bool | str] = {
        "budget_version": BUDGET_VERSION,
        "n_pairs": int(M),
    }
    if M == 0:
        out["V_total"] = float("nan")
        out["budget_available"] = False
        for zone in ZONES:
            out[f"V_{zone}"] = float("nan")
            out[f"F_{zone}"] = float("nan")
            out[f"n_{zone}"] = 0
        return out

    mean = float(s.mean())
    v = _squared_deviations(s)
    V_total = float(v.sum() / M)

    # M == 1 gives a population variance of exactly zero: no spread is definable from one
    # pair, so shares are unavailable rather than 0/0.
    shares_available = M >= 2 and V_total > 0.0
    out.update(
        V_total=V_total,
        response_mean=mean,
        response_min=float(s.min()),
        response_max=float(s.max()),
        budget_available=True,
        shares_available=bool(shares_available),
    )
    for zone in ZONES:
        m = z == zone
        n = int(m.sum())
        V_z = float(v[m].sum() / M)
        out[f"n_{zone}"] = n
        out[f"frac_pairs_{zone}"] = float(n / M)
        out[f"V_{zone}"] = V_z
        out[f"F_{zone}"] = float(V_z / V_total) if shares_available else float("nan")
        if n:
            sz = s[m]
            out[f"zone_mean_{zone}"] = float(sz.mean())
            # within-zone variance: centred on the ZONE mean, not the global mean
            out[f"W_{zone}"] = _variance(sz)
            out[f"zone_range_{zone}"] = float(sz.max() - sz.min())
        else:
            out[f"zone_mean_{zone}"] = float("nan")
            out[f"W_{zone}"] = float("nan")
            out[f"zone_range_{zone}"] = float("nan")
    return out


def separation_budget(s_true, zones, s_at_zero: float) -> dict:
    """Distance of each pair's response from the zero-distance baseline, by zone.

    This is separation, not variance. For every relationship in use except a sigmoid with a
    near threshold, ``s_at_zero`` is exactly 0 and this reduces to the mean response -- so it
    is nearly a no-op, and is kept because it is correct for forms with a non-zero intercept
    and costs nothing.
    """
    s, z = _check(s_true, zones)
    M = s.size
    out: dict[str, float | int | bool | str] = {
        "budget_version": BUDGET_VERSION,
        "s_at_zero": float(s_at_zero),
        "separation_is_mean_response": bool(abs(float(s_at_zero)) < 1e-12),
    }
    if M == 0:
        out["A_total"] = float("nan")
        for zone in ZONES:
            out[f"A_{zone}"] = float("nan")
            out[f"FA_{zone}"] = float("nan")
        return out
    a = np.abs(s - float(s_at_zero))
    A_total = float(a.sum() / M)
    out["A_total"] = A_total
    for zone in ZONES:
        m = z == zone
        A_z = float(a[m].sum() / M)
        out[f"A_{zone}"] = A_z
        out[f"FA_{zone}"] = float(A_z / A_total) if A_total > 0 else float("nan")
    return out


def weighted_variation(s_true, r_values) -> dict:
    """Variation averaged over how estimable distance is where it sits.

    A secondary descriptor with no hard zone boundaries. It is **not** a recovery
    probability; its association with actual recovery has to be tested, not assumed.
    """
    s, _ = _check(s_true)
    r = np.asarray(r_values, dtype=float).ravel()
    if r.size != s.size:
        raise ValueError(f"shape mismatch: {s.size} responses against {r.size} r values")
    if r.size and (not np.isfinite(r).all() or np.min(r) < 0 or np.max(r) > 1):
        raise ValueError("r values must lie in [0, 1]")
    M = s.size
    if M == 0:
        return {"V_weighted": float("nan"), "F_weighted": float("nan")}
    v = _squared_deviations(s)
    V_total = float(v.sum() / M)
    V_weighted = float((v * r).sum() / M)
    return {
        "V_weighted": V_weighted,
        "F_weighted": float(V_weighted / V_total) if V_total > 0 else float("nan"),
    }


def zone_signal_to_noise(
    s_true,
    zones,
    nominal_noise_variance,
    conditional_observation_mse=None,
) -> dict:
    """Is the variation in each zone large enough to measure?

    Uses ``W_z``, the variance *within* a zone, against the **generating** noise model --
    not a single realised residual, which would confound the question with one draw.

    This is the quantity that decides whether small variation is still usable, and it is
    what separates "small but measurable" from "small and swamped". It does **not** give an
    effective sample size or a slope precision: those depend on how the pairs are
    distributed and on their shared history, which is recorded separately.

    ``conditional_observation_mse`` is optional and, if given, is treated as *error* rather
    than noise: it includes squared bias as well as variance, for instance from clipping.
    """
    s, z = _check(s_true, zones)
    nv = np.asarray(nominal_noise_variance, dtype=float)
    if nv.ndim == 0:
        nv = np.full(s.size, float(nv))
    elif nv.size != s.size:
        raise ValueError("nominal_noise_variance must be scalar or one value per pair")
    nv = nv.ravel()
    if not np.isfinite(nv).all() or np.any(nv < 0):
        raise ValueError("noise variance must be finite and cannot be negative")
    mse = None
    if conditional_observation_mse is not None:
        mse = np.asarray(conditional_observation_mse, dtype=float)
        if mse.ndim == 0:
            mse = np.full(s.size, float(mse))
        if mse.size != s.size:
            raise ValueError("observation MSE must be scalar or one value per pair")
        mse = mse.ravel()
        if not np.isfinite(mse).all() or np.any(mse < 0):
            raise ValueError("observation MSE must be finite and non-negative")

    def ratio(signal: float, denom: float) -> tuple[float, str]:
        if not np.isfinite(signal) or not np.isfinite(denom):
            return float("nan"), "unavailable"
        if denom > 0:
            return float(signal / denom), "ok"
        if signal > 0:
            return float("inf"), "zero_denominator_positive_signal"
        return float("nan"), "zero_over_zero"

    out: dict = {"budget_version": BUDGET_VERSION, "n_pairs": int(s.size)}
    for zone in list(ZONES) + ["whole_family"]:
        m = np.ones(s.size, dtype=bool) if zone == "whole_family" else (z == zone)
        n = int(m.sum())
        out[f"n_{zone}"] = n
        if n == 0:
            out[f"W_{zone}"] = float("nan")
            out[f"N_{zone}"] = float("nan")
            out[f"SNR_{zone}"] = float("nan")
            out[f"SNR_flag_{zone}"] = "empty_zone"
            if mse is not None:
                out[f"E_{zone}"] = float("nan")
                out[f"SER_{zone}"] = float("nan")
            continue
        W = _variance(s[m])
        N = float(nv[m].mean())
        snr, flag = ratio(W, N)
        out[f"W_{zone}"] = W
        out[f"N_{zone}"] = N
        out[f"SNR_{zone}"] = snr
        out[f"SNR_flag_{zone}"] = flag
        if mse is not None:
            E = float(mse[m].mean())
            ser, eflag = ratio(W, E)
            out[f"E_{zone}"] = E
            out[f"SER_{zone}"] = ser
            out[f"SER_flag_{zone}"] = eflag
    return out

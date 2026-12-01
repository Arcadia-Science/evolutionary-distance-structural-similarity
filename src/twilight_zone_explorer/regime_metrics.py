"""One clean-truth budget per resolution, flattened without multiplying fit rows."""

import numpy as np

from . import budgets, regimes

METRIC_SCHEMA_VERSION = "regime-columns/v2-pair-mixture"
PREFIX = "regime__"


def summarize_regimes(
    distances,
    s_true,
    noise_variance,
    *,
    seq_length,
    scenarios,
    s_at_zero,
    matrix="WAG",
    alpha=1.0,
    p_inv=0.0,
):
    """All inputs are aligned upper-triangle vectors, before inference drops pairs.

    Wide, scenario-prefixed columns keep one row per fitted form. Nominal SNR uses
    pre-clipping generating variance; no realized noise contributes to budgets.
    """
    d = np.asarray(distances, dtype=float).ravel()
    s = np.asarray(s_true, dtype=float).ravel()
    if not d.size or d.shape != s.shape:
        raise ValueError("distances and clean responses must be nonempty aligned vectors")
    out = {}
    error = regimes.pair_distance_error_moments(d, seq_length, matrix, alpha, p_inv)
    for scenario in scenarios:
        prefix = f"{PREFIX}{scenario.named().label}__"
        r = regimes.r_of_d(d, seq_length, scenario, matrix, alpha, p_inv)
        zones = regimes.zones_from_recovery(r, scenario)
        summary = {
            **budgets.variation_budget(s, zones),
            **budgets.separation_budget(s, zones, s_at_zero),
            **budgets.weighted_variation(s, r),
            **budgets.zone_signal_to_noise(s, zones, noise_variance),
            "mean_r": float(r.mean()),
            "seq_length_actual": int(seq_length),
        }
        summary.update({f"{key}_pair_averaged": value for key, value in error.items()})
        tails = regimes.pair_error_tail_probabilities(d, seq_length, scenario, matrix, alpha, p_inv)
        summary.update({f"{key}_pair_averaged": value for key, value in tails.items()})
        summary["p_success_pair_averaged"] = float(r.mean())
        out.update({prefix + key: value for key, value in summary.items()})
    return out

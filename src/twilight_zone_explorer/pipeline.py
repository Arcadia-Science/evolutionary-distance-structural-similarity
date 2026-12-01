"""One replicate, end to end.

Split out of ``sweep`` deliberately: with the whole pipeline behind a single call, it can
be driven from a notebook in one line and tested without joblib in the way.
"""

import json

import numpy as np

from . import mediating, observables, relationships, structure, substitution, trees
from .config import SweepConfig
from .estimands import ou_metrics
from .inference import block_bootstrap_ci, fit_all_forms, h_space_predictors, valid_fit
from .regime_metrics import summarize_regimes
from .rng import spawn
from .scoring import score_replicate


def run_replicate(cell: dict, replicate: int, cfg: SweepConfig) -> list[dict]:
    """Simulate, measure, fit, and score one replicate. Returns one row per fitted form."""
    if cfg.runtime.simulator != "native":
        raise ValueError("Only the native simulator is implemented; aliSim is not available")
    cid = int(cell["cell_id"])
    chash = cfg.config_hash
    n = int(cell["n_taxa"])
    matrix = cfg.substitution.matrix
    alpha = float(cell["gamma_alpha"])
    p_inv = float(cell["p_inv"])
    true_form = str(cell["true_form"])
    true_params = dict(cell["true_params"])

    # --- tree -------------------------------------------------------------------------
    tree = trees.make_tree(
        n,
        float(cell["beta"]),
        float(cell["clock_cv"]),
        float(cell["mean_pw_distance"]),
        spawn(cfg.seed_hash, cid, replicate, "topology"),
        cfg.tree_axes.height_model,
    )
    labels, D_true = trees.true_pairwise_distances(tree)

    # --- sequences --------------------------------------------------------------------
    seqs = substitution.simulate_columns(
        tree,
        matrix=matrix,
        alpha=alpha,
        p_inv=p_inv,
        length=int(cell["seq_length"]),
        seed=spawn(cfg.seed_hash, cid, replicate, "sequences").integers(1, 2**31 - 1),
    )
    q = observables.pairwise_identity(seqs, labels)

    # --- posited structure, keyed to the TRUE distance --------------------------------
    assigned = structure.assign_structure(
        D_true,
        true_form,
        true_params,
        sigma0=float(cell["sigma0"]),
        sigma1=float(cell["sigma1"]),
        sigma_max=cfg.noise.sigma_max,
        rng=spawn(cfg.seed_hash, cid, replicate, "structure_noise"),
        matrix=matrix,
        alpha=alpha,
        p_inv=p_inv,
    )

    # --- flatten to pairs -------------------------------------------------------------
    iu = np.triu_indices(n, 1)
    pair_i, pair_j = iu
    q_pairs = q[iu]
    S_pairs = assigned.S_obs[iu]

    # Budget all unique pairs from clean truth, independent of fitting/drop policy.
    regime_summary = summarize_regimes(
        D_true[iu],
        assigned.S_true[iu],
        structure.sigma_of_d(
            D_true[iu], float(cell["sigma0"]), float(cell["sigma1"]), cfg.noise.sigma_max
        )
        ** 2,
        seq_length=int(cell["seq_length"]),
        scenarios=cfg.resolution_scenarios,
        s_at_zero=float(relationships.FORMS[true_form](0.0, **true_params)),
        matrix=matrix,
        alpha=alpha,
        p_inv=p_inv,
    )

    H_obs, d_hat, saturated, ceiling = h_space_predictors(
        q_pairs,
        matrix=matrix,
        alpha=alpha,
        p_inv=p_inv,
        h_max_epsilon=cfg.inference.h_max_epsilon,
        distance_estimator=cfg.inference.distance_estimator,
    )
    saturated_frac = float(saturated.mean())

    keep = np.isfinite(H_obs) & np.isfinite(d_hat) & np.isfinite(S_pairs)
    if cfg.inference.saturation_policy == "drop":
        keep &= ~saturated
    H_obs, d_hat, S_pairs = H_obs[keep], d_hat[keep], S_pairs[keep]
    pair_i, pair_j = pair_i[keep], pair_j[keep]

    # --- fit every candidate on the common pair set -----------------------------------
    fits = fit_all_forms(H_obs, d_hat, S_pairs, cfg.inference.candidate_forms)

    # --- bootstrap CIs for the true form and (if different) the AIC-best --------------
    finite = {k: v for k, v in fits.items() if valid_fit(v)}
    aic_best = min(finite, key=lambda k: finite[k]["aic"]) if finite else true_form
    boot: dict[str, dict] = {}
    if cfg.inference.bootstrap > 0:
        brng = spawn(cfg.seed_hash, cid, replicate, "bootstrap")
        for form in dict.fromkeys([true_form, aic_best]):
            if not valid_fit(fits[form]):
                continue
            boot[form] = block_bootstrap_ci(
                tree,
                H_obs,
                d_hat,
                S_pairs,
                pair_i,
                pair_j,
                form,
                B=cfg.inference.bootstrap,
                target_blocks=cfg.inference.block_target_count,
                ci_level=cfg.scoring.ci_level,
                rng=brng,
                theta_hat=fits[form]["params"],
                scheme=cfg.inference.bootstrap_scheme,
            )

    # --- mediating layer + phi --------------------------------------------------------
    summaries = mediating.distance_summaries(
        D_true,
        q,
        seq_length=int(cell["seq_length"]),
        matrix=matrix,
        alpha=alpha,
        p_inv=p_inv,
        reliability_cuts=tuple(cfg.mediating.reliability_cuts),
        twilight_rel_identity=cfg.mediating.twilight_rel_identity,
        midnight_rel_identity=cfg.mediating.midnight_rel_identity,
    )
    phi = relationships.phi_recoverable(
        true_form, true_params, matrix=matrix, alpha=alpha, p_inv=p_inv
    )

    # --- assemble rows, then score ----------------------------------------------------
    rows = []
    for form, fit in fits.items():
        b = boot.get(form, {})
        rows.append(
            {
                "config_hash": chash,
                "cell_id": cid,
                "replicate": replicate,
                "n_taxa": n,
                "mean_pw_distance": float(cell["mean_pw_distance"]),
                "beta": float(cell["beta"]),
                "clock_cv": float(cell["clock_cv"]),
                "gamma_alpha": alpha,
                "p_inv": p_inv,
                "seq_length": int(cell["seq_length"]),
                "sigma0": float(cell["sigma0"]),
                "sigma1": float(cell["sigma1"]),
                "true_form": true_form,
                "true_params": json.dumps(true_params, sort_keys=True),
                "coupling_true": relationships.coupling(true_form, true_params),
                "phi_recoverable": phi.value,
                "phi_converged": phi.converged,
                "fitted_form": form,
                "params": fit["params"],
                "fitted_params": json.dumps(
                    {k: float(v) for k, v in fit["params"].items()}, sort_keys=True
                ),
                "fitted_params_ci": json.dumps(b.get("ci", {}), sort_keys=True),
                "coupling_hat": fit["coupling"],
                "bootstrap_joint_draws": json.dumps(
                    {
                        key: value
                        for key, value in b.items()
                        if "draws" in key
                        or key.startswith("bootstrap_valid")
                        or key == "parameter_names"
                    }
                ),
                "coupling_ci": json.dumps(b.get("coupling_ci", [])),
                "aic": fit["aic"],
                "converged": fit["converged"],
                "n_pairs": int(n * (n - 1) // 2),
                "n_pairs_used": fit["n_pairs_used"],
                "ci": b.get("ci"),
                "ess_pairs": b.get("ess_pairs", float("nan")),
                "ess_raw_ratio": b.get("ess_raw_ratio", float("nan")),
                "ess_degenerate": b.get("ess_degenerate", True),
                "n_blocks": b.get("n_blocks", -1),
                "ci_width_block": b.get("ci_width_block", float("nan")),
                "ci_width_naive": b.get("ci_width_naive", float("nan")),
                "saturated_frac": saturated_frac,
                "clipped_frac": assigned.clipped_frac,
                "sigma_at_median_d": assigned.sigma_at_median_d,
                "d_hat_ceiling": ceiling,
                **summaries,
                **regime_summary,
                **(
                    ou_metrics(fit["params"], true_params, b, fit["converged"])
                    if form == true_form == "ou_saturating"
                    else {}
                ),
            }
        )

    verdict = score_replicate(rows, true_form, true_params, cfg)
    for r in rows:
        r.update(verdict)
        r.pop("params", None)
        r.pop("ci", None)
    return rows

"""Matched predictor/response interventions on fresh simulated families."""

import json

import numpy as np

from . import observables, relationships, structure, substitution, trees
from .estimands import ou_metrics
from .inference import fit_single_form, h_space_predictors
from .regime_metrics import summarize_regimes
from .rng import spawn

PROTOCOL = "matched-distance-response/v1"


def response_arms(clean, noise):
    """Use the identical realized noise before and after observation clipping."""
    raw = np.asarray(clean) + np.asarray(noise)
    return {"clean": np.asarray(clean), "noisy_unclipped": raw, "noisy_clipped": np.clip(raw, 0, 1)}


def run_control_family(cell, replicate, cfg):
    cid, n, chash = cell["cell_id"], cell["n_taxa"], cfg.config_hash
    model = dict(matrix=cfg.substitution.matrix, alpha=cell["gamma_alpha"], p_inv=cell["p_inv"])
    tree = trees.make_tree(
        n,
        cell["beta"],
        cell["clock_cv"],
        cell["mean_pw_distance"],
        spawn(cfg.seed_hash, cid, replicate, "topology"),
        cfg.tree_axes.height_model,
    )
    labels, D = trees.true_pairwise_distances(tree)
    iu = np.triu_indices(n, 1)
    d = D[iu]
    theta_true = cell["true_params"]
    sequences = substitution.simulate_columns(
        tree,
        **model,
        length=cell["seq_length"],
        seed=spawn(cfg.seed_hash, cid, replicate, "sequences").integers(1, 2**31 - 1),
    )
    q = observables.pairwise_identity(sequences, labels)[iu]
    q_expected = substitution.expected_identity(d, **model)
    predictors = {"true": d}
    clamp_fractions = {"true": 0.0}
    for label, identity in [("expected_inverse", q_expected), ("sampled_inverse", q)]:
        _, predictors[label], clamped, ceiling = h_space_predictors(
            identity, **model, h_max_epsilon=cfg.inference.h_max_epsilon
        )
        clamp_fractions[label] = float(clamped.mean())
    clean = relationships.FORMS["ou_saturating"](d, **theta_true)
    sigma = structure.sigma_of_d(D, cell["sigma0"], cell["sigma1"], cfg.noise.sigma_max)
    noise = (spawn(cfg.seed_hash, cid, replicate, "structure_noise").normal(size=D.shape) * sigma)[
        iu
    ]
    responses = response_arms(clean, noise)
    assert all(np.isfinite(x).all() and x.shape == d.shape for x in predictors.values())
    base = dict(
        protocol=PROTOCOL,
        config_hash=chash,
        cell_id=cid,
        replicate=replicate,
        n_taxa=n,
        beta=cell["beta"],
        mean_pw_distance=cell["mean_pw_distance"],
        k=theta_true["k"],
        true_params=json.dumps(theta_true, sort_keys=True),
        n_pairs=len(d),
        seq_length_actual=cell["seq_length"],
    )
    rows = []
    for predictor, x in predictors.items():
        for response, y in responses.items():
            # No truth-dependent initialization; zero residual loss is a valid fit.
            theta, sse, converged = fit_single_form("ou_saturating", x, y)
            row = {
                **base,
                "predictor": predictor,
                "response": response,
                "sse": sse,
                "converged": bool(converged),
                "fitted_params": json.dumps(theta),
                "predictor_rmse": float(np.sqrt(np.mean((x - d) ** 2))),
                "predictor_clamped_fraction": clamp_fractions[predictor],
                **ou_metrics(theta, theta_true, {}, converged),
            }
            row["both_parameters_25pct"] = converged and all(
                np.isfinite(theta[key]) and abs(theta[key] - v) / abs(v) <= 0.25
                for key, v in theta_true.items()
            )
            rows.append(row)
    family = {
        **base,
        "clipped_fraction": float(
            np.mean((responses["noisy_unclipped"] < 0) | (responses["noisy_unclipped"] > 1))
        ),
        "expected_inverse_max_abs_error": float(np.max(np.abs(predictors["expected_inverse"] - d))),
        "predictor_ceiling": ceiling,
        **summarize_regimes(
            d,
            clean,
            sigma[iu] ** 2,
            seq_length=cell["seq_length"],
            scenarios=cfg.resolution_scenarios,
            s_at_zero=0.0,
            **model,
        ),
    }
    return rows, family

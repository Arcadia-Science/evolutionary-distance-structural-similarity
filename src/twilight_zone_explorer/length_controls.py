"""Nested iid sequence columns; fixed tree and structural observations across lengths."""

import hashlib
import json

import numpy as np

from . import observables, relationships, structure, substitution, trees
from .estimands import ou_metrics
from .inference import fit_single_form, h_space_predictors
from .regime_metrics import summarize_regimes
from .rng import spawn

PROTOCOL = "matched-sequence-length/v1"
LENGTHS = (100, 300, 1000)


def response_arms(clean, noise):
    """Use the identical realized noise before and after observation clipping."""
    raw = np.asarray(clean) + np.asarray(noise)
    return {"clean": np.asarray(clean), "noisy_unclipped": raw, "noisy_clipped": np.clip(raw, 0, 1)}


def run_length_family(cell, replicate, cfg):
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
        length=max(LENGTHS),
        seed=spawn(cfg.seed_hash, cid, replicate, "sequences").integers(1, 2**31 - 1),
    )
    predictors = {"true": d}
    clamp_fractions = {"true": 0.0}
    unresolved = {"true": 0.0}
    for length in LENGTHS:
        label = str(length)
        q = observables.pairwise_identity(
            {name: seq[:length] for name, seq in sequences.items()}, labels
        )[iu]
        _, predictors[label], clamped, ceiling = h_space_predictors(
            q, **model, h_max_epsilon=cfg.inference.h_max_epsilon
        )
        clamp_fractions[label] = float(clamped.mean())
        unresolved[label] = float(
            (q <= substitution.q_floor(model["matrix"], model["p_inv"])).mean()
        )
    clean = relationships.FORMS["ou_saturating"](d, **theta_true)
    sigma = structure.sigma_of_d(D, cell["sigma0"], cell["sigma1"], cfg.noise.sigma_max)
    noise = (spawn(cfg.seed_hash, cid, replicate, "structure_noise").normal(size=D.shape) * sigma)[
        iu
    ]
    responses = {"noisy_clipped": response_arms(clean, noise)["noisy_clipped"]}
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
        tree_distance_hash=hashlib.sha256(d.tobytes()).hexdigest(),
        response_hash=hashlib.sha256(responses["noisy_clipped"].tobytes()).hexdigest(),
    )
    rows = []
    for predictor, x in predictors.items():
        for response, y in responses.items():
            # No truth-dependent initialization; zero residual loss is a valid fit.
            theta, sse, converged = fit_single_form("ou_saturating", x, y)
            row = {
                **base,
                "predictor": predictor,
                "seq_length_actual": int(predictor) if predictor != "true" else 0,
                "observed_unresolved_fraction": unresolved[predictor],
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
    families = []
    for length in LENGTHS:
        families.append(
            {
                **base,
                "seq_length_actual": length,
                "predictor_ceiling": ceiling,
                **summarize_regimes(
                    d,
                    clean,
                    sigma[iu] ** 2,
                    seq_length=length,
                    scenarios=cfg.resolution_scenarios,
                    s_at_zero=0.0,
                    **model,
                ),
            }
        )
    return rows, families

"""Dense paired core with separate literature identity and estimator-resolution axes."""

import hashlib
import json

import numpy as np

from . import observables, relationships, substitution, trees
from .estimands import ou_metrics
from .inference import fit_single_form, h_space_predictors
from .regimes import r_of_d
from .rng import spawn

PROTOCOL = "dense-core/v1"
IDENTITY_VERSION = "identity-bands/v1:day>0.35,twilight[0.2,0.35],midnight<0.2"
BANDS = ("daylight", "twilight", "midnight")


def identity_bands(q):
    q = np.asarray(q, dtype=float)
    if not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError("Identity must be finite and in [0,1]")
    return np.where(q > 0.35, "daylight", np.where(q >= 0.2, "twilight", "midnight"))


def accounting(clean, q, r_by_scenario):
    """Global variance contributions, not within-band variances; exact boundaries."""
    clean, q = np.asarray(clean), np.asarray(q)
    if clean.shape != q.shape or not clean.size:
        raise ValueError("Aligned nonempty response and identity vectors required")
    # Shift first so a constant response has exactly zero variance in floating point.
    delta = clean - clean[0]
    v = (delta - delta.mean()) ** 2
    total = float(v.mean())
    bands = identity_bands(q)
    out = {"V_total": total}
    for band in BANDS + ("below10",):
        mask = q < 0.1 if band == "below10" else bands == band
        amount = float(np.mean(v * mask))
        out.update(
            {
                f"{band}__n": int(mask.sum()),
                f"{band}__pair_fraction": float(mask.mean()),
                f"{band}__V": amount,
                f"{band}__share": amount / total if total > 0 else np.nan,
            }
        )
    for scenario, r in r_by_scenario.items():
        resolution = np.where(r >= 0.8, "high", np.where(r >= 0.2, "intermediate", "low"))
        for band in BANDS:
            for level in ("high", "intermediate", "low"):
                mask = (bands == band) & (resolution == level)
                prefix = f"cross__{scenario}__{band}__{level}"
                out[prefix + "__n"] = int(mask.sum())
                out[prefix + "__V"] = float(np.mean(v * mask))
    return out


def validate_parent_config(cfg, depth_index, replicate, half_distances):
    """Validate the single-family worker before drawing any random numbers.

    Halfway distances are explicit worker inputs; the full-grid protocol separately
    checks their agreement with configured rates. Scoring is fixed by this worker.
    """
    for section, names in [
        (cfg.tree_axes, ("n_taxa", "beta", "clock_cv")),
        (cfg.substitution, ("gamma_alpha", "p_inv", "seq_length")),
        (cfg.noise, ("sigma0", "sigma1")),
    ]:
        for name in names:
            if len(getattr(section, name)) != 1:
                raise ValueError(f"Dense worker requires one {name}")
    if cfg.noise.sigma1 != [0.0] or cfg.noise.sigma0[0] > cfg.noise.sigma_max:
        raise ValueError("Dense worker requires sigma1=0 and sigma0 <= sigma_max")
    if len(cfg.relationships) != 1:
        raise ValueError("Dense worker requires one relationship")
    rel = cfg.relationships[0]
    if (
        rel.name != "ou_saturating"
        or rel.x_variable != "d"
        or len(rel.params.get("S_inf", [])) != 1
    ):
        raise ValueError("Dense worker requires OU(d) with one S_inf")
    for name, value in {
        "distance_estimator": "identity_inverse",
        "candidate_forms": ["ou_saturating"],
        "bootstrap": 0,
        "saturation_policy": "censor",
    }.items():
        if getattr(cfg.inference, name) != value:
            raise ValueError(f"Dense worker requires {name}={value!r}")
    if cfg.runtime.simulator != "native" or cfg.runtime.dump_pairs:
        raise ValueError("Dense worker requires native simulation and dump_pairs=False")
    if not isinstance(depth_index, int | np.integer) or not (
        0 <= depth_index < len(cfg.tree_axes.mean_pw_distance)
    ):
        raise ValueError("Invalid depth_index")
    if not isinstance(replicate, int | np.integer) or not 0 <= replicate < cfg.runtime.replicates:
        raise ValueError("Invalid replicate")
    halves = np.asarray(half_distances, dtype=float)
    if halves.ndim != 1 or not halves.size or not np.isfinite(halves).all() or (halves <= 0).any():
        raise ValueError("half_distances must be a nonempty positive finite vector")


def run_parent(depth_index, replicate, cfg, half_distances):
    validate_parent_config(cfg, depth_index, replicate, half_distances)
    depth = cfg.tree_axes.mean_pw_distance[depth_index]
    n, length = cfg.tree_axes.n_taxa[0], cfg.substitution.seq_length[0]
    model = dict(
        matrix=cfg.substitution.matrix,
        alpha=cfg.substitution.gamma_alpha[0],
        p_inv=cfg.substitution.p_inv[0],
    )
    parent_id = depth_index * cfg.runtime.replicates + replicate
    tree = trees.make_tree(
        n,
        cfg.tree_axes.beta[0],
        cfg.tree_axes.clock_cv[0],
        depth,
        spawn(cfg.seed_hash, depth_index, replicate, "topology"),
        cfg.tree_axes.height_model,
    )
    labels, D = trees.true_pairwise_distances(tree)
    iu = np.triu_indices(n, 1)
    d = D[iu]
    seqs = substitution.simulate_columns(
        tree,
        **model,
        length=length,
        seed=spawn(cfg.seed_hash, depth_index, replicate, "sequences").integers(1, 2**31 - 1),
    )
    q = observables.pairwise_identity(seqs, labels)[iu]
    expected_q = substitution.expected_identity(d, **model)
    _, inferred, clamped, ceiling = h_space_predictors(
        q, **model, h_max_epsilon=cfg.inference.h_max_epsilon
    )
    if not np.isfinite(inferred).all():
        raise ValueError("Numerically unresolved distance in dense core")
    noise = spawn(cfg.seed_hash, depth_index, replicate, "structure_noise").normal(size=len(d))
    rs = {s.label: r_of_d(d, length, s, **model) for s in cfg.resolution_scenarios}
    base = dict(
        protocol=PROTOCOL,
        identity_version=IDENTITY_VERSION,
        parent_id=parent_id,
        depth_index=depth_index,
        replicate=replicate,
        mean_pw_distance=depth,
        n_taxa=n,
        beta=cfg.tree_axes.beta[0],
        seq_length_actual=length,
        n_pairs=len(d),
        tree_distance_hash=hashlib.sha256(d.tobytes()).hexdigest(),
        identity_hash=hashlib.sha256(q.tobytes()).hexdigest(),
        noise_hash=hashlib.sha256(noise.tobytes()).hexdigest(),
    )
    pairs = dict(
        parent_id=np.repeat(parent_id, len(d)),
        tip_i=iu[0],
        tip_j=iu[1],
        true_distance=d,
        observed_identity=q,
        expected_identity=expected_q,
        inferred_distance=inferred,
        standard_noise=noise,
    )
    for label, r in rs.items():
        pairs[f"r__{label}"] = r
    fits, budgets = [], []
    for j, h in enumerate(half_distances):
        truth = {"S_inf": cfg.relationships[0].params["S_inf"][0], "k": np.log(2) / h}
        clean = relationships.ou_saturating(d, **truth)
        sigma = cfg.noise.sigma0[0]
        raw = clean + sigma * noise
        y = np.clip(raw, 0, 1)
        shared = {
            **base,
            "half_index": j,
            "half_distance": h,
            "k": truth["k"],
            "cell_id": depth_index * len(half_distances) + j,
            "response_hash": hashlib.sha256(y.tobytes()).hexdigest(),
        }
        budget = {
            **shared,
            "response_mean": float(clean.mean()),
            "clipped_fraction": float(np.mean((raw < 0) | (raw > 1))),
            "transition_pair_fraction": float(
                np.mean((clean >= 0.1 * truth["S_inf"]) & (clean <= 0.9 * truth["S_inf"]))
            ),
            "u_q10": float(np.quantile(d / h, 0.1)),
            "u_q50": float(np.median(d / h)),
            "u_q90": float(np.quantile(d / h, 0.9)),
        }
        for name, identities in [("observed", q), ("expected", expected_q)]:
            budget.update(
                {
                    f"identity__{name}__{key}": value
                    for key, value in accounting(clean, identities, rs).items()
                }
            )
        budgets.append(budget)
        for name, x in [("true", d), ("inferred", inferred)]:
            theta, loss, ok = fit_single_form("ou_saturating", x, y)
            metrics = ou_metrics(theta, truth, {}, ok)
            fits.append(
                {
                    **shared,
                    "predictor": name,
                    "converged": bool(ok),
                    "sse": loss,
                    "fitted_params": json.dumps(theta),
                    "clamped_fraction": float(clamped.mean()) if name == "inferred" else 0.0,
                    "distance_ceiling": ceiling if name == "inferred" else np.nan,
                    "both_parameters_25pct": bool(
                        ok and all(abs(theta[k] - v) / abs(v) <= 0.25 for k, v in truth.items())
                    ),
                    **metrics,
                }
            )
    return fits, budgets, pairs

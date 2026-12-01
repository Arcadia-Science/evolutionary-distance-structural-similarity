"""Run the prospective edge-extension protocol without replacing the original grid."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from twilight_zone_explorer import observables, substitution, trees
from twilight_zone_explorer.boundary_extension import RATE_BOUNDS, fit_record
from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.inference import h_space_predictors
from twilight_zone_explorer.rng import derive_seed, spawn

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/boundary_extension"
SOURCES = ["core", "minus1p9", "minus1p5", "minus0p75", "plus2", "plus10"]
EDGES = ["distance_low", "distance_high", "halfway_low", "halfway_high"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source(label):
    return ROOT / ("results/dense_core" if label == "core" else f"results/dense_topology/{label}")


def config(label):
    return load_config(
        ROOT
        / ("config/dense_core.yaml" if label == "core" else f"config/dense_topology_{label}.yaml")
    )


def load(label):
    cfg = config(label)
    folder = source(label)
    return cfg, pd.read_parquet(folder / "fits.parquet"), pd.read_parquet(folder / "pairs.parquet")


def checkpoint(path):
    return pd.read_parquet(path) if path.exists() else None


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.parquet")
    frame.to_parquet(temp, index=False)
    temp.replace(path)


def diagnostics(d, q, half):
    clean = 0.6 * (1.0 - np.exp(-(np.log(2) / half) * d))
    return clean, dict(
        transition_fraction=float(((clean >= 0.06) & (clean <= 0.54)).mean()),
        clean_variance=float(np.var(clean)),
        mean_identity=float(q.mean()),
    )


def baseline(label):
    path = DEST / "baseline" / f"{label}.parquet"
    if path.exists():
        return
    cfg, fits, pairs = load(label)
    rows = []
    for parent, group in fits.groupby("parent_id", sort=False):
        p = pairs[pairs.parent_id == parent].sort_values(["tip_i", "tip_j"])
        d = p.true_distance.to_numpy()
        q = p.observed_identity.to_numpy()
        for r in group.to_dict("records"):
            clean, diag = diagnostics(d, q, r["half_distance"])
            y = np.clip(clean + 0.02 * p.standard_noise.to_numpy(), 0, 1)
            assert hashlib.sha256(y.tobytes()).hexdigest() == r["response_hash"]
            x = d if r["predictor"] == "true" else p.inferred_distance.to_numpy()
            old = json.loads(r["fitted_params"])
            fit = fit_record(x, y, r["half_distance"], old)
            old_sse = float(np.sum((old["S_inf"] * -np.expm1(-old["k"] * x) - y) ** 2))
            assert fit["sse"] <= old_sse + 1e-10
            prediction_change = (
                np.sqrt(
                    np.mean(
                        (
                            fit["fitted_A"] * -np.expm1(-fit["fitted_k"] * x)
                            - old["S_inf"] * -np.expm1(-old["k"] * x)
                        )
                        ** 2
                    )
                )
                if fit["converged"]
                else np.nan
            )
            rows.append(
                dict(
                    source=label,
                    beta=cfg.tree_axes.beta[0],
                    parent_id=parent,
                    replicate=r["replicate"],
                    depth_index=r["depth_index"],
                    half_index=r["half_index"],
                    mean_pw_distance=r["mean_pw_distance"],
                    half_distance=r["half_distance"],
                    predictor=r["predictor"],
                    old_sse=old_sse,
                    old_A=old["S_inf"],
                    old_k=old["k"],
                    old_slope_success=bool(
                        r["converged"] and abs(r["target__slope__relative_error"]) <= 0.25
                    ),
                    old_both_success=bool(r["both_parameters_25pct"]),
                    prediction_rmse_change=prediction_change,
                    **fit,
                    **diag,
                )
            )
        if (parent + 1) % 100 == 0:
            print(f"Baseline {label}: {parent+1}/800 parents", flush=True)
    save(pd.DataFrame(rows), path)


def extension(label, edge, level):
    path = DEST / edge / f"level{level}_{label}.parquet"
    if path.exists():
        return
    cfg, fits, pairs = load(label)
    halves = np.sort(fits.half_distance.unique())
    records = []
    saved_pairs = []
    sequences = []
    is_distance = edge.startswith("distance")
    high = edge.endswith("high")
    depths = [15 if high else 0] if is_distance else list(range(16))
    factor = 10.0 ** (level if high else -level)
    for depth_index in depths:
        old_depth = cfg.tree_axes.mean_pw_distance[depth_index]
        depth = old_depth * factor if is_distance else old_depth
        for rep in range(50):
            parent = depth_index * 50 + rep
            p = pairs[pairs.parent_id == parent].sort_values(["tip_i", "tip_j"]).copy()
            d = p.true_distance.to_numpy()
            q = p.observed_identity.to_numpy()
            noise = p.standard_noise.to_numpy()
            if is_distance:
                tree = trees.make_tree(
                    32,
                    cfg.tree_axes.beta[0],
                    cfg.tree_axes.clock_cv[0],
                    old_depth,
                    spawn(cfg.seed_hash, depth_index, rep, "topology"),
                    cfg.tree_axes.height_model,
                )
                labels, D = trees.true_pairwise_distances(tree)
                iu = np.triu_indices(32, 1)
                np.testing.assert_allclose(D[iu], d, rtol=1e-12, atol=1e-14)
                tree = replace(tree, edge_length=tree.edge_length * factor, age=tree.age * factor)
                labels, D = trees.true_pairwise_distances(tree)
                d = D[iu]
                np.testing.assert_allclose(d.mean(), depth, rtol=1e-12)
                seed = derive_seed(
                    f"boundary-extension/v1|{cfg.seed_hash}|{edge}|{level}",
                    depth_index,
                    rep,
                    "sequences",
                )
                seqs = substitution.simulate_columns(
                    tree, matrix="WAG", alpha=1, p_inv=0, length=300, seed=seed
                )
                q = observables.pairwise_identity(seqs, labels)[iu]
                _, inferred, _, _ = h_space_predictors(
                    q, matrix="WAG", alpha=1, p_inv=0, h_max_epsilon=0.001
                )
                p["true_distance"] = d
                p["observed_identity"] = q
                p["inferred_distance"] = inferred
                p["source"] = label
                p["mean_pw_distance"] = depth
                p["sequence_seed"] = seed
                # Do not carry diagnostics from the unscaled parent into new data.
                p = p.drop(columns=[c for c in p if c.startswith("r__")])
                p["expected_identity"] = substitution.expected_identity(d)
                saved_pairs.append(p)
                sequences.append(
                    dict(
                        parent_id=parent,
                        replicate=rep,
                        sequence_seed=seed,
                        newick=trees.to_newick(tree),
                        sequences=seqs,
                    )
                )
            else:
                inferred = p.inferred_distance.to_numpy()
            evaluated_halves = halves if is_distance else [halves[-1 if high else 0] * factor]
            for half in evaluated_halves:
                clean, diag = diagnostics(d, q, half)
                y = np.clip(clean + 0.02 * noise, 0, 1)
                for predictor, x in [("true", d), ("inferred", inferred)]:
                    fit = fit_record(x, y, half)
                    records.append(
                        dict(
                            source=label,
                            beta=cfg.tree_axes.beta[0],
                            edge=edge,
                            level=level,
                            parent_id=parent,
                            replicate=rep,
                            depth_index=depth_index,
                            mean_pw_distance=depth,
                            half_distance=half,
                            predictor=predictor,
                            **fit,
                            **diag,
                        )
                    )
    if saved_pairs:
        save(
            pd.concat(saved_pairs, ignore_index=True),
            DEST / edge / f"pairs_level{level}_{label}.parquet",
        )
        (DEST / edge / f"sequences_level{level}_{label}.json").write_text(json.dumps(sequences))
    save(pd.DataFrame(records), path)
    print(f"{edge} level {level} {label}: {len(records)} fits", flush=True)


def summary(frame, edge, level):
    rows = []
    for (beta, depth, half, predictor), g in frame.groupby(
        ["beta", "mean_pw_distance", "half_distance", "predictor"]
    ):
        assert len(g) == 50 and g.replicate.nunique() == 50
        for target, col in [("slope", "slope_success"), ("both", "both_success")]:
            successes = int(g[col].sum())
            p = successes / 50
            z = 1.959963984540054
            center = (p + z * z / 100) / (1 + z * z / 50)
            halfwidth = z * np.sqrt(p * (1 - p) / 50 + z * z / 10000) / (1 + z * z / 50)
            rows.append(
                dict(
                    edge=edge,
                    level=level,
                    beta=beta,
                    mean_pw_distance=depth,
                    half_distance=half,
                    predictor=predictor,
                    target=target,
                    n=50,
                    successes=successes,
                    accuracy=p,
                    lo=center - halfwidth,
                    hi=center + halfwidth,
                    transition_fraction=g.transition_fraction.mean(),
                    clean_variance=g.clean_variance.mean(),
                    mean_identity=g.mean_identity.mean(),
                    nonconverged=int((~g.converged).sum()),
                    rate_bound_fraction=g.rate_bound.mean(),
                    amplitude_bound_fraction=g.amplitude_bound.mean(),
                )
            )
    return pd.DataFrame(rows)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    inputs = {
        str(p.relative_to(ROOT)): digest(p)
        for p in [
            ROOT / "docs/checkpoint-protocols.md",
            Path(__file__),
            ROOT / "src/twilight_zone_explorer/boundary_extension.py",
        ]
        + [source(s) / name for s in SOURCES for name in ["fits.parquet", "pairs.parquet"]]
    }
    manifest = DEST / "inputs.json"
    if manifest.exists():
        assert (
            json.loads(manifest.read_text()) == inputs
        ), "Inputs changed; use a new versioned destination"
    else:
        manifest.write_text(json.dumps(inputs, indent=2))
    Parallel(n_jobs=4)(delayed(baseline)(s) for s in SOURCES)
    base = pd.concat(
        [pd.read_parquet(DEST / "baseline" / f"{s}.parquet") for s in SOURCES], ignore_index=True
    )
    base_summary = summary(base, "baseline", 0)
    base_summary.to_csv(DEST / "baseline_summary.csv", index=False)
    original_summary = pd.read_csv(ROOT / "results/dense_topology/summary.csv")
    bound_audit = dict(
        fits=len(base),
        material_sse_improvements=int(
            ((base.old_sse - base.sse) > np.maximum(1e-8, 1e-5 * base.old_sse)).sum()
        ),
        slope_verdict_changes=int((base.slope_success != base.old_slope_success).sum()),
        both_verdict_changes=int((base.both_success != base.old_both_success).sum()),
        prediction_rmse_change_max=float(base.prediction_rmse_change.max()),
        wide_rate_bound_hits=int(base.rate_bound.sum()),
        nonconverged=int((~base.converged).sum()),
    )
    counts = []
    for (beta, predictor, target), g in base_summary.groupby(["beta", "predictor", "target"]):
        old = original_summary[
            (original_summary.beta == beta) & (original_summary.predictor == predictor)
        ]
        counts.append(
            dict(
                beta=beta,
                predictor=predictor,
                target=target,
                original=int((old[target + "__accuracy_25pct"] >= 0.8).sum()),
                wide=int((g.accuracy >= 0.8).sum()),
            )
        )
    bound_audit["recovery_cell_counts"] = counts
    (DEST / "bounds_audit.json").write_text(json.dumps(bound_audit, indent=2))
    summaries = []
    decisions = []
    for edge in EDGES:
        index = 15 if edge.endswith("high") else 0
        edge_base = (
            base[base.depth_index == index]
            if edge.startswith("distance")
            else base[base.half_index == index]
        )
        summaries.append(summary(edge_base, edge, 0))
        streak = 0
        for level in range(1, 7):
            Parallel(n_jobs=4)(delayed(extension)(s, edge, level) for s in SOURCES)
            frame = pd.concat(
                [pd.read_parquet(DEST / edge / f"level{level}_{s}.parquet") for s in SOURCES],
                ignore_index=True,
            )
            tab = summary(frame, edge, level)
            summaries.append(tab)
            low = bool(tab.accuracy.max() <= 0.1 and tab.transition_fraction.max() <= 0.01)
            streak = streak + 1 if low else 0
            decision = dict(
                edge=edge,
                level=level,
                max_accuracy=float(tab.accuracy.max()),
                max_transition_fraction=float(tab.transition_fraction.max()),
                low_tail=low,
                consecutive_low_levels=streak,
                closed=streak >= 2,
            )
            decisions.append(decision)
            pd.concat(summaries, ignore_index=True).to_csv(DEST / "summary.csv", index=False)
            (DEST / "decisions.json").write_text(json.dumps(decisions, indent=2))
            print("DECISION", json.dumps(decision), flush=True)
            if streak >= 2:
                break
    status = {
        edge: (
            "closed_operationally"
            if [d for d in decisions if d["edge"] == edge][-1]["closed"]
            else "unresolved_at_cap"
        )
        for edge in EDGES
    }
    (DEST / "audit.json").write_text(
        json.dumps(
            dict(
                status="passed",
                edge_status=status,
                rate_bounds=RATE_BOUNDS,
                bounds_audit=bound_audit,
                original_fits_unchanged=all(
                    digest(source(s) / "fits.parquet")
                    == inputs[str((source(s) / "fits.parquet").relative_to(ROOT))]
                    for s in SOURCES
                ),
                total_new_extension_fits=sum(19200 // 2 for _ in decisions),
                decisions=decisions,
            ),
            indent=2,
        )
    )
    print("FINISHED", status, flush=True)


if __name__ == "__main__":
    main()

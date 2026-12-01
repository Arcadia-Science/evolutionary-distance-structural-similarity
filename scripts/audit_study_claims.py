"""Read-only audit of frozen claims and replication; no new fits or experiments."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from twilight_zone_explorer.config import SweepConfig
from twilight_zone_explorer.rng import derive_seed, spawn
from twilight_zone_explorer.substitution import build_Q

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/study_consolidation"
CHECKS = {}
INPUTS = {}


def read(name):
    p = ROOT / name
    INPUTS[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-14, equal_nan=True)


def root_hash(seed):
    rng = np.random.default_rng(int(seed))
    rng.gamma(shape=1.0, scale=1.0, size=300)
    root = rng.choice(20, size=300, p=build_Q("WAG")[1]).astype(np.int8)
    return hashlib.sha256(root.tobytes()).hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    summary = read("results/dense_topology/summary.csv")
    count_table = read("results/dense_topology/recovery_cell_counts.csv")
    seed_rows = []
    for label in summary.source.unique():
        folder = "results/dense_core" if label == "core" else f"results/dense_topology/{label}"
        cfg = SweepConfig.model_validate(
            yaml.safe_load((ROOT / folder / "config.resolved.yaml").read_text())["config"]
        )
        assert cfg.substitution.matrix == "WAG"
        assert cfg.substitution.gamma_alpha == [1.0] and cfg.substitution.p_inv == [0.0]
        assert cfg.substitution.seq_length == [300]
        fits = read(folder + "/fits.parquet")
        budgets = read(folder + "/budgets.parquet").sort_values(["parent_id", "half_index"])
        pairs = read(folder + "/pairs.parquet").sort_values(["parent_id", "tip_i", "tip_j"])
        assert len(fits) == 25600 and len(budgets) == 12800 and len(pairs) == 396800
        assert not fits.duplicated(["parent_id", "half_index", "predictor"]).any()
        assert fits.groupby(["cell_id", "predictor"]).replicate.nunique().eq(50).all()
        for col in ["tree_distance_hash", "identity_hash", "noise_hash"]:
            assert fits.groupby("parent_id")[col].nunique().eq(1).all()
        assert fits.groupby(["parent_id", "half_index"]).response_hash.nunique().eq(1).all()
        parents = fits.drop_duplicates("parent_id")
        for column in ["tree_distance_hash", "identity_hash", "noise_hash"]:
            assert parents.groupby("depth_index")[column].nunique().eq(50).all()
        params = pd.DataFrame([json.loads(x) for x in fits.fitted_params])
        true_k = np.log(2) / fits.half_distance.to_numpy()
        errors = dict(
            k=(params.k.to_numpy() - true_k) / true_k,
            S_inf=(params.S_inf.to_numpy() - 0.6) / 0.6,
            slope=(params.k.to_numpy() * params.S_inf.to_numpy() - 0.6 * true_k) / (0.6 * true_k),
        )
        expected = summary[summary.source == label].set_index(["cell_id", "predictor"])
        outcomes = {}
        for target, error in errors.items():
            close(error, fits[f"target__{target}__relative_error"])
            for tolerance in [10, 25, 50]:
                ok = np.isfinite(error) & (abs(error) <= tolerance / 100) & fits.converged
                score = fits.assign(ok=ok).groupby(["cell_id", "predictor"]).ok.mean()
                close(score, expected.loc[score.index, f"{target}__accuracy_{tolerance}pct"])
                if tolerance == 25:
                    outcomes[target] = ok
        both = outcomes["k"] & outcomes["S_inf"]
        close(both, fits.both_parameters_25pct)
        score = fits.assign(ok=both).groupby(["cell_id", "predictor"]).ok.mean()
        close(score, expected.loc[score.index, "both__accuracy_25pct"])
        d = pairs.true_distance.to_numpy().reshape(800, 496)
        h = budgets.half_distance.to_numpy().reshape(800, 16)
        clean = 0.6 * (1 - np.exp(-np.log(2) * d[:, None, :] / h[:, :, None]))
        square = (clean - clean.mean(axis=2, keepdims=True)) ** 2
        for basis in ["observed", "expected"]:
            q = pairs[basis + "_identity"].to_numpy().reshape(800, 496)
            prefix = f"identity__{basis}__"
            close(square.mean(axis=2).ravel(), budgets[prefix + "V_total"])
            masks = dict(daylight=q > 0.35, twilight=(q >= 0.2) & (q <= 0.35), midnight=q < 0.2)
            for zone, mask in masks.items():
                close(
                    (square * mask[:, None, :]).mean(axis=2).ravel(), budgets[prefix + zone + "__V"]
                )
        # Root-sequence diversity is reconstructed from the actual simulator RNG order.
        for depth in range(16):
            for rep in range(50):
                effective = int(
                    spawn(cfg.seed_hash, depth, rep, "sequences").integers(1, 2**31 - 1)
                )
                seed_rows.append(
                    dict(
                        stage="dense",
                        condition=f"{label}:{depth}",
                        replicate=rep,
                        topology_seed=derive_seed(cfg.seed_hash, depth, rep, "topology"),
                        sequence_seed=effective,
                        root_hash=root_hash(effective),
                    )
                )
        # Known-alignment descriptive summaries: independent family aggregation.
        base = read(f"results/grouping_baseline/budgets_{label}.parquet")
        assert base.groupby(["cell_id", "threshold"]).parent_id.nunique().eq(50).all()
        close(base.V_all, base.V_retained + base.V_lost)
        expected_base = read("results/grouping_baseline/summary.csv")
        expected_base = expected_base[expected_base.source == label].set_index(
            ["cell_id", "threshold"]
        )
        for metric in [
            "V_all",
            "V_retained",
            "retained_variance_share",
            "pair_retention",
            "mean_separation_all",
            "mean_separation_retained",
        ]:
            means = base.groupby(["cell_id", "threshold"])[metric].mean()
            close(means, expected_base.loc[means.index, metric])
        print(f"Checked dense fits, all variance budgets and family means: {label}", flush=True)
    for row in count_table.itertuples():
        g = summary[(summary.beta == row.beta) & (summary.predictor == row.predictor)]
        for target in ["slope", "k", "S_inf", "both"]:
            assert getattr(row, target) == int((g[target + "__accuracy_25pct"] >= 0.8).sum())
    CHECKS.update(
        dense_fits=153600,
        dense_structural_budgets=76800,
        dense_independent_families=4800,
        dense_families_per_condition=50,
        baseline_family_budgets=460800,
    )
    seeds = read("results/mixed_family_confirmation/seed_plan.csv")
    assert len(seeds) == 4500
    for row in seeds.itertuples():
        seed_rows.append(
            dict(
                stage="confirmation",
                condition=f"{row.cell}:{row.family}",
                replicate=row.replicate,
                topology_seed=row.topology,
                sequence_seed=row.sequences,
                root_hash=root_hash(row.sequences),
            )
        )
    sr = pd.DataFrame(seed_rows)
    for _, g in sr.groupby(["stage", "condition"]):
        assert len(g) == 50
        assert g.replicate.nunique() == 50
        assert g.sequence_seed.nunique() == 50 and g.topology_seed.nunique() == 50
        assert g.root_hash.nunique() == 50
    sr.to_csv(DEST / "replicate_seed_checks.csv", index=False)
    CHECKS["conditions_with_50_distinct_starting_sequences"] = sr.groupby(
        ["stage", "condition"]
    ).ngroups
    scores = read("results/mixed_family_confirmation/scores.csv")
    assert scores.groupby("cell").replicate.nunique().eq(50).all()
    raw_budget = read("results/mixed_family_confirmation/budgets.parquet")
    close(raw_budget.V_all, raw_budget.V_retained + raw_budget.V_lost)
    reconstructed = 0
    for row in scores.itertuples():
        p = read(
            f"results/mixed_family_confirmation/cell{row.cell}_rep{row.replicate}/target_pairs.parquet"
        )
        assert len(p) == 496
        close(p.retained.mean(), row.target_pair_retention)
        for zone in ["daylight", "twilight", "midnight"]:
            m = p.identity_band == zone
            assert m.sum() == getattr(row, zone + "_pairs")
            assert (m & p.retained).sum() == getattr(row, zone + "_retained")
        b = raw_budget[(raw_budget.cell == row.cell) & (raw_budget.replicate == row.replicate)]
        for br in b.itertuples():
            y = 0.6 * (1 - np.exp(-np.log(2) * p.true_distance.to_numpy() / br.half_distance))
            if br.response == "noisy":
                y = np.clip(y + 0.02 * p.standard_noise.to_numpy(), 0, 1)
            else:
                assert br.response == "clean"
            mask = (
                p.retained.to_numpy() if br.grouping == "mmseqs" else p.baseline_retained.to_numpy()
            )
            sq = (y - y.mean()) ** 2
            close(
                [sq.mean(), sq[mask].sum() / 496, sq[~mask].sum() / 496],
                [br.V_all, br.V_retained, br.V_lost],
            )
            reconstructed += 1
    CHECKS.update(
        confirmation_collections=450,
        confirmation_budgets=reconstructed,
        false_joins=int(scores.false_joined_pairs.sum()),
        grouped_pairs=int(scores.predicted_joined_pairs.sum()),
    )
    # Accuracy and coverage are different endpoints; rederive the quoted early probe.
    probe = read("results/stage_a_precision/fits.parquet")
    coverage = []
    for depth, g in probe.groupby("mean_pw_distance"):
        assert len(g) == 50 and g.replicate.nunique() == 50
        truth = g["target__slope__truth"].to_numpy()
        estimate = g["target__slope__estimate"].to_numpy()
        lo, hi = g["target__slope__ci_lo"].to_numpy(), g["target__slope__ci_hi"].to_numpy()
        available = np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
        covers = available & (lo <= truth) & (truth <= hi)
        corrected = np.zeros(50, dtype=bool)
        for fold in [0, 1]:
            test = g.replicate.to_numpy() % 2 == fold
            bias = (estimate - truth)[~test].mean()
            corrected[test] = (
                available[test]
                & (lo[test] - bias <= truth[test])
                & (truth[test] <= hi[test] - bias)
            )
        coverage.append(
            dict(
                depth=depth,
                n=50,
                original=covers.mean(),
                corrected=corrected.mean(),
                slope_accuracy=((abs(estimate - truth) <= 0.25 * abs(truth)) & g.converged).mean(),
                both_accuracy=g.param_recovered.mean(),
            )
        )
    c = pd.DataFrame(coverage)
    diagnosis = read("results/interval_diagnosis/summary.csv").sort_values("depth")
    close(c.original, diagnosis.original_coverage)
    close(c.corrected, diagnosis.corrected_coverage_descriptive)
    c.to_csv(DEST / "interval_checks.csv", index=False)
    CHECKS["precision_probe"] = coverage
    length = read("results/length_controls/fits.parquet")
    assert (
        length.groupby(["cell_id", "seq_length_actual", "predictor"])
        .replicate.nunique()
        .eq(150)
        .all()
    )
    assert length.groupby(["cell_id", "replicate"]).tree_distance_hash.nunique().eq(1).all()
    assert length.groupby(["cell_id", "replicate"]).response_hash.nunique().eq(1).all()
    CHECKS["length_independent_families_per_condition"] = 150
    # Verify preserved audits and family weighting without rerunning interventions.
    for folder, key in [
        ("mixed_family_confirmation", "input_hashes"),
        ("matched_removal", "output_hashes"),
        ("nested_sampling", "output_hashes"),
        ("sampling_search_rerun", "hashes"),
    ]:
        path = ROOT / "results" / folder / "audit.json"
        audit = json.loads(path.read_text())
        assert audit["status"] == "passed"
        for name, expected in audit[key].items():
            assert hashlib.sha256((path.parent / name).read_bytes()).hexdigest() == expected
    draws = read("results/nested_sampling/draws.parquet")
    assert draws.groupby(["cell", "replicate", "size", "half_distance"]).draw.nunique().eq(20).all()
    grouped = draws.groupby(["cell", "replicate", "draw", "size", "half_distance"])
    close(grouped.pair_fraction.sum(), 1.0)
    close(grouped.V_contribution.sum(), grouped.V_total.first())
    key = ["cell", "size", "half_distance", "category"]
    family = draws.groupby(key + ["replicate"])[
        ["pair_fraction", "V_contribution", "variance_share", "newly_separated_of_sampled"]
    ].mean()
    assert family.reset_index().groupby(key).replicate.nunique().eq(50).all()
    ns = read("results/nested_sampling/summary.csv").set_index(key)
    means = family.groupby(level=key).mean()
    for metric in means:
        close(means[metric], ns.loc[means.index, metric])
    eligibility = read("results/matched_removal/eligibility.csv")
    CHECKS["critical_families"] = int(eligibility.eligible.sum())
    CHECKS["random_single_loss_risk"] = float(eligibility.candidates.sum() / 14400)
    thin = ns.reset_index()
    thin = thin[(thin["size"] == 8) & (thin.category == "newly_separated")]
    CHECKS["extra_disconnection_among_8_survivors_range"] = [
        float(thin.newly_separated_of_sampled.min()),
        float(thin.newly_separated_of_sampled.max()),
    ]
    rerun = read("results/sampling_search_rerun/scores.csv")
    assert rerun.groupby(["cell", "size"]).replicate.nunique().eq(5).all()
    assert len(rerun) == 90
    assert (rerun[["edges_gained", "edges_lost", "collection_pairs_changed"]] == 0).all().all()
    CHECKS.update(
        nested_independent_families_per_condition=50,
        nested_draws_per_family=20,
        search_check_families_per_condition=5,
        search_reruns=90,
    )
    (DEST / "claim_audit.json").write_text(
        json.dumps(
            dict(
                status="passed",
                checks=CHECKS,
                input_hashes=INPUTS,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )
    print(json.dumps(CHECKS, indent=2))


if __name__ == "__main__":
    main()

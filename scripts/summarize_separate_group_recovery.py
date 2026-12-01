"""Family-balanced recovery, availability and conditional group dispersion."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from group_summary_parallel import summarize_frames
from summarize_sampling_recovery import bootstrap_summary

from twilight_zone_explorer.grouping_paths import POOLED, SEPARATE, design_counts

ROOT = Path(__file__).resolve().parents[1]


FOLDER = SEPARATE


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def conditional_summary(frame, metrics, draws=2000):
    """Use the same finite families for each mean and its stratified bootstrap.

    Eligibility is metric-specific and held fixed within each design cell. Cells
    without an eligible family contribute neither a value nor bootstrap weight.
    """
    rows = []
    rng = np.random.default_rng(20260919)
    for (size, predictor), g in frame.groupby(["size", "predictor"]):
        g = g.sort_values(["cell", "replicate"])
        for metric in metrics:
            eligible = g[np.isfinite(g[metric].to_numpy(float))]
            x = eligible[metric].to_numpy(float)
            if len(x):
                weights = np.zeros((draws, len(x)))
                for cell in eligible.cell.unique():
                    ix = np.flatnonzero(eligible.cell.to_numpy() == cell)
                    weights[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), draws)
                boot = weights @ x / len(x)
                lo, hi = np.quantile(boot, [0.025, 0.975])
            else:
                lo, hi = np.nan, np.nan
            rows.append(
                dict(
                    size=size,
                    predictor=predictor,
                    metric=metric,
                    mean=float(x.mean()) if len(x) else np.nan,
                    low=lo,
                    high=hi,
                    eligible_families=len(x),
                    bootstrap_draws_with_data=draws if len(x) else 0,
                )
            )
    return pd.DataFrame(rows)


def main():
    cells, replicates, planned = design_counts()
    audit = json.loads((FOLDER / "audit.json").read_text())
    assert audit["complete"] and audit["families"] == planned
    frames = []
    for e in audit["families_audited"]:
        p = FOLDER / f'cell{e["cell"]}_rep{e["replicate"]}.parquet'
        assert digest(p) == e["sha256"]
        frames.append(pd.read_parquet(p))
    raw = pd.concat(frames, ignore_index=True)
    design = raw[["cell", "beta", "mean_pw_distance"]].drop_duplicates()
    assert len(design) == cells
    print(f"Loaded {len(raw):,} group fit records; summarising family draws.", flush=True)
    draw = summarize_frames(frames, jobs=4)
    metrics = [
        c
        for c in draw
        if c not in ["cell", "replicate", "size", "draw", "half_distance", "predictor"]
    ]
    family = draw.groupby(
        ["cell", "replicate", "size", "half_distance", "predictor"], as_index=False
    )[metrics].mean()
    family.to_csv(FOLDER / "families.csv", index=False)
    # Within-family dispersion is missing when fewer than two groups can be fitted.
    # Keep availability rates in the unconditional outcome summaries.
    conditional = [
        c
        for c in metrics
        if c.endswith("_sd") or c.endswith("_rmse") or c == "between_outside_fraction"
    ]
    unconditional = [c for c in metrics if c not in conditional]
    pooled = family.groupby(["cell", "replicate", "size", "predictor"], as_index=False)[
        metrics
    ].mean()
    overall = bootstrap_summary(pooled, ["size", "predictor"], unconditional)
    overall.to_csv(FOLDER / "summary.csv", index=False)
    conditional_summary(pooled, conditional).to_csv(
        FOLDER / "conditional_diagnostics.csv", index=False
    )
    bybeta = []
    for beta, g in pooled.merge(design, on="cell").groupby("beta"):
        bybeta.append(bootstrap_summary(g, ["size", "predictor"], unconditional).assign(beta=beta))
    pd.concat(bybeta, ignore_index=True).to_csv(FOLDER / "beta_summary.csv", index=False)
    family.groupby(["cell", "size", "half_distance", "predictor"], as_index=False)[
        metrics
    ].mean().merge(design, on="cell").to_csv(FOLDER / "conditions.csv", index=False)
    # Matched differences: separately fitted group-average success minus pooled/all-pair success.
    oldfile = POOLED / "families.csv"
    oldaudit = json.loads((POOLED / "summary-audit.json").read_text())
    assert digest(oldfile) == oldaudit["outputs"]["families.csv"]
    old = pd.read_csv(oldfile)
    comparisons = []
    for stage in ["sampled", "grouped"]:
        joined = family.merge(
            old[old.stage == stage],
            on=["cell", "replicate", "size", "half_distance", "predictor"],
            validate="one_to_one",
        )
        for weighting in ["group", "protein"]:
            for target in ["initial", "whole"]:
                joined[target + "_difference"] = (
                    joined[f"{target}_{weighting}_success"] - joined[target + "_success"]
                )
            j = joined.groupby(["cell", "replicate", "size", "predictor"], as_index=False)[
                ["initial_difference", "whole_difference"]
            ].mean()
            comparisons.append(
                bootstrap_summary(
                    j, ["size", "predictor"], ["initial_difference", "whole_difference"]
                ).assign(comparator=stage, weighting=weighting)
            )
    pd.concat(comparisons, ignore_index=True).to_csv(FOLDER / "paired_contrasts.csv", index=False)
    # Full-family distributions: every individual group, all timings/predictors, including failures.
    full = raw[raw["size"] == 32].copy()
    full.to_csv(FOLDER / "full_groups.csv", index=False)
    selections = []
    group_design = full[
        (full.half_distance == full.half_distance.min()) & (full.predictor == "true")
    ]
    for cell in design[design.beta == 0].sort_values("mean_pw_distance").cell:
        g = group_design[group_design.cell == cell]
        counts = g.groupby("replicate").agg(
            n_groups=("group_id", "size"),
            n_size_eligible=("n_proteins", lambda x: int((x >= 3).sum())),
        )
        eligible = counts[counts.n_size_eligible >= 2]
        rep = (
            int(eligible.index.min())
            if len(eligible)
            else int(
                counts.sort_values(
                    ["n_size_eligible", "n_groups"], ascending=False, kind="stable"
                ).index[0]
            )
        )
        selections.append(
            dict(
                cell=int(cell),
                replicate=rep,
                selection="first with >=2 groups of >=3 proteins"
                if len(eligible)
                else "most size-eligible groups; then most groups; then first replicate",
                **counts.loc[rep].to_dict(),
            )
        )
    (FOLDER / "examples.json").write_text(json.dumps(selections, indent=2) + "\n")
    raw.groupby(["size", "predictor", "status"]).size().rename(
        "group_fit_records"
    ).reset_index().to_csv(FOLDER / "fit_status.csv", index=False)
    # Group-count summaries have no artificial repetition across structural timings/predictors.
    one = draw[(draw.half_distance == draw.half_distance.min()) & (draw.predictor == "true")]
    one.groupby(["cell", "replicate", "size"], as_index=False)[
        ["n_groups", "singleton_group_fraction", "singleton_protein_fraction"]
    ].mean().merge(design, on="cell").to_csv(FOLDER / "grouping_families.csv", index=False)
    outputs = {p.name: digest(p) for p in sorted(FOLDER.glob("*.csv"))}
    (FOLDER / "summary-audit.json").write_text(
        json.dumps(
            dict(
                status="passed",
                families=planned,
                input_audit_sha256=digest(FOLDER / "audit.json"),
                old_summary_audit_sha256=digest(POOLED / "summary-audit.json"),
                script_sha256=digest(Path(__file__)),
                summary_workers=4,
                summary_helper_sha256=digest(Path(__file__).with_name("group_summary_parallel.py")),
                bootstrap_draws=2000,
                bootstrap_seed=20260919,
                conditional_bootstrap="finite families only; eligibility fixed within each cell",
                group_fit_records=len(raw),
                family_draw_records=len(draw),
                outputs=outputs,
                example_selection_sha256=digest(FOLDER / "examples.json"),
            ),
            indent=2,
        )
        + "\n"
    )
    print(overall.query("size==32").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

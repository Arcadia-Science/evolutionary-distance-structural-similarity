"""Family-clustered summaries of paired sampling and grouping recovery."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.grouping_paths import POOLED, design_counts

ROOT = Path(__file__).resolve().parents[1]


KEYS = ["size", "half_distance", "predictor", "stage"]
METRICS = ["initial_success", "whole_success", "converged", "n_pairs", "at_bound"]
FOLDER = POOLED


def family_means(data):
    """Average repeated draws before treating independent families as replicates."""
    return data.groupby(["cell", "replicate", *KEYS], as_index=False)[METRICS].mean()


def paired_losses(families):
    index = ["cell", "replicate", "size", "half_distance", "predictor"]
    targets = ["initial_success", "whole_success"]
    baseline = families[families.stage == "full"].drop(columns=["size", "stage"])
    sampled = families[families.stage == "sampled"].set_index(index)[targets]
    grouped = families[families.stage == "grouped"].set_index(index)[targets]
    full = (
        sampled.reset_index()[index]
        .merge(
            baseline, on=["cell", "replicate", "half_distance", "predictor"], validate="many_to_one"
        )
        .set_index(index)[targets]
    )
    frames = []
    for name, difference in [
        ("sampling_loss", full - sampled),
        ("grouping_loss", sampled - grouped),
        ("total_loss", full - grouped),
    ]:
        frames.append(difference.reset_index().assign(contrast=name))
    return pd.concat(frames, ignore_index=True)


def bootstrap_summary(frame, keys, metrics, draws=2000, seed=20260919):
    """Resample whole families within design cells, preserving every paired outcome."""
    wide = frame.set_index(["cell", "replicate", *keys])[metrics].unstack(keys).sort_index()
    assert not wide.isna().any().any()
    values = wide.to_numpy(float)
    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(wide)))
    cells = wide.index.get_level_values("cell").to_numpy()
    for cell in np.unique(cells):
        idx = np.flatnonzero(cells == cell)
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), draws)
    boots = weights @ values / len(wide)
    low, high = np.quantile(boots, [0.025, 0.975], axis=0)
    records = []
    for column, mean, lo, hi in zip(wide.columns, values.mean(axis=0), low, high, strict=True):
        records.append(
            dict(zip(["metric", *keys], column, strict=True))
            | {"mean": mean, "low": lo, "high": hi, "families": len(wide)}
        )
    return pd.DataFrame(records)


def main():
    cells, replicates, planned = design_counts()
    audit = json.loads((FOLDER / "audit.json").read_text())
    assert audit["complete"] and audit["status"] == "passed" and audit["families"] == planned
    frames = []
    for entry in audit["families_audited"]:
        path = FOLDER / f"cell{entry['cell']}_rep{entry['replicate']}.parquet"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        frames.append(pd.read_parquet(path))
    raw = pd.concat(frames, ignore_index=True)
    assert len(raw) == planned * 738
    # Check continuous estimates too, not merely their thresholded verdicts.
    compare = ["amplitude", "rate", "sse", "mask_hash", "response_hash"]
    baseline_keys = ["cell", "replicate", "half_distance", "predictor"]
    full = raw[raw.stage == "full"].set_index(baseline_keys)[compare].sort_index()
    sampled = raw[(raw.stage == "sampled") & (raw["size"] == 32)]
    pd.testing.assert_frame_equal(full, sampled.set_index(baseline_keys)[compare].sort_index())
    families = family_means(raw)
    families.to_csv(FOLDER / "families.csv", index=False)
    losses = paired_losses(families)
    losses.to_csv(FOLDER / "paired_families.csv", index=False)
    # At n=32, sampling is exactly the full-family control for every family and timing.
    assert (
        losses[(losses.contrast == "sampling_loss") & (losses["size"] == 32)][
            ["initial_success", "whole_success"]
        ]
        .eq(0)
        .all()
        .all()
    )
    condition = families.groupby(["cell", *KEYS], as_index=False)[METRICS].mean()
    design = raw[["cell", "beta", "mean_pw_distance"]].drop_duplicates()
    assert len(design) == cells and design.cell.is_unique
    condition.merge(design, on="cell", validate="many_to_one").to_csv(
        FOLDER / "conditions.csv", index=False
    )
    # Pool the three timings equally within each independent family; do not triple n.
    pooled = families.groupby(["cell", "replicate", "size", "predictor", "stage"], as_index=False)[
        METRICS
    ].mean()
    summary = bootstrap_summary(pooled, ["size", "predictor", "stage"], METRICS)
    summary.to_csv(FOLDER / "summary.csv", index=False)
    by_beta = []
    for beta, group in pooled.merge(design, on="cell", validate="many_to_one").groupby("beta"):
        assert group[["cell", "replicate"]].drop_duplicates().shape[0] == planned // 3
        by_beta.append(
            bootstrap_summary(group, ["size", "predictor", "stage"], METRICS).assign(beta=beta)
        )
    pd.concat(by_beta, ignore_index=True).to_csv(FOLDER / "beta_summary.csv", index=False)
    pooled_losses = losses.groupby(
        ["cell", "replicate", "size", "predictor", "contrast"], as_index=False
    )[["initial_success", "whole_success"]].mean()
    contrasts = bootstrap_summary(
        pooled_losses, ["size", "predictor", "contrast"], ["initial_success", "whole_success"]
    )
    contrasts.to_csv(FOLDER / "contrasts.csv", index=False)
    # Condition/timing-specific paired contrasts expose heterogeneity hidden by pooling.
    detailed = []
    for cell, group in losses.groupby("cell"):
        detailed.append(
            bootstrap_summary(
                group,
                ["size", "half_distance", "predictor", "contrast"],
                ["initial_success", "whole_success"],
            ).assign(cell=cell)
        )
    pd.concat(detailed, ignore_index=True).merge(design, on="cell", validate="many_to_one").to_csv(
        FOLDER / "condition_contrasts.csv", index=False
    )
    raw.groupby(["stage", "size", "predictor", "status"]).size().rename(
        "fit_records"
    ).reset_index().to_csv(FOLDER / "fit_status.csv", index=False)
    outputs = [
        "families.csv",
        "paired_families.csv",
        "conditions.csv",
        "summary.csv",
        "beta_summary.csv",
        "contrasts.csv",
        "condition_contrasts.csv",
        "fit_status.csv",
    ]
    (FOLDER / "summary-audit.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "families": planned,
                "fit_records": len(raw),
                "bootstrap_draws": 2000,
                "bootstrap_seed": 20260919,
                "strata": f"{cells} beta-by-distance cells; whole families resampled",
                "input_audit_sha256": hashlib.sha256(
                    (FOLDER / "audit.json").read_bytes()
                ).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "outputs": {
                    name: hashlib.sha256((FOLDER / name).read_bytes()).hexdigest()
                    for name in outputs
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(contrasts[(contrasts["size"] == 8)].to_string(index=False))


if __name__ == "__main__":
    main()

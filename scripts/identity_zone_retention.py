"""Partition saved structural-variation budgets by identity band and grouping retention.

Exploratory reanalysis; no new simulations or search runs. Contributions use the
full target family's mean and denominator, so the six categories add to its
variance. Families, not pairs, are the independent units of summarization.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.grouping_paths import BASE, SOURCE, design_counts

ROOT = Path(__file__).resolve().parents[1]
DEST = BASE / "identity_zone_retention"


def main():
    cells, replicates, planned = design_counts()
    budgets = pd.read_parquet(SOURCE / "budgets.parquet")
    budgets = budgets[budgets.grouping == "mmseqs"]
    assert len(budgets) == planned * 6
    rows = []
    hashes = {}
    for (cell, replicate), group in budgets.groupby(["cell", "replicate"]):
        path = SOURCE / f"cell{cell}_rep{replicate}/target_pairs.parquet"
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        pairs = pd.read_parquet(path)
        assert len(pairs) == 496
        q = pairs.known_alignment_identity.to_numpy()
        masks = {"daylight": q > 0.35, "twilight": (q >= 0.2) & (q <= 0.35), "midnight": q < 0.2}
        assert np.all(sum(masks.values()) == 1)
        kept = pairs.retained.to_numpy(dtype=bool)
        for b in group.itertuples():
            difference = -0.6 * np.expm1(
                -np.log(2) * pairs.true_distance.to_numpy() / b.half_distance
            )
            if b.response == "noisy":
                difference = np.clip(difference + 0.02 * pairs.standard_noise.to_numpy(), 0, 1)
            else:
                assert b.response == "clean"
            tm = 1 - difference
            squared = (tm - tm.mean()) ** 2
            total = squared.mean()
            np.testing.assert_allclose(total, b.V_all, rtol=1e-10, atol=1e-16)
            np.testing.assert_allclose(
                squared[kept].sum() / 496, b.V_retained, rtol=1e-10, atol=1e-16
            )
            parts = []
            for zone, mask in masks.items():
                available = squared[mask & kept].sum() / 496
                lost = squared[mask & ~kept].sum() / 496
                amount = available + lost
                parts.extend([available, lost])
                rows.append(
                    dict(
                        cell=cell,
                        replicate=replicate,
                        beta=b.beta,
                        mean_pw_distance=b.mean_pw_distance,
                        half_distance=b.half_distance,
                        response=b.response,
                        zone=zone,
                        pairs=int(mask.sum()),
                        pair_share=mask.mean(),
                        retained_pairs=int((mask & kept).sum()),
                        pair_retention=(mask & kept).sum() / mask.sum() if mask.any() else np.nan,
                        total_variance=total,
                        zone_variance=amount,
                        retained_variance=available,
                        lost_variance=lost,
                        zone_share=amount / total if total > 0 else np.nan,
                        lost_total_share=lost / total if total > 0 else np.nan,
                        lost_zone_share=lost / amount if amount > 0 else np.nan,
                    )
                )
            np.testing.assert_allclose(sum(parts), total, rtol=1e-12, atol=1e-16)
    frame = pd.DataFrame(rows)
    keys = ["cell", "beta", "mean_pw_distance", "half_distance", "response", "zone"]
    metrics = [c for c in frame if c not in keys + ["replicate"]]
    summary = frame.groupby(keys)[metrics].agg(["mean", "std", "count"]).reset_index()
    summary.columns = ["_".join(x).rstrip("_") for x in summary.columns]
    assert frame.groupby(keys).size().eq(replicates).all()
    DEST.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DEST / "family_budgets.csv", index=False)
    summary.to_csv(DEST / "summary.csv", index=False)
    for path in [SOURCE / "budgets.parquet", Path(__file__)]:
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (DEST / "provenance.json").write_text(
        json.dumps(
            dict(
                analysis="Exploratory identity-band partition of frozen MMseqs2 retention budgets",
                independent_collections=planned,
                families_per_condition=replicates,
                identity_bands="daylight q>0.35; twilight 0.20<=q<=0.35; midnight q<0.20",
                denominator="496 pairs; full-family mean for all squared deviations",
                aggregation=(
                    "Mean of family-specific amounts and ratios; " "count excludes undefined ratios"
                ),
                checks=(
                    "All clean/noisy totals and retained contributions match saved budgets; "
                    "bands partition pairs"
                ),
                sha256=hashes,
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {len(frame)} family-band budgets and {len(summary)} summaries to {DEST}")


if __name__ == "__main__":
    main()

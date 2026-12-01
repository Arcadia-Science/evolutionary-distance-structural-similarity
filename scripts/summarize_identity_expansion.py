"""Export numerical quantities used to describe the expanded grouping experiment."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.grouping_paths import (
    BASE,
    NESTED,
    POOLED,
    SEPARATE,
    SOURCE,
    design_counts,
)
from twilight_zone_explorer.mixed_families import digest, save_json


def main():
    _, _, planned = design_counts()
    inputs = []

    def read(folder, name):
        path = folder / name
        inputs.append(path)
        return pd.read_csv(path)

    records = []

    def add(key, value, description):
        records.append(dict(key=key, value=float(value), description=description))

    add("families", planned, "Independent target families")
    scores = read(SOURCE, "scores.csv")
    families = read(SEPARATE, "families.csv")
    full = families[(families["size"] == 32) & (families.predictor == "inferred")]
    averaged = full.groupby(["cell", "replicate"]).mean(numeric_only=True)
    eligible = averaged[averaged.between_clean_rmse.notna()]
    add(
        "between_error_families", len(eligible), "Families with usable fits and omitted-pair errors"
    )
    for metric in ["local_clean_rmse", "between_clean_rmse", "between_outside_fraction"]:
        add(
            "matched_" + metric,
            eligible[metric].mean(),
            "Same eligible families; timings averaged within family, then families equally",
        )
    # At n=32 all draws have identical membership. Fit availability is repeated across h.
    add(
        "multiple_fitted_groups_families",
        int((averaged.multiple_fitted_groups > 0).sum()),
        "Families supplying >=2 usable group fits for at least one structural timing",
    )
    # Match the separate-group diagnostic figure: beta=0, middle timing, all proteins.
    metadata = scores[["cell", "beta"]].drop_duplicates()
    reference = full.merge(metadata, on="cell", validate="many_to_one")
    reference = reference[
        np.isclose(reference.beta, 0) & np.isclose(reference.half_distance, 10**0.6)
    ]
    assert not reference.duplicated(["cell", "replicate"]).any()
    reference_eligible = reference[reference.between_clean_rmse.notna()]
    add("reference_families", len(reference), "beta=0, h=3.9810717055, n=32, sequence distances")
    add(
        "reference_between_error_families",
        len(reference_eligible),
        "Reference families with usable fits and omitted-pair errors",
    )
    for metric in ["local_clean_rmse", "between_clean_rmse", "between_outside_fraction"]:
        add(
            "reference_matched_" + metric,
            reference_eligible[metric].mean(),
            "Same eligible reference families, each weighted equally; "
            "no averaging across beta or h",
        )
    add(
        "reference_multiple_fitted_groups_families",
        (reference.multiple_fitted_groups > 0).sum(),
        "Reference families supplying at least two usable group fits",
    )
    nested = read(NESTED, "summary.csv")
    unique = nested[["cell", "size", "newly_separated_of_sampled"]].drop_duplicates()
    add(
        "additional_disconnection_min",
        unique.newly_separated_of_sampled.min(),
        "Condition/sample-size means; fraction of surviving pairs",
    )
    add(
        "additional_disconnection_max",
        unique.newly_separated_of_sampled.max(),
        "Condition/sample-size means; fraction of surviving pairs",
    )
    contrasts = read(POOLED, "condition_contrasts.csv")
    c = contrasts[
        (contrasts["size"] == 8)
        & (contrasts.predictor == "inferred")
        & (contrasts.contrast == "sampling_loss")
        & (contrasts.metric == "initial_success")
    ]
    add(
        "initial_sampling_loss_min", c["mean"].min(), "Across all depth/beta/timing conditions, n=8"
    )
    add(
        "initial_sampling_loss_max", c["mean"].max(), "Across all depth/beta/timing conditions, n=8"
    )
    path = POOLED / "audit.json"
    inputs.append(path)
    audits = json.loads(path.read_text())
    low_pairs = other_failure = 0
    for entry in audits["families_audited"]:
        path = POOLED / f"cell{entry['cell']}_rep{entry['replicate']}.parquet"
        inputs.append(path)
        assert digest(path) == entry["sha256"]
        frame = pd.read_parquet(
            path, columns=["size", "predictor", "stage", "half_distance", "n_pairs", "status"]
        )
        sub = frame[
            (frame["size"] == 8)
            & (frame.predictor == "inferred")
            & (frame.stage == "grouped")
            & np.isclose(frame.half_distance, 0.1)
        ]
        assert len(sub) == 20
        low_pairs += int((sub.n_pairs < 3).sum())
        other_failure += int(((frame.n_pairs >= 3) & (frame.status != "fitted")).sum())
    add(
        "grouped_eight_draws_below_three_pairs",
        low_pairs,
        "Count among 20 draws per family; counted once across timings/predictors",
    )
    add(
        "other_unfitted_records",
        other_failure,
        "Fit records with >=3 pairs that were not fitted; includes all repeated timings/predictors",
    )
    dest = BASE / "description_values"
    dest.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(dest / "values.csv", index=False)
    save_json(
        dest / "provenance.json",
        dict(
            inputs={str(p.relative_to(BASE)): digest(p) for p in inputs},
            script_sha256=digest(Path(__file__)),
            families=planned,
        ),
    )
    print(pd.DataFrame(records).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

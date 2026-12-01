"""Generate the fixed dense design, optionally auditing a historical pilot summary."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.substitution import expected_identity

DEST = Path("results/study_design")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-existing",
        type=Path,
        help="Optional historical pilot cell_summary.csv; not needed to generate the design",
    )
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    depths = np.geomspace(0.03, 120, 16)
    halves = np.geomspace(0.1, 100, 16)
    design = pd.DataFrame(
        [
            dict(
                status="proposed_not_run",
                depth_index=i,
                half_index=j,
                mean_pw_distance=d,
                half_distance=h,
                k=np.log(2) / h,
                expected_identity_at_half=float(expected_identity(h)),
                n_taxa=32,
                beta=0.0,
                seq_length=300,
                S_inf=0.6,
                sigma0=0.02,
                replicates_per_cell=50,
            )
            for i, d in enumerate(depths)
            for j, h in enumerate(halves)
        ]
    )
    design.to_csv(DEST / "proposed_core_grid.csv", index=False)
    if args.audit_existing is None:
        print(f"Generated {len(design)} fixed design cells in {DEST / 'proposed_core_grid.csv'}")
        return
    old = pd.read_csv(args.audit_existing)
    old["half_distance"] = np.log(2) / old.k
    existing = old[["mean_pw_distance", "half_distance"]].drop_duplicates()
    columns = [
        "cell_id",
        "n_taxa",
        "beta",
        "mean_pw_distance",
        "half_distance",
        "target__slope__accuracy_10pct",
        "target__slope__accuracy_25pct",
        "power_param_recovery",
    ]
    old[columns].to_csv(DEST / "existing_threshold_audit.csv", index=False)
    audit = dict(
        completed_depth_timing_points=len(existing),
        completed_cells=len(old),
        max_adjacent_depth_ratio=float(
            np.max(np.diff(np.log(sorted(old.mean_pw_distance.unique()))))
        ),
        proposed_core_cells=len(design),
        independent_sequence_families=16 * 50,
        response_datasets=16 * 16 * 50,
        fitted_arms=16 * 16 * 50 * 2,
        n_cells_slope_ge_80_at_10pct=int((old["target__slope__accuracy_10pct"] >= 0.8).sum()),
        n_cells_slope_ge_80_at_25pct=int((old["target__slope__accuracy_25pct"] >= 0.8).sum()),
        status="design_only_no_new_recovery_simulations",
    )
    # Store an actual multiplicative ratio, not the log-gap used to compute it.
    audit["max_adjacent_depth_ratio"] = float(np.exp(audit["max_adjacent_depth_ratio"]))
    (DEST / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

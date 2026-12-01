"""Small simulation-only interval calibration probe; not the Stage B sweep."""

from pathlib import Path

import pandas as pd

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.io import read_parquet
from twilight_zone_explorer.sweep import aggregate, run_sweep


def main():
    cfg = load_config("config/stage_a_precision.yaml")
    dest = run_sweep(cfg)
    _, path = aggregate(dest, cfg)
    power, _ = read_parquet(path)
    rows = []
    for _, row in power.iterrows():
        for target in ("slope", "k", "S_inf"):
            prefix = f"target__{target}__"
            result = dict(mean_pw_distance=row.mean_pw_distance, target=target)
            result.update(
                {key[len(prefix) :]: val for key, val in row.items() if key.startswith(prefix)}
            )
            rows.append(result)
    summary = pd.DataFrame(rows)
    summary.to_csv(Path(dest) / "precision_summary.csv", index=False)
    print(
        summary[
            [
                "mean_pw_distance",
                "target",
                "accuracy_25pct",
                "coverage_conditional",
                "coverage_wilson_lo",
                "coverage_wilson_hi",
                "mean_ci_width_conditional",
                "n_intervals",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

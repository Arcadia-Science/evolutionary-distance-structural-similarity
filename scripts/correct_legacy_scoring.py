"""Rescore archived general-sweep fits; retain their original parameter estimates."""

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from correct_review_results import DEST, ROOT, archive, digest

from twilight_zone_explorer.config import SweepConfig
from twilight_zone_explorer.scoring import aggregate_cell, classify_boundary, score_replicate
from twilight_zone_explorer.surfaces import build_surfaces, iso_power_horizons, save_surfaces


def write_revision(frame, path, original):
    metadata = pq.read_schema(original).metadata
    metadata = {k: v for k, v in metadata.items() if k != b"pandas"}
    metadata.update(
        {
            b"scoring_revision": b"review-2026-09-15/v1",
            b"original_table_sha256": digest(original).encode(),
            b"parameter_fit_policy": b"archived estimates; scoring only updated",
        }
    )
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table.replace_schema_metadata({**table.schema.metadata, **metadata}), path)


def main():
    audits = []
    for folder in sorted((ROOT / "results").iterdir()):
        path = folder / "fits.parquet"
        if not path.exists() or not (folder / "power.parquet").exists():
            continue
        fits = pd.read_parquet(path)
        if "param_recovered" not in fits:
            continue
        old_fits, old_power = archive(path), archive(folder / "power.parquet")
        fits = pd.read_parquet(old_fits)
        cfg = SweepConfig.model_validate(
            yaml.safe_load((folder / "config.resolved.yaml").read_text())["config"]
        )
        verdicts = []
        for (cell, rep), group in fits.groupby(["cell_id", "replicate"], sort=False):
            records = group.to_dict("records")
            for record in records:
                record["params"] = json.loads(record["fitted_params"])
                record["ci"] = json.loads(record["fitted_params_ci"])
            first = records[0]
            verdicts.append(
                dict(
                    cell_id=cell,
                    replicate=rep,
                    **score_replicate(
                        records, first["true_form"], json.loads(first["true_params"]), cfg
                    ),
                )
            )
        scores = pd.DataFrame(verdicts)
        fits = fits.drop(
            columns=["param_recovered", "ci_covers", "ci_covers_marginal", "selected_form"],
            errors="ignore",
        ).merge(scores, on=["cell_id", "replicate"], validate="many_to_one")
        power = pd.DataFrame([aggregate_cell(g, cfg) for _, g in fits.groupby("cell_id")])
        strata = [
            "n_taxa",
            "beta",
            "clock_cv",
            "gamma_alpha",
            "p_inv",
            "seq_length",
            "sigma0",
            "sigma1",
            "true_form",
            "true_params",
        ]
        power["boundary_flag"] = ""
        for _, indexes in power.groupby(strata).groups.items():
            group = power.loc[indexes]
            power.loc[indexes, "boundary_flag"] = classify_boundary(
                group.mean_pw_distance.to_numpy(),
                group.power_param_recovery.to_numpy(),
                cfg.scoring.power_threshold,
            )
        before = pd.read_parquet(old_power).set_index("cell_id")
        changed = (power.set_index("cell_id").boundary_flag != before.boundary_flag).sum()
        write_revision(fits, path, old_fits)
        write_revision(power, folder / "power.parquet", old_power)
        for cell, group in fits.groupby("cell_id"):
            cell_path = folder / "cells" / f"cell_{cell:05d}.parquet"
            if cell_path.exists():
                write_revision(group, cell_path, archive(cell_path))
        archive(folder / "horizons.csv")
        surfaces = build_surfaces(power)
        save_surfaces(
            surfaces,
            {
                key: iso_power_horizons(s, cfg.scoring.power_threshold)
                for key, s in surfaces.items()
            },
            folder,
        )
        audits.append(
            dict(
                source=folder.name,
                fits=len(fits),
                boundary_labels_changed=int(changed),
                unavailable_joint_coverage=int(scores.ci_covers.isna().sum()),
                original_fits_sha256=digest(old_fits),
                updated_fits_sha256=digest(path),
            )
        )
        print(audits[-1], flush=True)
    (DEST / "legacy_scoring_audit.json").write_text(json.dumps(audits, indent=2) + "\n")


if __name__ == "__main__":
    main()

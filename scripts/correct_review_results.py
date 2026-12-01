"""Refit saved dense observations, archive originals, and rebuild numerical summaries.

No trees, sequences or structural noise are generated. A staging directory and a
per-file archive preserve the published inputs and permit interrupted runs to resume.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.estimands import ou_metrics
from twilight_zone_explorer.inference import OU_FIT_VERSION, fit_ou_profile
from twilight_zone_explorer.io import read_parquet, write_parquet

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/review_corrections_2026_09_15"
SOURCES = ["core", "minus1p9", "minus1p5", "minus0p75", "plus2", "plus10"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_path(label):
    return ROOT / ("results/dense_core" if label == "core" else f"results/dense_topology/{label}")


def config_path(label):
    return ROOT / (
        "config/dense_core.yaml" if label == "core" else f"config/dense_topology_{label}.yaml"
    )


def archive(path):
    target = DEST / "archive" / path.relative_to(ROOT)
    if path.exists() and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    return target


def refit(label):
    source = source_path(label)
    staged = DEST / label
    staged.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path(label))
    original = archive(source / "fits.parquet")
    fingerprints = {
        "fits": digest(original),
        "pairs": digest(source / "pairs.parquet"),
        "fitter": digest(ROOT / "src/twilight_zone_explorer/inference.py"),
    }
    completed = staged / "audit.json"
    if completed.exists():
        audit = json.loads(completed.read_text())
        if audit["inputs"] != fingerprints:
            raise ValueError(
                "Staged refit inputs changed; preserve this correction and use a new destination"
            )
        return audit
    fits, _ = read_parquet(original)
    pairs = pd.read_parquet(source / "pairs.parquet")
    records, changes = [], []
    for parent, group in fits.groupby("parent_id", sort=False):
        p = pairs[pairs.parent_id == parent].sort_values(["tip_i", "tip_j"])
        d, noise = p.true_distance.to_numpy(), p.standard_noise.to_numpy()
        responses = {}
        for row in group.to_dict("records"):
            half = row["half_distance"]
            if half not in responses:
                # Replay the exact expression used in dense_core.run_parent.
                clean = 0.6 * (1.0 - np.exp(-(np.log(2) / half) * d))
                responses[half] = np.clip(clean + 0.02 * noise, 0, 1)
            y = responses[half]
            assert hashlib.sha256(y.tobytes()).hexdigest() == row["response_hash"]
            x = d if row["predictor"] == "true" else p.inferred_distance.to_numpy()
            theta, loss, ok = fit_ou_profile(x, y)
            assert ok and loss <= row["sse"] + max(1e-10, 1e-7 * row["sse"]), (
                label,
                parent,
                row["cell_id"],
                row["predictor"],
                row["sse"],
                loss,
                theta,
            )
            truth = {"S_inf": 0.6, "k": np.log(2) / half}
            metrics = ou_metrics(theta, truth, {}, ok)
            both = all(abs(theta[k] / v - 1) <= 0.25 for k, v in truth.items())
            delta = dict(
                source=label,
                parent_id=int(parent),
                cell_id=row["cell_id"],
                replicate=row["replicate"],
                predictor=row["predictor"],
                old_sse=row["sse"],
                new_sse=loss,
                material_improvement=row["sse"] - loss > max(1e-8, 1e-5 * row["sse"]),
                old_params=row["fitted_params"],
                new_params=json.dumps(theta),
                joint_success_changed=bool(row["both_parameters_25pct"]) != both,
            )
            for target in ["slope", "k", "S_inf"]:
                for tolerance in [10, 25, 50]:
                    key = f"target__{target}__relative_error"
                    delta[f"{target}_{tolerance}_changed"] = (abs(row[key]) <= tolerance / 100) != (
                        abs(metrics[key]) <= tolerance / 100
                    )
                key = f"target__{target}__fit_at_bound"
                delta[target + "_bound_changed"] = row[key] != metrics[key]
            changes.append(delta)
            row.update(
                converged=ok,
                sse=loss,
                fitted_params=json.dumps(theta),
                both_parameters_25pct=both,
                fit_revision=OU_FIT_VERSION,
                **metrics,
            )
            records.append(row)
        if (int(parent) + 1) % 100 == 0:
            print(f"{label}: {int(parent) + 1}/800 saved families refitted", flush=True)
    updated = pd.DataFrame(records)
    write_parquet(
        updated,
        staged / "fits.parquet",
        cfg,
        extra_metadata={
            "fit_revision": OU_FIT_VERSION,
            "original_fits_sha256": fingerprints["fits"],
            "saved_pairs_sha256": fingerprints["pairs"],
        },
    )
    delta = pd.DataFrame(changes)
    delta.to_parquet(staged / "changes.parquet", index=False)
    audit = dict(
        source=label,
        inputs=fingerprints,
        fits=len(updated),
        material_improvements=int(delta.material_improvement.sum()),
        changed_flags={c: int(delta[c].sum()) for c in delta if c.endswith("_changed")},
        status="passed",
        output_sha256=digest(staged / "fits.parquet"),
    )
    completed.write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    from dense_core_report import main as summarize
    from dense_topology_report import main as topology_report

    DEST.mkdir(exist_ok=True)
    # Save every file the downstream report steps replace, including the HTML.
    for directory in [
        ROOT / "reports",
        ROOT / "results/dense_topology",
        ROOT / "results/study_consolidation",
        *map(source_path, SOURCES),
    ]:
        for path in directory.iterdir():
            if path.is_file():
                archive(path)
    for path in (ROOT / "reports/publication-assets/figures").glob("*.png"):
        archive(path)
    audits = Parallel(n_jobs=4)(delayed(refit)(label) for label in SOURCES)
    for label in SOURCES:
        source, staged = source_path(label), DEST / label
        cfg = load_config(config_path(label))
        shutil.copy2(staged / "fits.parquet", source / "fits.parquet")
        fits = pd.read_parquet(staged / "fits.parquet")
        # Keep per-depth fit tables consistent with their concatenated table.
        for depth, group in fits.groupby("depth_index"):
            path = source / "cells" / f"fits_{depth:02d}.parquet"
            archive(path)
            write_parquet(
                group,
                path,
                cfg,
                extra_metadata={
                    "fit_revision": OU_FIT_VERSION,
                    "original_fits_sha256": audits[SOURCES.index(label)]["inputs"]["fits"],
                },
            )
        manifest = json.loads((source / "validation.json").read_text())
        _, meta = read_parquet(source / "fits.parquet")
        manifest.update(
            fit_revision=OU_FIT_VERSION,
            correction_audit=str(staged / "audit.json"),
            metric_signature=meta["metric_signature"],
            nonconverged=0,
        )
        (source / "validation.json").write_text(json.dumps(manifest, indent=2) + "\n")
        summarize(source)
    for kind in ["summary", "budget_summary", "paired_contrasts"]:
        frames = []
        for label in SOURCES:
            frame = pd.read_csv(source_path(label) / f"{kind}.csv")
            frame["source"] = label
            frame["beta"] = load_config(config_path(label)).tree_axes.beta[0]
            frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(
            ROOT / "results/dense_topology" / f"{kind}.csv", index=False
        )
    topology_report()
    manifest_path = ROOT / "results/dense_topology/validation.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(
        fit_revision=OU_FIT_VERSION,
        correction_audit=str(DEST / "audit.json"),
        source_manifests=[
            json.loads((source_path(label) / "validation.json").read_text()) for label in SOURCES
        ],
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (DEST / "audit.json").write_text(
        json.dumps(
            dict(
                status="passed",
                fit_revision=OU_FIT_VERSION,
                fits=sum(a["fits"] for a in audits),
                sources=audits,
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(audits, indent=2), flush=True)


if __name__ == "__main__":
    main()

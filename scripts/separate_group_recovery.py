"""Fit individual search components in the saved nested-sampling benchmark."""

import argparse
import hashlib
import json
import platform
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matched_removal import traversal

from twilight_zone_explorer.fit_identity import (
    fit_identity,
    require_fit_identity,
    require_verified_migration,
)
from twilight_zone_explorer.grouping_paths import POOLED, SEPARATE, SOURCE, design_counts
from twilight_zone_explorer.inference import OU_FIT_VERSION, h_space_predictors
from twilight_zone_explorer.numerical_environment import numerical_environment
from twilight_zone_explorer.sampling_recovery import HALF_DISTANCES, nested_masks
from twilight_zone_explorer.separate_group_recovery import component_masks, diagnostics, fit_group
from twilight_zone_explorer.sequence_grouping import search_components

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run_family(row, dest, pooled_hash, source=None, pooled_folder=None):
    source = SOURCE if source is None else source
    pooled_folder = POOLED if pooled_folder is None else pooled_folder
    cell, rep = int(row["cell"]), int(row["replicate"])
    folder = source / f"cell{cell}_rep{rep}"
    status = json.loads((folder / "status.json").read_text())
    for name, expected in status["hashes"].items():
        assert digest(folder / name) == expected
    pp = pooled_folder / f"cell{cell}_rep{rep}.parquet"
    assert digest(pp) == pooled_hash
    path = dest / pp.name
    stamp = path.with_suffix(".json")
    if stamp.exists():
        audit = json.loads(stamp.read_text())
        assert digest(path) == audit["sha256"]
        return audit
    truth = pd.read_csv(folder / "truth.csv")
    target = truth[truth.family == 0].sort_values("tip").index.to_numpy()
    original, edges = search_components(truth.id.tolist(), (folder / "hits.tsv").read_text())
    assert (
        truth.assign(component=original).groupby("component").family.nunique().eq(1).all()
    ), "Mixed-family component: cross-family structural responses are undefined"
    pairs = pd.read_parquet(folder / "target_pairs.parquet")
    i, j = np.triu_indices(32, 1)
    np.testing.assert_array_equal(pairs.tip_i, i)
    np.testing.assert_array_equal(pairs.tip_j, j)
    np.testing.assert_array_equal(original[target[i]] == original[target[j]], pairs.retained)
    d = pairs.true_distance.to_numpy()
    _, inferred, clamped, _ = h_space_predictors(
        pairs.known_alignment_identity.to_numpy(),
        matrix="WAG",
        alpha=1.0,
        p_inv=0.0,
        h_max_epsilon=0.001,
    )
    # Match the original arithmetic exactly, including the last floating-point bits.
    responses = {
        h: np.clip(
            0.6 * (1 - np.exp(-np.log(2) * d / h)) + 0.02 * pairs.standard_noise.to_numpy(), 0, 1
        )
        for h in HALF_DISTANCES
    }
    pooled = pd.read_parquet(pp).set_index(["size", "draw", "half_distance", "predictor", "stage"])
    rows, cache = [], {}
    checked, single_checks = 0, 0
    for draw in range(20):
        order = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([20260915, cell, rep, draw]))
        ).permutation(32)
        for size, sampled, retained in nested_masks(edges, target, order, n_vertices=len(truth)):
            if size == 32 and draw > 0:
                continue
            label = -1 if size == 32 else draw
            present = np.zeros(32, dtype=bool)
            present[order[:size]] = True
            components, groups, remaining = component_masks(
                edges, target, present, n_vertices=len(truth)
            )
            independent = traversal(len(truth), remaining)
            np.testing.assert_array_equal(
                groups[:, None] == groups, independent[:, None] == independent
            )
            union = np.sum([mask.astype(int) for _, mask in components], axis=0)
            np.testing.assert_array_equal(union, retained.astype(int))
            assert sum(len(m) for m, _ in components) == size
            between = sampled & ~retained
            checked += 1
            for h, response in responses.items():
                for predictor in ["true", "inferred"]:
                    control = pooled.loc[(size, label, h, predictor, "grouped")]
                    assert int(retained.sum()) == control.n_pairs
                    assert hashlib.sha256(retained.tobytes()).hexdigest() == control.mask_hash
                    assert (
                        hashlib.sha256(response[retained].tobytes()).hexdigest()
                        == control.response_hash
                    )
            for members, mask in components:
                group_id = sum(1 << int(tip) for tip in members)
                for h, response in responses.items():
                    for predictor, x in [("true", d), ("inferred", inferred)]:
                        key = (group_id, h, predictor)
                        control = pooled.loc[(size, label, h, predictor, "grouped")]
                        if key not in cache:
                            fit = fit_group(x, response, mask, h)
                            cache[key] = fit
                        fit = cache[key]
                        if len(components) == 1:
                            for name in [
                                "amplitude",
                                "rate",
                                "sse",
                                "initial_success",
                                "whole_success",
                            ]:
                                np.testing.assert_allclose(
                                    fit[name], control[name], rtol=0, atol=0, equal_nan=True
                                )
                            assert (
                                hashlib.sha256(response[mask].tobytes()).hexdigest()
                                == control.response_hash
                            )
                            single_checks += 1
                        rows.append(
                            dict(
                                cell=cell,
                                replicate=rep,
                                beta=row["beta"],
                                mean_pw_distance=row["mean_pw_distance"],
                                size=size,
                                draw=label,
                                half_distance=h,
                                predictor=predictor,
                                group_id=group_id,
                                n_proteins=len(members),
                                n_groups=len(components),
                                clamped_fraction=float(clamped[mask].mean())
                                if mask.any()
                                else np.nan,
                                **fit,
                                **diagnostics(x, d, response, mask, between, h, fit),
                            )
                        )
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(["size", "draw", "half_distance", "predictor", "group_id"]).any()
    frame.to_parquet(path, index=False)
    audit = dict(
        cell=cell,
        replicate=rep,
        checked_masks=checked,
        one_group_fit_checks=single_checks,
        records=len(frame),
        distinct_fit_requests=len(cache),
        sha256=digest(path),
    )
    save(stamp, audit)
    return audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--dest", type=Path, default=SEPARATE)
    args = p.parse_args()
    cells, replicates, planned = design_counts()
    identity = fit_identity(ROOT)
    require_fit_identity(json.loads((POOLED / "manifest.json").read_text()), identity)
    old = json.loads((POOLED / "audit.json").read_text())
    assert old["complete"] and old["families"] == planned
    entries = {(e["cell"], e["replicate"]): e["sha256"] for e in old["families_audited"]}
    sources = [
        Path(__file__),
        ROOT / "scripts/matched_removal.py",
        ROOT / "docs/focal-family-grouping.md",
        SOURCE / "manifest.json",
        SOURCE / "audit.json",
        SOURCE / "scores.csv",
        POOLED / "audit.json",
    ]
    sources += sorted((ROOT / "src/twilight_zone_explorer").rglob("*.py"))
    manifest = dict(
        fit_identity=identity,
        protocol="separate-group-recovery/v1",
        fitter=OU_FIT_VERSION,
        limit=args.limit,
        python=platform.python_version(),
        packages={n: version(n) for n in ["numpy", "pandas", "scipy", "joblib", "pyarrow"]},
        numerical_environment=numerical_environment(),
        sources={str(f.relative_to(ROOT)): digest(f) for f in sources},
    )
    args.dest.mkdir(parents=True, exist_ok=True)
    mp = args.dest / "manifest.json"
    if mp.exists():
        require_fit_identity(json.loads(mp.read_text()), identity)
        assert json.loads(mp.read_text()) == manifest, "Changed inputs: use a fresh destination"
    else:
        require_verified_migration(args.dest, SOURCE, identity)
        save(mp, manifest)
        for f in sources:
            snapshot = args.dest / "source_snapshot" / f.relative_to(ROOT)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, snapshot)
    scores = pd.read_csv(SOURCE / "scores.csv").sort_values(["replicate", "cell"])
    assert len(scores) == planned and scores.groupby("cell").size().eq(replicates).all()
    if args.limit:
        scores = scores.iloc[: args.limit]
    start = time.monotonic()
    audits = []
    for audit in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
        delayed(run_family)(
            r, args.dest, entries[(int(r["cell"]), int(r["replicate"]))], SOURCE, POOLED
        )
        for r in scores.to_dict("records")
    ):
        audits.append(audit)
        if len(audits) % 25 == 0 or len(audits) == len(scores):
            print(
                f"{len(audits)}/{len(scores)} families; {time.monotonic()-start:.1f}s", flush=True
            )
    save(
        args.dest / "audit.json",
        dict(
            status="passed",
            complete=args.limit is None,
            families=len(audits),
            checked_masks=sum(a["checked_masks"] for a in audits),
            one_group_fit_checks=sum(a["one_group_fit_checks"] for a in audits),
            fit_records=sum(a["records"] for a in audits),
            families_audited=sorted(audits, key=lambda a: (a["cell"], a["replicate"])),
        ),
    )


if __name__ == "__main__":
    main()

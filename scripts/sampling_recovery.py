"""Refit saved confirmation families after paired nested sampling and grouping."""

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from twilight_zone_explorer.fit_identity import (
    fit_identity,
    require_fit_identity,
    require_verified_migration,
)
from twilight_zone_explorer.grouping_paths import NESTED, POOLED, SOURCE, design_counts
from twilight_zone_explorer.inference import OU_FIT_VERSION, h_space_predictors
from twilight_zone_explorer.numerical_environment import numerical_environment
from twilight_zone_explorer.sampling_recovery import (
    HALF_DISTANCES,
    SIZES,
    fit_selected,
    nested_masks,
)
from twilight_zone_explorer.sequence_grouping import search_components

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_family(row, expected, dest, source=None):
    source = SOURCE if source is None else source
    cell, replicate = int(row["cell"]), int(row["replicate"])
    output = dest / f"cell{cell}_rep{replicate}.parquet"
    stamp = output.with_suffix(".json")
    folder = source / f"cell{cell}_rep{replicate}"
    status = json.loads((folder / "status.json").read_text())
    # Revalidate saved inputs even when a completed fit checkpoint can be reused.
    for name, expected_hash in status["hashes"].items():
        assert digest(folder / name) == expected_hash
    if output.exists() and stamp.exists():
        audit = json.loads(stamp.read_text())
        assert audit["sha256"] == digest(output)
        return audit
    truth = pd.read_csv(folder / "truth.csv")
    target = truth[truth.family == 0].sort_values("tip").index.to_numpy()
    original, edges = search_components(truth.id.tolist(), (folder / "hits.tsv").read_text())
    pairs = pd.read_parquet(folder / "target_pairs.parquet")
    i, j = np.triu_indices(32, 1)
    np.testing.assert_array_equal(pairs.tip_i, i)
    np.testing.assert_array_equal(pairs.tip_j, j)
    np.testing.assert_array_equal(original[target[i]] == original[target[j]], pairs.retained)
    d = pairs.true_distance.to_numpy()
    _, inferred, clamped, ceiling = h_space_predictors(
        pairs.known_alignment_identity.to_numpy(),
        matrix="WAG",
        alpha=1.0,
        p_inv=0.0,
        h_max_epsilon=0.001,
    )
    noise = pairs.standard_noise.to_numpy()
    responses = {
        h: np.clip(0.6 * (1 - np.exp(-np.log(2) * d / h)) + 0.02 * noise, 0, 1)
        for h in HALF_DISTANCES
    }
    cache, rows = {}, []

    def evaluate(stage, size, draw, mask):
        for h, y in responses.items():
            for predictor, x in [("true", d), ("inferred", inferred)]:
                key = (h, predictor, np.packbits(mask).tobytes())
                if key not in cache:
                    cache[key] = fit_selected(x, y, mask, h)
                rows.append(
                    dict(
                        cell=cell,
                        replicate=replicate,
                        beta=row["beta"],
                        mean_pw_distance=row["mean_pw_distance"],
                        half_distance=h,
                        size=size,
                        draw=draw,
                        stage=stage,
                        predictor=predictor,
                        represented_proteins=len(np.unique(np.r_[i[mask], j[mask]])),
                        clamped_fraction=float(clamped[mask].mean()) if mask.any() else np.nan,
                        distance_ceiling=ceiling,
                        sampled_mean_true_distance=float(d[mask].mean()) if mask.any() else np.nan,
                        mask_hash=hashlib.sha256(mask.tobytes()).hexdigest(),
                        response_hash=hashlib.sha256(y[mask].tobytes()).hexdigest(),
                        **cache[key],
                    )
                )

    evaluate("full", 32, -1, np.ones(496, dtype=bool))
    checks = 0
    for draw in range(20):
        order = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([20260915, cell, replicate, draw]))
        ).permutation(32)
        for size, sampled, grouped in nested_masks(edges, target, order, n_vertices=len(truth)):
            assert sampled.sum() == size * (size - 1) // 2
            assert grouped.sum() == expected[(draw, size)]
            if size == 32:
                np.testing.assert_array_equal(grouped, pairs.retained)
            checks += 1
            if size == 32 and draw > 0:
                continue
            label = -1 if size == 32 else draw
            evaluate("sampled", size, label, sampled)
            evaluate("grouped", size, label, grouped)
    frame = pd.DataFrame(rows)
    assert len(frame) == 738
    assert (
        frame.groupby(["half_distance", "size", "draw", "stage"])
        .response_hash.nunique()
        .eq(1)
        .all()
    )
    tmp = output.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, output)
    audit = dict(
        cell=cell,
        replicate=replicate,
        checked_masks=checks,
        records=len(frame),
        distinct_fit_requests=len(cache),
        sha256=digest(output),
    )
    stamp.write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=POOLED)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Smoke test only; use a separate destination")
    args = parser.parse_args()
    cells, replicates, planned = design_counts()
    source_audit = json.loads((SOURCE / "audit.json").read_text())
    nested_audit = json.loads((NESTED / "audit.json").read_text())
    assert source_audit["status"] == nested_audit["status"] == "passed"
    assert source_audit["independently_checked_collections"] == planned
    for name, expected in nested_audit["output_hashes"].items():
        assert digest(NESTED / name) == expected
    config = json.loads((SOURCE / "manifest.json").read_text())["config"]
    assert config["substitution"]["matrix"] == "WAG"
    assert config["substitution"]["gamma_alpha"] == [1.0]
    assert config["substitution"]["p_inv"] == [0.0]
    assert config["noise"]["sigma0"] == [0.02] and config["noise"]["sigma1"] == [0.0]
    files = [
        Path(__file__),
        ROOT / "src/twilight_zone_explorer/sampling_recovery.py",
        ROOT / "src/twilight_zone_explorer/inference.py",
        ROOT / "src/twilight_zone_explorer/sampling.py",
        ROOT / "src/twilight_zone_explorer/sequence_grouping.py",
        ROOT / "docs/focal-family-grouping.md",
        SOURCE / "manifest.json",
        SOURCE / "audit.json",
        SOURCE / "scores.csv",
        NESTED / "audit.json",
    ]
    manifest = dict(
        fit_identity=fit_identity(ROOT),
        protocol="sampling-recovery/v1",
        fitter=OU_FIT_VERSION,
        half_distances=HALF_DISTANCES,
        sizes=SIZES,
        draws=20,
        limit=args.limit,
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        numerical_environment=numerical_environment(),
        sources={str(p.relative_to(ROOT)): digest(p) for p in files},
    )
    manifest = json.loads(json.dumps(manifest))
    args.dest.mkdir(parents=True, exist_ok=True)
    manifest_path = args.dest / "manifest.json"
    if manifest_path.exists():
        require_fit_identity(json.loads(manifest_path.read_text()), manifest["fit_identity"])
        assert (
            json.loads(manifest_path.read_text()) == manifest
        ), "Changed inputs: use a fresh destination"
    else:
        require_verified_migration(args.dest, SOURCE, manifest["fit_identity"])
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    scores = pd.read_csv(SOURCE / "scores.csv").sort_values(["cell", "replicate"])
    assert len(scores) == planned and scores.groupby("cell").size().eq(replicates).all()
    if args.limit:
        scores = scores.iloc[: args.limit]
    expected = pd.read_parquet(
        NESTED / "draws.parquet",
        columns=["cell", "replicate", "draw", "size", "category", "half_distance", "pairs"],
    )
    expected = expected[
        (expected.category == "retained") & (expected.half_distance == HALF_DISTANCES[0])
    ]
    counts = {
        (int(c), int(r)): {(int(t.draw), int(t.size)): int(t.pairs) for t in g.itertuples()}
        for (c, r), g in expected.groupby(["cell", "replicate"])
    }
    started = time.monotonic()
    tasks = (
        delayed(run_family)(
            row, counts[(int(row["cell"]), int(row["replicate"]))], args.dest, SOURCE
        )
        for row in scores.to_dict("records")
    )
    audits = []
    for item in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(tasks):
        audits.append(item)
        if len(audits) % 10 == 0 or len(audits) == len(scores):
            print(
                f"{len(audits)}/{len(scores)} families; {time.monotonic()-started:.1f}s", flush=True
            )
    (args.dest / "audit.json").write_text(
        json.dumps(
            dict(
                status="passed",
                complete=args.limit is None,
                families=len(audits),
                checked_masks=sum(a["checked_masks"] for a in audits),
                fit_records=sum(a["records"] for a in audits),
                distinct_fit_requests=sum(a["distinct_fit_requests"] for a in audits),
                families_audited=sorted(audits, key=lambda a: (a["cell"], a["replicate"])),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

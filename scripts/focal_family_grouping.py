"""Generate and search 900 independent focal families, 32 sequences per search."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.config import SweepConfig, load_config
from twilight_zone_explorer.focal_families import PROTOCOL, run_collection
from twilight_zone_explorer.mixed_families import (
    EXPANDED_DISTANCES,
    IDENTITY_TARGETS,
    digest,
    namespace,
    save_json,
    select_anchor,
)
from twilight_zone_explorer.rng import derive_seed

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/focal_family/focal_family_grouping"


def configuration():
    raw = load_config(ROOT / "config/dense_core.yaml").model_dump(mode="json")
    # Preserve the scientific seed identity of the focal sequences.
    raw["name"] = "mixed_family_identity_expansion_v1"
    raw["tree_axes"].update(
        beta=[-1.9, 0.0, 10.0],
        mean_pw_distance=list(EXPANDED_DISTANCES),
    )
    raw["runtime"].update(
        seed=20260928,
        seed_policy="scientific_v1",
        replicates=50,
        n_jobs=3,
        results_dir="results/focal_family/focal_family_grouping",
    )
    raw["relationships"][0]["params"]["k"] = [
        float(np.log(2) / h) for h in [0.1, 3.981071705534973, 100.0]
    ]
    return SweepConfig.model_validate(raw)


def main():
    global DEST
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke", action="store_true", help="One family per condition in a separate directory"
    )
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    cfg = configuration()
    cfg.runtime.n_jobs = args.jobs
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    DEST = (
        ROOT
        / "results"
        / ("focal_family_smoke" if args.smoke else "focal_family")
        / "focal_family_grouping"
    )
    if args.smoke:
        cfg.runtime.replicates = 1
    cfg.runtime.results_dir = str(DEST.relative_to(ROOT))
    cells = len(cfg.tree_axes.beta) * len(cfg.tree_axes.mean_pw_distance)
    replicates = cfg.runtime.replicates
    planned = cells * replicates
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite {DEST}")
    subprocess.run([sys.executable, str(ROOT / "scripts/check_mmseqs.py")], check=True)
    seeds = [
        dict(
            cell=c,
            replicate=r,
            family=f,
            topology=derive_seed(namespace(cfg), c, r * 10 + f, "topology"),
            sequences=derive_seed(namespace(cfg), c, r * 10 + f, "sequences"),
        )
        for c in range(cells)
        for r in range(replicates)
        for f in range(1)
    ]
    for stage in ["topology", "sequences"]:
        assert len({s[stage] for s in seeds}) == planned
    DEST.mkdir(parents=True)
    pd.DataFrame(seeds).to_csv(DEST / "seed_plan.csv", index=False)
    pd.DataFrame(
        [
            dict(cell=c, replicate=r, anchor_tip=select_anchor(cfg, c, r))
            for c in range(cells)
            for r in range(replicates)
        ]
    ).to_csv(DEST / "anchors.csv", index=False)
    files = sorted((ROOT / "src/twilight_zone_explorer").rglob("*.py"))
    files += sorted((ROOT / "src/twilight_zone_explorer").rglob("*.paml"))
    files += [
        Path(__file__),
        ROOT / "docs/focal-family-grouping.md",
        ROOT / "external-tools.lock.json",
        ROOT / "config/dense_core.yaml",
    ]
    save_json(
        DEST / "manifest.json",
        dict(
            protocol=PROTOCOL,
            search_scope="single focal family",
            proteins_per_search=32,
            identity_targets=list(IDENTITY_TARGETS),
            smoke=args.smoke,
            phase="confirmation",
            planned_collections=planned,
            config=cfg.model_dump(mode="json"),
            seed_hash=cfg.seed_hash,
            seed_namespace=namespace(cfg),
            anchor_namespace=namespace(cfg) + ":anchor",
            sources={str(p.relative_to(ROOT)): digest(p) for p in files},
            external_tool=json.loads((ROOT / "external-tools.lock.json").read_text()),
            external_tool_binary_sha256=digest(ROOT / ".tools/mmseqs/bin/mmseqs"),
            python=sys.version,
            platform=platform.platform(),
            packages={p: version(p) for p in ["numpy", "scipy", "pandas", "pyarrow", "pydantic"]},
            execution_environment={
                k: os.environ.get(k) for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]
            },
            seed_plan_sha256=digest(DEST / "seed_plan.csv"),
            anchor_plan_sha256=digest(DEST / "anchors.csv"),
            sequence_seed_note=(
                "Retains the original focal-family seeds; " "no backgrounds generated or searched."
            ),
        ),
    )
    for source in files:
        snapshot = DEST / "source_snapshot" / source.relative_to(ROOT)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, snapshot)
    # Round-robin cells prevents progress snapshots from representing only shallow samples.
    tasks = iter((cell, rep) for rep in range(replicates) for cell in range(cells))
    statuses = []
    start = time.monotonic()
    failed = False
    with ProcessPoolExecutor(max_workers=cfg.runtime.n_jobs) as pool:
        pending = {}
        for _ in range(min(cfg.runtime.n_jobs, planned)):
            cell, rep = next(tasks)
            pending[
                pool.submit(
                    run_collection, cfg.model_dump(mode="json"), cell, rep, str(DEST), str(ROOT)
                )
            ] = (cell, rep)
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                cell, rep = pending.pop(future)
                try:
                    status = future.result()
                except Exception as exc:
                    status = dict(cell=cell, replicate=rep, status="failed", error=repr(exc))
                statuses.append(status)
                failed |= status["status"] != "passed"
            save_json(
                DEST / "progress.json",
                dict(
                    planned=planned,
                    completed=len(statuses),
                    passed=sum(s["status"] == "passed" for s in statuses),
                    failed=sum(s["status"] != "passed" for s in statuses),
                    elapsed_seconds=time.monotonic() - start,
                ),
            )
            if len(statuses) % cells == 0 or failed:
                print(
                    f"{len(statuses)}/{planned} finished; failed={failed}; "
                    f"elapsed {(time.monotonic() - start) / 60:.1f} min",
                    flush=True,
                )
            if not failed:
                for _ in range(len(done)):
                    task = next(tasks, None)
                    if task is not None:
                        cell, rep = task
                        pending[
                            pool.submit(
                                run_collection,
                                cfg.model_dump(mode="json"),
                                cell,
                                rep,
                                str(DEST),
                                str(ROOT),
                            )
                        ] = (cell, rep)
    gate = dict(
        planned=planned,
        attempted=len(statuses),
        passed=sum(s["status"] == "passed" for s in statuses),
        failed=sum(s["status"] != "passed" for s in statuses),
        status="failed" if failed or len(statuses) != planned else "passed",
        elapsed_seconds=time.monotonic() - start,
    )
    if failed or len(statuses) != planned:
        save_json(DEST / "gate.json", gate)
        raise RuntimeError("Confirmation stopped: inspect gate and collection status files")
    paths = [DEST / f"cell{c}_rep{r}" for c in range(cells) for r in range(replicates)]
    pd.concat([pd.read_csv(p / "score.csv") for p in paths], ignore_index=True).to_csv(
        DEST / "scores.csv", index=False
    )
    pd.concat(
        [pd.read_parquet(p / "budgets.parquet") for p in paths], ignore_index=True
    ).to_parquet(DEST / "budgets.parquet", index=False)
    save_json(DEST / "gate.json", gate)


if __name__ == "__main__":
    main()

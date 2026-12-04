"""Run the frozen confirmation with bounded concurrency and fail-closed reporting."""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.config import SweepConfig, load_config
from twilight_zone_explorer.mixed_families import (
    EXPANDED_DISTANCES,
    IDENTITY_TARGETS,
    digest,
    namespace,
    protocol,
    run_collection,
    save_json,
    select_anchor,
)
from twilight_zone_explorer.rng import derive_seed

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/mixed_family_confirmation"


def configuration(expanded=False):
    raw = load_config(ROOT / "config/dense_core.yaml").model_dump(mode="json")
    raw["name"] = "mixed_family_confirmation_v1"
    raw["tree_axes"].update(
        beta=[-1.9, 0.0, 10.0],
        mean_pw_distance=[1.4390722014620525, 4.348677982066173, 13.141105896211556],
    )
    raw["runtime"].update(
        seed=20260914,
        seed_policy="scientific_v1",
        replicates=50,
        n_jobs=3,
        results_dir="results/mixed_family_confirmation",
    )
    raw["relationships"][0]["params"]["k"] = [
        float(np.log(2) / h) for h in [0.1, 3.981071705534973, 100.0]
    ]
    if expanded:
        raw["name"] = "mixed_family_identity_expansion_v1"
        raw["tree_axes"]["mean_pw_distance"] = list(EXPANDED_DISTANCES)
        raw["runtime"].update(
            seed=20260928, results_dir="results/identity_expansion/mixed_family_confirmation"
        )
    return SweepConfig.model_validate(raw)


def main():
    global DEST
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument(
        "--smoke", action="store_true", help="One collection per cell in a separate directory"
    )
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    cfg = configuration(args.expanded)
    cfg.runtime.n_jobs = args.jobs
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.smoke and not args.expanded:
        parser.error("--smoke requires --expanded")
    if args.expanded:
        DEST = (
            ROOT
            / "results"
            / ("identity_expansion_smoke" if args.smoke else "identity_expansion")
            / "mixed_family_confirmation"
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
    pilot = json.loads((ROOT / "results/mixed_family_pilot/manifest.json").read_text())
    assert (
        json.loads((ROOT / "results/mixed_family_pilot/gate.json").read_text())["status"]
        == "passed"
    )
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
        for f in range(10)
    ]
    for stage in ["topology", "sequences"]:
        confirmation_seeds = {s[stage] for s in seeds}
        pilot_seeds = {
            derive_seed(pilot["seed_hash"], c, r * 10 + f, stage)
            for c in range(9)
            for r in range(5)
            for f in range(10)
        }
        assert len(confirmation_seeds) == planned * 10, f"Seed collision in {stage}"
        assert not confirmation_seeds.intersection(pilot_seeds), f"Pilot overlap in {stage}"
    if args.expanded:
        previous = pd.read_csv(ROOT / "results/mixed_family_confirmation/seed_plan.csv")
        for stage in ["topology", "sequences"]:
            assert not set(previous[stage]).intersection(s[stage] for s in seeds)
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
        ROOT / "docs/checkpoint-protocols.md",
        ROOT / "docs/focal-family-grouping.md",
        ROOT / "external-tools.lock.json",
        ROOT / "config/dense_core.yaml",
    ]
    save_json(
        DEST / "manifest.json",
        dict(
            protocol=protocol(cfg),
            identity_targets=list(IDENTITY_TARGETS) if args.expanded else None,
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
            pilot_seed_overlap=False,
        ),
    )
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

"""Reproduce the within-family experiment without generating a publication narrative."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start",
        choices=["simulate", "audit", "nested", "pooled", "separate", "summaries", "figures"],
        default="simulate",
    )
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    base = ROOT / "results" / ("focal_family_smoke" if args.smoke else "focal_family")
    base.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        TZE_GROUPING_RESULTS=str(base),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLCONFIGDIR="/tmp/tze-mpl",
    )
    if args.smoke:
        env["TZE_GROUPING_FIGURES"] = str(base / "figures")
    else:
        env.pop("TZE_GROUPING_FIGURES", None)
    commands = [
        (
            "simulate",
            ["scripts/focal_family_grouping.py", "--jobs", str(args.jobs)]
            + (["--smoke"] if args.smoke else []),
        ),
        ("audit", ["scripts/audit_focal_family_searches.py"]),
        ("audit", ["scripts/audit_focal_family_groups.py"]),
        ("nested", ["scripts/nested_sampling.py"]),
        ("nested", ["scripts/matched_removal.py"]),
        ("nested", ["scripts/sampling_search_rerun.py"]),
        ("pooled", ["scripts/sampling_recovery.py", "--jobs", str(args.jobs)]),
        ("separate", ["scripts/separate_group_recovery.py", "--jobs", str(args.jobs)]),
        ("summaries", ["scripts/summarize_sampling_recovery.py"]),
        ("summaries", ["scripts/summarize_separate_group_recovery.py"]),
        ("summaries", ["scripts/identity_zone_retention.py"]),
        ("summaries", ["scripts/summarize_identity_expansion.py"]),
        ("figures", ["scripts/standardize_report_figures.py", "--only", "plot_identity_expansion"]),
    ]
    start = next(i for i, (stage, _) in enumerate(commands) if stage == args.start)
    logpath = base / f"workflow-{time.time_ns()}.json"
    records = []
    for stage, command in commands[start:]:
        record = dict(stage=stage, command=[sys.executable, *command], started=time.time())
        records.append(record)
        logpath.write_text(json.dumps(records, indent=2) + "\n")
        print(f"Starting {stage}: {' '.join(command)}", flush=True)
        result = subprocess.run(record["command"], cwd=ROOT, env=env)
        record.update(returncode=result.returncode, finished=time.time())
        logpath.write_text(json.dumps(records, indent=2) + "\n")
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

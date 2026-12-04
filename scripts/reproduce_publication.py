"""Rebuild and audit study analyses and figures from saved checkpoints; no report is generated."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from twilight_zone_explorer.publication_verification import (
    compare_run,
    freeze_reference,
    require_generated,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reports/reproduction-runs"
MANIFEST = ROOT / "publication/input-manifest.json"
STAGES = {
    "analysis": [
        ["scripts/audit_focal_family_groups.py"],
        ["scripts/paired_recovery_comparison.py"],
        ["scripts/paired_target_comparison.py"],
        ["scripts/report_beta_contrast.py"],
        ["scripts/report_topology_interactive.py"],
        ["scripts/report_distance_spread.py"],
        ["scripts/summarize_sampling_recovery.py"],
        ["scripts/summarize_separate_group_recovery.py"],
        ["scripts/identity_zone_retention.py"],
        ["scripts/summarize_identity_expansion.py"],
    ],
    "figures": [
        ["scripts/standardize_report_figures.py"],
        ["scripts/report_noise_sensitivity.py"],
        ["scripts/ppk1_empirical_sampling.py", "--figures-only"],
    ],
    "interactive": [["scripts/export_interactive_figures.py"]],
    "export": [["scripts/export_analysis_assets.py"]],
    "validate": [["scripts/validate_publication.py"]],
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def required_inputs(manifest, stage):
    """Select frozen inputs and, for isolated stages, already-generated prerequisites.

    Legacy simulation inventory entries apply conservatively to every data stage.
    Empirical entries declare their consumers. Validate checks the exported assets
    themselves and does not require raw checkpoints.
    """
    rows = (
        []
        if stage == "validate"
        else [
            row for row in manifest["files"] if stage == "all" or stage in row.get("stages", STAGES)
        ]
    )
    if stage != "all":
        rows += [{"path": path} for path in manifest.get("stage_prerequisites", {}).get(stage, [])]
    assets_path = ROOT / "reports/publication-assets/manifest.json"
    if stage in {"export", "validate"}:
        rows.append({"path": "reports/publication-assets/manifest.json"})
    if stage in {"export", "validate"} and assets_path.is_file():
        assets = json.loads(assets_path.read_text())
        exported = [row for figure in assets["figures"] for row in figure["files"]]
        if stage == "validate":
            exported += assets["tables"] + assets["additional_data"]
        rows += [
            {
                "path": "reports/publication-assets/" + row["path"],
                **({"sha256": row["sha256"]} if stage == "validate" else {}),
            }
            for row in exported
        ]
    # Frozen rows take precedence over presence-only stage prerequisites.
    return list({row["path"]: row for row in reversed(rows)}.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["all", *STAGES], default="all")
    p.add_argument("--check-inputs", action="store_true")
    p.add_argument("--verify-input-hashes", action="store_true")
    p.add_argument("--reference", default="HEAD", help="Immutable Git commit to reproduce")
    p.add_argument(
        "--allow-output-differences",
        action="store_true",
        help="Finish generating outputs even when their comparison to the reference differs",
    )
    p.add_argument(
        "--record-inputs",
        action="store_true",
        help="Refresh checkpoint manifest from a complete successful build",
    )
    args = p.parse_args()
    if args.record_inputs and args.stage != "all":
        p.error("--record-inputs requires --stage all")
    if args.record_inputs and args.allow_output_differences:
        p.error("--record-inputs requires a matching reference")
    if MANIFEST.exists() and not args.record_inputs:
        manifest = json.loads(MANIFEST.read_text())
        inputs = required_inputs(manifest, args.stage)
        missing = [r["path"] for r in inputs if not (ROOT / r["path"]).is_file()]
        if missing:
            guidance = ""
            if args.stage == "interactive" and set(missing).intersection(
                manifest.get("stage_prerequisites", {}).get("interactive", [])
            ):
                guidance = (
                    "\nGenerate the missing interactive figure prerequisites with:\n"
                    "python scripts/reproduce_publication.py --stage analysis\n"
                    "Then retry the interactive stage.\n"
                )
            p.exit(
                1,
                "Required publication inputs are missing:\n"
                + "\n".join(missing)
                + guidance
                + "\nSee docs/publication-reproduction.md\n",
            )
        if args.verify_input_hashes:
            changed = [
                r["path"]
                for r in inputs
                if "sha256" in r and digest(ROOT / r["path"]) != r["sha256"]
            ]
            if changed:
                p.exit(1, "Checkpoint hashes differ:\n" + "\n".join(changed) + "\n")
        print(f"Found all {len(inputs)} required files for stage {args.stage}.", flush=True)
    elif not args.record_inputs or args.check_inputs:
        p.exit(
            1, "No input manifest yet; first complete --record-inputs with the saved study data.\n"
        )
    if args.check_inputs:
        return
    from twilight_zone_explorer.numerical_environment import numerical_environment

    os.chdir(ROOT)
    RUN.mkdir(parents=True, exist_ok=True)
    reference = Path(tempfile.mkdtemp(prefix="reference-", dir=RUN)) / "checkout"
    reference_commit = freeze_reference(ROOT, reference, args.reference)
    candidate_manifest = RUN / "candidate-manifest.json"
    assets = json.loads((ROOT / "reports/publication-assets/manifest.json").read_text())
    if args.stage == "validate":
        # Validate current rendering/inventory; the independent Git comparison below
        # establishes equivalence even when PDF dates or SVG IDs have changed.
        for row in (
            [r for f in assets["figures"] for r in f["files"]]
            + assets["tables"]
            + assets["additional_data"]
        ):
            row["sha256"] = digest(ROOT / "reports/publication-assets" / row["path"])
    candidate_manifest.write_text(json.dumps(assets, indent=2) + "\n")
    (RUN / "comparison.json").write_text(
        json.dumps(
            {
                "status": "running",
                "reference_commit": reference_commit,
                "stage": args.stage,
                "input_manifest_sha256": digest(MANIFEST) if MANIFEST.exists() else None,
            },
            indent=2,
        )
        + "\n"
    )
    (ROOT / "reports/publication-assets/figures").mkdir(parents=True, exist_ok=True)
    environment = dict(python=sys.version, platform=platform.platform(), packages={})
    environment["numerical_environment"] = numerical_environment()
    for name in [
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
        "arcadia-pycolor",
        "statsmodels",
        "pyarrow",
        "biopython",
        "beautifulsoup4",
        "pydantic",
        "pypdf",
        "pillow",
    ]:
        environment["packages"][name] = importlib.metadata.version(name)
    (RUN / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    env["TZE_PUBLICATION_MANIFEST"] = str(candidate_manifest)
    env.pop("TZE_GROUPING_FIGURES", None)
    selection = ROOT / "publication/grouping-dataset.json"
    if selection.exists():
        grouping = json.loads(selection.read_text())
        # A historical override in the caller's shell must not change publication data.
        env["TZE_GROUPING_RESULTS"] = str(ROOT / grouping["results_directory"])

    written, inputs, commands = set(), set(), []
    comparisons = {}
    stage_requirements = {}
    stages = STAGES if args.stage == "all" else [args.stage]
    for stage in stages:
        stage_written, stage_reads = set(), set()
        for i, command in enumerate(STAGES[stage]):
            print(f'[{stage}] {" ".join(command)}', flush=True)
            log = RUN / f"{stage}-{i}-files.json"
            output = RUN / f"{stage}-{i}.log"
            with output.open("w") as stream:
                result = subprocess.run(
                    [sys.executable, "scripts/publication_stage.py", str(log), *command],
                    cwd=ROOT,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            commands.append(
                dict(
                    stage=stage,
                    command=command,
                    returncode=result.returncode,
                    log=str(output.relative_to(ROOT)),
                )
            )
            (RUN / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
            if result.returncode:
                print(output.read_text()[-8000:])
                p.exit(result.returncode, f"Failed; see {output}\n")
            for action, path in json.loads(log.read_text()):
                if action == "write":
                    written.add(path)
                    stage_written.add(path)
                elif path not in written and (ROOT / path).is_file():
                    inputs.add(path)
                if action == "read" and path not in stage_written and (ROOT / path).is_file():
                    stage_reads.add(path)
        stage_requirements[stage] = stage_reads
        try:
            require_generated(ROOT, stage, stage_written)
        except ValueError as error:
            (RUN / "comparison.json").write_text(
                json.dumps(
                    {
                        "status": "incomplete",
                        "reference_commit": reference_commit,
                        "stage": stage,
                        "error": str(error),
                    },
                    indent=2,
                )
                + "\n"
            )
            p.exit(1, str(error) + "\n")
        stage_comparison = compare_run(ROOT, reference, stage)
        comparisons[stage] = stage_comparison
        if stage_comparison["status"] != "reproduced" and not args.allow_output_differences:
            stage_comparison.update(reference_commit=reference_commit, stage=stage)
            (RUN / "comparison.json").write_text(json.dumps(stage_comparison, indent=2) + "\n")
            p.exit(
                1,
                f"Stage {stage} differs from the frozen reference; see {RUN / 'comparison.json'}\n",
            )
    comparison = compare_run(ROOT, reference, args.stage)
    if any(stage["status"] == "differs" for stage in comparisons.values()):
        comparison["status"] = "differs"
    comparison.update(
        reference_commit=reference_commit,
        stage=args.stage,
        stages=comparisons,
        input_manifest_sha256=digest(MANIFEST) if MANIFEST.exists() else None,
    )
    (RUN / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    if comparison["status"] != "reproduced" and not args.allow_output_differences:
        changed = [r["path"] for r in comparison["files"] if r["status"] == "differs"]
        p.exit(
            1,
            "Publication outputs differ from the frozen reference:\n"
            + "\n".join(changed)
            + f"\nSee {RUN / 'comparison.json'}\n",
        )
    if args.record_inputs:
        rows = [
            dict(
                path=name,
                bytes=(ROOT / name).stat().st_size,
                sha256=digest(ROOT / name),
                stages=[
                    stage for stage, required in stage_requirements.items() if name in required
                ],
            )
            for name in sorted(inputs)
        ]
        MANIFEST.write_text(
            json.dumps(
                dict(
                    description=(
                        "Files read before generation in a complete publication build, "
                        "restore saved results checkpoints separately."
                    ),
                    files=rows,
                    stage_prerequisites={
                        stage: sorted(required - inputs)
                        for stage, required in stage_requirements.items()
                    },
                ),
                indent=2,
            )
            + "\n"
        )
        (ROOT / "publication/build-environment.json").write_text(
            json.dumps(environment, indent=2) + "\n"
        )
        print(f'Recorded {len(rows)} input files ({sum(r["bytes"] for r in rows)/1e9:.2f} GB).')
    source_files = [
        p
        for folder in ["scripts", "src", "config", "publication"]
        for p in (ROOT / folder).rglob("*")
        if p.is_file()
        and p.suffix in [".py", ".yaml", ".json", ".txt", ".lock", ".html", ".js", ".css", ".svg"]
        and "figures" not in p.parts
        and p.name != "twilight-zone-explorer.html"
    ]
    (RUN / "source-hashes.json").write_text(
        json.dumps({str(p.relative_to(ROOT)): digest(p) for p in sorted(source_files)}, indent=2)
        + "\n"
    )
    if comparison["status"] == "reproduced":
        print(f"Reproduced {len(comparison['files'])} outputs against {reference_commit}.")
    else:
        print(f"Generated outputs with differences from the reference {reference_commit}.")
    print(f"Comparison: {RUN / 'comparison.json'}. No simulations were launched.")


if __name__ == "__main__":
    main()

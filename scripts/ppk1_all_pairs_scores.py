"""Resume audited PPK1 all-pairs TM-align scoring, then run the small sampling analysis."""

import argparse
import fcntl
import hashlib
import io
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from shutil import which

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["query", "target", "qtm", "ttm", "rmsd", "id1", "id2", "idali", "qlen", "tlen", "nali"]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_scores(path, query, lengths):
    # TM-align appends a non-tabular total-CPU-time footer.
    lines = [line for line in path.read_text().splitlines() if len(line.split("\t")) == 11]
    frame = pd.read_csv(io.StringIO("\n".join(lines)), sep="\t", comment="#", names=FIELDS)
    for column in ["query", "target"]:
        frame[column] = frame[column].map(lambda x: Path(x).stem)
    if (
        not frame["query"].eq(query).all()
        or len(frame) != len(lengths)
        or set(frame.target) != set(lengths)
        or frame.target.duplicated().any()
    ):
        raise ValueError(f"Incomplete or duplicate structural row: {query}")
    for column, key in [("qlen", "query"), ("tlen", "target")]:
        if not frame[column].eq(frame[key].map(lengths)).all():
            raise ValueError("TM-align lengths disagree with structure audit")
    if not frame[["qtm", "ttm"]].apply(lambda x: x.between(0, 1)).all().all():
        raise ValueError("Invalid TM score")
    if not frame[frame.target.eq(query)][["qtm", "ttm"]].ge(0.99).all().all():
        raise ValueError("Invalid self-comparison")
    frame["mean_tm"] = (frame.qtm + frame.ttm) / 2
    return frame


def score_query(query, lengths, binary, models, targets, output):
    destination = output / "rows" / f"{query}.tsv"
    if destination.exists():
        read_scores(destination, query, lengths)
        return query, True
    partial = destination.with_suffix(".partial")
    command = [
        str(binary),
        str(models / f"{query}.pdb"),
        "-dir2",
        str(models) + "/",
        str(targets),
        "-suffix",
        ".pdb",
        "-outfmt",
        "2",
        "-fast",
    ]
    with partial.open("w") as handle, destination.with_suffix(".log").open("w") as log:
        subprocess.run(command, stdout=handle, stderr=log, check=True)
    read_scores(partial, query, lengths)
    partial.replace(destination)
    return query, False


def assemble(output, lengths):
    ids = sorted(lengths)
    index = {name: i for i, name in enumerate(ids)}
    matrix = np.full((len(ids), len(ids)), np.nan)
    for query in ids:
        frame = read_scores(output / "rows" / f"{query}.tsv", query, lengths)
        matrix[index[query], frame.target.map(index).to_numpy()] = frame.mean_tm
    if not np.isfinite(matrix).all():
        raise ValueError("Incomplete structural matrix")
    a, b = np.triu_indices(len(ids), 1)
    frame = pd.DataFrame(
        dict(
            protein_a=np.array(ids)[a],
            protein_b=np.array(ids)[b],
            symmetric_full_length_tm=(matrix[a, b] + matrix[b, a]) / 2,
            orientation_difference=np.abs(matrix[a, b] - matrix[b, a]),
        )
    )
    frame.to_parquet(output / "scores.parquet", index=False)
    return dict(
        n_proteins=len(ids),
        n_unique_pairs=len(frame),
        maximum_orientation_difference=float(frame.orientation_difference.max()),
        median_orientation_difference=float(frame.orientation_difference.median()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tmalign", type=Path, required=True, help="Path to the TM-align executable"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "results/ppk1_all_pairs")
    parser.add_argument(
        "--sampling-output",
        type=Path,
        help="Sampling results; custom runs default to OUTPUT/sampling",
    )
    parser.add_argument(
        "--figure-output", type=Path, help="Override the downstream figure directory"
    )
    parser.add_argument("--skip-sampling", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    args.tmalign = args.tmalign.resolve()
    if not which(str(args.tmalign)):
        parser.error("--tmalign must point to an executable file")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (args.output / "rows").mkdir(exist_ok=True)
    models = ROOT / "data/experimental/ppk1/structures"
    audit_path = ROOT / "results/ppk1_structure_pilot/structure_audit.csv"
    audit = pd.read_csv(audit_path)
    lengths = dict(zip(audit.accession, audit.n_residues, strict=True))
    for row in audit.itertuples():
        if sha256(models / f"{row.accession}.pdb") != row.sha256:
            raise ValueError(f"Structure changed since audit: {row.accession}")
    identity = dict(
        script_sha256=sha256(Path(__file__)),
        binary_sha256=sha256(args.tmalign),
        audit_sha256=sha256(audit_path),
        method="TM-align -fast; average both full-chain normalizations and both query orientations",
        output_precision="TM-align -outfmt 2 reports four decimal places per score",
    )
    manifest = args.output / "run_identity.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Run inputs changed; use a separate output directory")
    manifest.write_text(json.dumps(identity, indent=2) + "\n")
    targets = args.output / "targets.txt"
    targets.write_text("\n".join(sorted(lengths)) + "\n")
    started = time.monotonic()
    completed, computed = 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(score_query, query, lengths, args.tmalign, models, targets, args.output)
            for query in sorted(lengths)
        ]
        for future in as_completed(futures):
            try:
                query, cached = future.result()
            except Exception:
                for pending in futures:
                    pending.cancel()
                raise
            completed += 1
            computed += not cached
            elapsed = time.monotonic() - started
            status = dict(
                state="scoring",
                completed_rows=completed,
                total_rows=len(lengths),
                newly_computed_rows=computed,
                elapsed_seconds=elapsed,
                last_query=query,
                estimated_remaining_hours=(
                    elapsed / computed * (len(lengths) - completed) / 3600 if computed else None
                ),
            )
            (args.output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
            print(json.dumps(status), flush=True)
    validation = assemble(args.output, lengths)
    provenance = dict(
        **identity,
        **validation,
        workers=args.workers,
        scoring_session_seconds=time.monotonic() - started,
    )
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    status["state"] = "scoring_complete"
    (args.output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    if not args.skip_sampling:
        subprocess.run(
            sampling_command(args.output, args.sampling_output, args.figure_output), check=True
        )
        status["state"] = "sampling_complete"
        (args.output / "status.json").write_text(json.dumps(status, indent=2) + "\n")


def sampling_command(output, sampling_output=None, figure_output=None):
    """Keep alternative scoring runs isolated through sampling and figure export."""
    canonical = output.resolve() == (ROOT / "results/ppk1_all_pairs").resolve()
    sampling_output = sampling_output or (
        ROOT / "results/ppk1_empirical_sampling" if canonical else output / "sampling"
    )
    if figure_output is None:
        figure_output = (
            ROOT / "reports/publication-assets/figures"
            if canonical
            and sampling_output.resolve() == (ROOT / "results/ppk1_empirical_sampling").resolve()
            else sampling_output / "figures"
        )
    return [
        sys.executable,
        str(ROOT / "scripts/ppk1_empirical_sampling.py"),
        "--scores",
        str(output / "scores.parquet"),
        "--output",
        str(sampling_output),
        "--figure-output",
        str(figure_output),
    ]


if __name__ == "__main__":
    main()

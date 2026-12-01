"""Audit the archived PPK1 structures and pilot exhaustive structural scoring."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from audit_ppk1_inputs import PREFIX, records
from audit_ppk1_inputs import audit as audit_inputs
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "query",
    "target",
    "qlen",
    "tlen",
    "alnlen",
    "qcov",
    "tcov",
    "qtmscore",
    "ttmscore",
    "alntmscore",
    "rmsd",
    "fident",
    "cigar",
]


def file_hash(path, algorithm="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def inspect_pdb(payload, expected_sequence):
    """Require one complete AlphaFold chain and report its CA confidence values."""
    lines = payload.decode("ascii").splitlines()
    title = " ".join(line[10:].strip() for line in lines if line.startswith("TITLE"))
    if "ALPHAFOLD" not in title.upper():
        raise ValueError("Model is not identified as an AlphaFold prediction")
    if sum(line.startswith("MODEL ") for line in lines) > 1:
        raise ValueError("Multiple structural models")
    residues, confidence, coordinates, chains = {}, [], [], set()
    for line in lines:
        if not line.startswith("ATOM  ") or line[12:16].strip() != "CA":
            continue
        if line[16] not in (" ", "A"):
            continue
        key = line[21:27]
        if key in residues:
            raise ValueError("Duplicate CA residue")
        chains.add(line[21])
        residues[key] = seq1(line[17:20])
        confidence.append(float(line[60:66]))
        coordinates.append([float(line[i : i + 8]) for i in [30, 38, 46]])
    if len(chains) != 1:
        raise ValueError("Expected one protein chain")
    if "".join(residues.values()) != expected_sequence:
        raise ValueError("CA sequence does not match the archived FASTA")
    values = np.array(confidence)
    if not np.isfinite(coordinates).all() or not np.isfinite(values).all():
        raise ValueError("Nonfinite structure coordinates or confidence")
    if ((values < 0) | (values > 100)).any():
        raise ValueError("Confidence outside the pLDDT range")
    return dict(
        n_residues=len(residues),
        chain=next(iter(chains)),
        sequence_match=True,
        mean_plddt=float(values.mean()),
        minimum_plddt=float(values.min()),
        fraction_plddt_below_70=float((values < 70).mean()),
        fraction_plddt_below_50=float((values < 50).mean()),
        title=title,
    )


def extract_cohort(archive, destination, sequences, manifest):
    entry = next(x for x in manifest["deferred_inputs"] if x["filename"] == archive.name)
    if (
        archive.stat().st_size != entry["size"]
        or "md5:" + file_hash(archive, "md5") != entry["checksum"]
    ):
        raise ValueError("Structure archive failed size/checksum verification")
    destination.mkdir(parents=True, exist_ok=True)
    found, rows = set(), []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = Path(member.name)
            accession = name.stem
            if name.suffix != ".pdb" or accession not in sequences:
                continue
            if not member.isfile() or accession in found:
                raise ValueError(f"Duplicate or nonregular structure: {member.name}")
            found.add(accession)
            payload = tar.extractfile(member).read()
            try:
                row = inspect_pdb(payload, sequences[accession])
            except ValueError as error:
                raise ValueError(f"{accession}: {error}") from error
            row.update(
                accession=accession,
                archive_member=member.name,
                sha256=hashlib.sha256(payload).hexdigest(),
            )
            # Write only fixed accession filenames, never paths supplied by the archive.
            (destination / f"{accession}.pdb").write_bytes(payload)
            rows.append(row)
    if found != sequences.keys():
        raise ValueError(f"Archive is missing {len(sequences.keys() - found)} cohort models")
    return pd.DataFrame(rows).sort_values("accession")


def validate_scores(frame, lengths):
    frame = frame.copy()
    for column in ["query", "target"]:
        frame[column] = frame[column].map(lambda x: Path(x).stem)
        if set(frame[column]) != set(lengths):
            raise ValueError("Structural search identifiers do not match the pilot")
    if frame.duplicated(["query", "target"]).any() or len(frame) != len(lengths) ** 2:
        raise ValueError("Structural search is not a complete directed all-pairs matrix")
    for side, column in [("query", "qlen"), ("target", "tlen")]:
        if not frame[side].map(lengths).eq(frame[column]).all():
            raise ValueError("Structural search lengths do not match the archived sequences")
    for column in ["qcov", "tcov", "qtmscore", "ttmscore", "fident"]:
        if not frame[column].between(0, 1).all():
            raise ValueError(f"Invalid structural output: {column}")
    # Foldseek 10's exporter normalizes alntmscore by end-start (without +1).
    # Preserve that raw diagnostic, including values above one; never clip it
    # or substitute it for the validated full-length primary-score candidate.
    if not np.isfinite(frame.alntmscore).all() or not frame.alntmscore.ge(0).all():
        raise ValueError("Invalid raw alignment-normalized score")
    matched = []
    for row in frame.itertuples():
        runs = re.findall(r"(\d+)([MID])", row.cigar)
        if "".join(n + op for n, op in runs) != row.cigar:
            raise ValueError("Invalid alignment CIGAR")
        if sum(int(n) for n, _ in runs) != row.alnlen:
            raise ValueError("CIGAR does not match reported alignment length")
        matched.append(sum(int(n) for n, op in runs if op == "M"))
    frame["aligned_residue_pairs"] = matched
    frame["paired_qcov"] = frame.aligned_residue_pairs / frame.qlen
    frame["paired_tcov"] = frame.aligned_residue_pairs / frame.tlen
    if (
        not frame[["paired_qcov", "paired_tcov"]].gt(0).all().all()
        or not frame[["paired_qcov", "paired_tcov"]].le(1).all().all()
    ):
        raise ValueError("Invalid aligned-residue coverage")
    diagonal = frame[frame["query"].eq(frame["target"])]
    if not diagonal[["qtmscore", "ttmscore", "alntmscore"]].ge(0.99).all().all():
        raise ValueError("Self-alignment score is unexpectedly low")
    return frame


def symmetric_pairs(frame):
    """Average both length normalizations and both alignment query orientations."""
    frame = frame[frame["query"].ne(frame["target"])].copy()
    frame["protein_a"] = frame[["query", "target"]].min(axis=1)
    frame["protein_b"] = frame[["query", "target"]].max(axis=1)
    frame["full_length_mean_tm"] = (frame.qtmscore + frame.ttmscore) / 2
    frame["minimum_coverage"] = frame[["paired_qcov", "paired_tcov"]].min(axis=1)
    pairs = (
        frame.groupby(["protein_a", "protein_b"])
        .agg(
            n_orientations=("full_length_mean_tm", "size"),
            symmetric_full_length_tm=("full_length_mean_tm", "mean"),
            orientation_score_min=("full_length_mean_tm", "min"),
            orientation_score_max=("full_length_mean_tm", "max"),
            symmetric_alignment_tm=("alntmscore", "mean"),
            minimum_coverage=("minimum_coverage", "min"),
        )
        .reset_index()
    )
    if not pairs.n_orientations.eq(2).all():
        raise ValueError("Both query orientations are required")
    pairs["orientation_difference"] = pairs.orientation_score_max - pairs.orientation_score_min
    pairs["normalization_difference"] = (
        pairs.symmetric_alignment_tm - pairs.symmetric_full_length_tm
    )
    return pairs


def run_scores(binary, models, output, lengths, fast, threads):
    output.mkdir(parents=True, exist_ok=True)
    command = [
        str(binary),
        "easy-search",
        str(models),
        str(models),
        str(output / "scores.tsv"),
        str(output / "tmp"),
        "--alignment-type",
        "1",
        "--tmalign-fast",
        str(fast),
        "--exhaustive-search",
        "1",
        "--max-seqs",
        str(len(lengths)),
        "--threads",
        str(threads),
        "--coord-store-mode",
        "1",
        "--exact-tmscore",
        "1",
        "-c",
        "0",
        "--min-seq-id",
        "0",
        "--tmscore-threshold",
        "0",
        "--lddt-threshold",
        "0",
        "-e",
        "1000000",
        "--format-output",
        ",".join(FIELDS),
    ]
    started = time.monotonic()
    with (output / "foldseek.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.monotonic() - started
    scores = validate_scores(pd.read_csv(output / "scores.tsv", sep="\t", names=FIELDS), lengths)
    scores.to_csv(output / "audited_scores.csv", index=False)
    pairs = symmetric_pairs(scores)
    pairs.to_csv(output / "symmetric_pairs.csv", index=False)
    return pairs, dict(
        command=command,
        seconds=elapsed,
        n_proteins=len(lengths),
        n_directed_scores=len(scores),
        n_unique_pairs=len(pairs),
        maximum_orientation_difference=float(pairs.orientation_difference.max()),
        median_normalization_difference=float(pairs.normalization_difference.median()),
        minimum_reciprocal_coverage=float(pairs.minimum_coverage.min()),
        pairs_below_80_percent_coverage=int(pairs.minimum_coverage.lt(0.8).sum()),
        raw_alignment_scores_above_one=int(scores.alntmscore.gt(1).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foldseek", type=Path, required=True)
    parser.add_argument("--tmalign", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/ppk1_structure_pilot")
    args = parser.parse_args()
    manifest_path = ROOT / "docs/evidence/ppk1/input-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source = ROOT / "data/experimental/ppk1/source"
    audit_inputs(source, manifest_path)
    sequences = records(source / f"{PREFIX}.fasta")
    sequences.pop(manifest["outgroup_accession"])
    archive = source / "ppk1_structures.tar.gz"
    structures = source.parent / "structures"
    args.output.mkdir(parents=True, exist_ok=True)
    audit = extract_cohort(archive, structures, sequences, manifest)
    audit.to_csv(args.output / "structure_audit.csv", index=False)
    print(f"Verified {len(audit)} original cohort structures", flush=True)
    pilot_path = ROOT / "results/ppk1_all_pairs_preflight/pilot_cohort.csv"
    pilot = pd.read_csv(pilot_path)
    ids = pilot.accession.tolist()
    if len(ids) != 32 or len(set(ids)) != 32:
        raise ValueError("Expected the fixed 32-protein pilot cohort")
    lengths = {name: len(sequences[name]) for name in ids}
    slow_ids = [ids[i] for i in [0, 1, 5, 6, 10, 11, 20, 31]]
    for folder, chosen in [("pilot_models", ids), ("slow_check_models", slow_ids)]:
        destination = args.output / folder
        destination.mkdir(exist_ok=True)
        if set(destination.glob("*.pdb")) - {destination / f"{name}.pdb" for name in chosen}:
            raise ValueError("Pilot directory contains unexpected structures")
        for name in chosen:
            shutil.copy2(structures / f"{name}.pdb", destination / f"{name}.pdb")
    pairs, fast = run_scores(
        args.foldseek, args.output / "pilot_models", args.output / "fast", lengths, 1, args.threads
    )
    print("Complete 32-protein fast pilot", flush=True)
    slow_pairs, slow = run_scores(
        args.foldseek,
        args.output / "slow_check_models",
        args.output / "slow",
        {x: lengths[x] for x in slow_ids},
        0,
        args.threads,
    )
    comparison = pairs.merge(slow_pairs, on=["protein_a", "protein_b"], suffixes=("_fast", "_slow"))
    comparison["fast_minus_slow"] = (
        comparison.symmetric_full_length_tm_fast - comparison.symmetric_full_length_tm_slow
    )
    comparison.to_csv(args.output / "fast_slow_comparison.csv", index=False)
    standalone = None
    if args.tmalign:
        checks = []
        fast_scores = pd.read_csv(args.output / "fast/audited_scores.csv")
        for other in [ids[1], ids[10], ids[-1]]:
            for query, target in [(ids[0], other), (other, ids[0])]:
                command = [
                    str(args.tmalign),
                    str(structures / f"{query}.pdb"),
                    str(structures / f"{target}.pdb"),
                    "-fast",
                ]
                raw = subprocess.check_output(command, text=True)
                (args.output / f"tmalign_{query}_{target}.txt").write_text(raw)
                values = re.findall(
                    r"TM-score=\s*([0-9.]+).*normalized by length of Chain_[12]", raw
                )
                if len(values) != 2:
                    raise ValueError("Could not parse standalone TM-align scores")
                expected = fast_scores[
                    fast_scores["query"].eq(query) & fast_scores["target"].eq(target)
                ].iloc[0]
                checks.append(
                    dict(
                        query=query,
                        target=target,
                        standalone_query_tm=float(values[0]),
                        standalone_target_tm=float(values[1]),
                        foldseek_query_tm=expected.qtmscore,
                        foldseek_target_tm=expected.ttmscore,
                    )
                )
        checked = pd.DataFrame(checks)
        checked.to_csv(args.output / "standalone_checks.csv", index=False)
        standalone = dict(
            tool_sha256=file_hash(args.tmalign),
            n_directed_checks=len(checked),
            maximum_score_difference=float(
                max(
                    (checked.standalone_query_tm - checked.foldseek_query_tm).abs().max(),
                    (checked.standalone_target_tm - checked.foldseek_target_tm).abs().max(),
                )
            ),
        )
    result = dict(
        schema="ppk1-structure-pilot/v1",
        n_cohort_structures=len(audit),
        archive_md5=file_hash(archive, "md5"),
        manifest_sha256=file_hash(manifest_path),
        script_sha256=file_hash(Path(__file__)),
        pilot_selection_sha256=file_hash(pilot_path),
        tool_sha256=file_hash(args.foldseek),
        tool_version=subprocess.check_output([str(args.foldseek), "version"], text=True).strip(),
        fast=fast,
        slow=slow,
        standalone_tmalign=standalone,
        maximum_fast_slow_difference=float(comparison.fast_minus_slow.abs().max()),
        median_fast_slow_difference=float(comparison.fast_minus_slow.abs().median()),
        cohort_confidence_median=float(audit.mean_plddt.median()),
        primary_score_status="Candidate only; review pilot before full matrix",
        candidate_score=(
            "Mean of query- and target-length-normalized TM scores, "
            "averaged over both query orientations"
        ),
        caveats=[
            "Not a TM score normalized by the average protein length",
            "Raw alntmscore has an end-start normalization issue in this Foldseek release; "
            "values above one are retained and counted, not used as the primary score",
            "No structural score or coverage filter; incomplete comparisons fail validation",
            "Pilot enriched for length extremes; not a random cohort sample",
        ],
    )
    (args.output / "provenance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

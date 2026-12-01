"""Audit the archived PPK1 cohort without fitting curves or running clustering."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from Bio import Phylo, SeqIO
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "2023-08-14-ppk1-pseud-reps-modf"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    rows = list(SeqIO.parse(path, "fasta"))
    result = {row.id: str(row.seq) for row in rows}
    require(len(rows) == len(result), f"Duplicate sequence identifiers: {path}")
    require(bool(rows), f"Empty sequence file: {path}")
    return result


def accession(label):
    return re.sub(r"-F\d+-model_v\d+\.pdb$", "", label.removeprefix("AF-"))


def table(path, id_column):
    with path.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    result = {row[id_column]: row for row in rows}
    require(len(rows) == len(result), f"Duplicate identifiers: {path}")
    return result


def audit(source, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    checked = []
    for item in manifest["files"]:
        payload = (source / item["filename"]).read_bytes()
        require(len(payload) == item["bytes"], f"Size mismatch: {item['filename']}")
        require(
            hashlib.sha256(payload).hexdigest() == item["sha256"],
            f"SHA256 mismatch: {item['filename']}",
        )
        if "archive_checksum" in item:
            algorithm, expected = item["archive_checksum"].split(":")
            require(
                hashlib.new(algorithm, payload).hexdigest() == expected,
                f"Archive checksum mismatch: {item['filename']}",
            )
        checked.append(item["filename"])

    reference, outgroup = manifest["reference_accession"], manifest["outgroup_accession"]
    sequences = records(source / f"{PREFIX}.fasta")
    alignment = records(source / f"{PREFIX}.aln")
    tree = Phylo.read(source / f"{PREFIX}.tre", "newick")
    tips = tree.get_terminals()
    tip_ids = {tip.name for tip in tips}
    require(len(tip_ids) == len(tips), "Duplicate tree tips")
    require(tip_ids == sequences.keys() == alignment.keys(), "Cohort identifiers differ")
    require({reference, outgroup} <= tip_ids, "Reference or outgroup missing")
    require(
        all(sequences[key] == alignment[key].replace("-", "") for key in tip_ids),
        "Ungapped alignment differs from FASTA",
    )
    alignment_lengths = {len(value) for value in alignment.values()}
    require(len(alignment_lengths) == 1, "Unequal alignment lengths")
    branches = [node.branch_length for node in tree.find_clades() if node is not tree.root]
    require(
        all(value is not None and np.isfinite(value) and value >= 0 for value in branches),
        "Missing, negative or nonfinite branch length",
    )
    metadata = table(source / "all-filtered-ppk1-accessions.tsv", "Entry")
    clusters = table(source / "struclusters_features.tsv", "protid")
    require(tip_ids <= metadata.keys(), "Missing cohort metadata")
    require(tip_ids <= clusters.keys(), "Missing original structural cluster labels")
    require(
        all(int(metadata[key]["Length"]) == len(sequences[key]) for key in tip_ids),
        "Metadata and FASTA lengths differ",
    )
    cohort = tip_ids - {outgroup}
    require(
        all(metadata[key]["Phylum"] == "Pseudomonadota" for key in cohort),
        "Non-Pseudomonadota accession in proposed cohort",
    )
    distances = {tip.name: tree.distance(reference, tip) for tip in tips}
    soup = BeautifulSoup((source / "phylo-distance-comps.html").read_text(), "html.parser")
    widgets = [json.loads(tag.string) for tag in soup.find_all("script", type="application/json")]
    traces = [trace for widget in widgets for trace in widget.get("x", {}).get("data", [])]
    require(len(traces) == 2, "Expected the two original reference-comparison traces")
    comparisons = {}
    sequence_rows = None
    for index, kind in enumerate(["sequence", "structure"]):
        with (source / f"{reference}_CAP_ppk1_{kind}s_search.m8").open() as handle:
            rows = list(csv.reader(handle, delimiter="\t"))
        require(all(len(row) == (12 if index == 0 else 11) for row in rows), "Bad M8 width")
        require(all(accession(row[0]) == reference for row in rows), "Unexpected query")
        by_target = {accession(row[1]): row for row in rows}
        require(len(by_target) == len(rows), "Duplicate search targets")
        require(cohort <= by_target.keys(), f"Missing {kind} comparison")
        values = {key: float(by_target[key][2 if index == 0 else 4]) for key in cohort}
        require(all(0 <= value <= 1 for value in values.values()), "Score outside [0, 1]")
        expected = np.array(sorted((distances[key], value) for key, value in values.items()))
        trace = traces[index]
        archived = np.array(sorted(zip(trace["x"], trace["y"], strict=True)))
        require(expected.shape == archived.shape, "Published point count differs")
        require(
            np.allclose(expected, archived, rtol=0, atol=1e-8),
            "Archived tree and scores do not reproduce published point coordinates",
        )
        comparisons[kind] = {
            "search_rows": len(rows),
            "cohort_observations_including_self": len(values),
            "missing_cohort_targets": 0,
            "nonself_score_range": [
                min(value for key, value in values.items() if key != reference),
                max(value for key, value in values.items() if key != reference),
            ],
            "published_coordinate_multiset_max_absolute_error": np.abs(expected - archived)
            .max(axis=0)
            .tolist(),
        }
        if index == 0:
            sequence_rows = by_target

    # Existing alignment spans provide a screening diagnostic, not a new MMseqs run.
    span_failures = []
    for key in sorted(cohort - {reference}):
        row = sequence_rows[key]
        qcov = (int(row[7]) - int(row[6]) + 1) / len(sequences[reference])
        tcov = (int(row[9]) - int(row[8]) + 1) / len(sequences[key])
        if not (float(row[2]) >= 0.3 and min(qcov, tcov) >= 0.8 and float(row[10]) <= 0.001):
            span_failures.append(key)
    depths = tree.depths()
    return {
        "schema": "ppk1-input-audit/v1",
        "status": "passed",
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "verified_files": checked,
        "cohort": {
            "archived_sequences_alignment_rows_and_tree_tips": len(tips),
            "outgroup_excluded": outgroup,
            "reference_retained": reference,
            "pseudomonadota_proteins": len(cohort),
            "nonself_reference_comparisons": len(cohort) - 1,
            "unique_nonself_all_pairs": len(cohort) * (len(cohort) - 1) // 2,
            "all_identifiers_match": True,
            "all_ungapped_sequences_match": True,
            "phylum_counts_including_outgroup": dict(
                Counter(metadata[key]["Phylum"] for key in sorted(tip_ids))
            ),
            "sequence_length_range_aa": [
                min(map(len, sequences.values())),
                max(map(len, sequences.values())),
            ],
            "alignment_columns": next(iter(alignment_lengths)),
        },
        "tree": {
            "all_nonroot_branch_lengths_finite_and_nonnegative": True,
            "root_to_tip_range": [
                min(depths[tip] for tip in tips),
                max(depths[tip] for tip in tips),
            ],
            "reference_distance_range_excluding_outgroup": [
                min(distances[k] for k in cohort),
                max(distances[k] for k in cohort),
            ],
            "published_coordinates_match_archived_tree": True,
            "comparison_method": "Coordinate multisets; plot tooltips lack target accessions",
        },
        "comparisons": comparisons,
        "existing_reference_search_screen": {
            "identity_threshold": 0.3,
            "reciprocal_span_coverage_threshold": 0.8,
            "evalue_threshold": 0.001,
            "qualifying_nonself_reference_links": len(cohort) - 1 - len(span_failures),
            "proteins_connected_through_reference_if_these_links_are_retained": (
                len(cohort) - len(span_failures)
            ),
            "nonqualifying_targets": span_failures,
            "interpretation": (
                "Span-based audit of saved one-reference hits, not a rerun or all-pairs "
                "grouping result; missing spokes may connect through other proteins."
            ),
        },
        "unresolved": [
            "Predicted structures and their confidence have not yet been audited.",
            "Query and target filenames use model_v4 and model_v1; verify archived models.",
            "Saved Foldseek alntmscore is alignment-normalized; assess coverage and "
            "normalization before defining symmetric all-pairs scores.",
            "All-pairs sequence links and structural scores are not yet computed.",
            "The observed cohort was already reduced by 80% sequence clustering; "
            "it is not a complete natural family.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/experimental/ppk1/source")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "docs/evidence/ppk1/input-manifest.json"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/reproduction-runs/ppk1-input-audit.json"
    )
    args = parser.parse_args()
    result = audit(args.source, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

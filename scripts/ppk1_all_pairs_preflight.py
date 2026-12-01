"""Prepare the fixed PPK1 cohort, all tree distances and sequence-link audit."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from audit_ppk1_inputs import PREFIX, audit, records
from Bio import Phylo
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["query", "target", "fident", "qcov", "tcov", "evalue", "alnlen", "qlen", "tlen"]


def pair_distances(tree, ids):
    """Compute unique leaf distances using the unchanged weighted tree graph."""
    nodes = list(tree.find_clades(order="preorder"))
    indices = {node: i for i, node in enumerate(nodes)}
    tips = {node.name: indices[node] for node in tree.get_terminals()}
    rows, cols, weights = [], [], []
    for parent in nodes:
        for child in parent.clades:
            rows.extend([indices[parent], indices[child]])
            cols.extend([indices[child], indices[parent]])
            weights.extend([child.branch_length, child.branch_length])
    graph = csr_matrix((weights, (rows, cols)), shape=(len(nodes), len(nodes)))
    leaf_indices = [tips[name] for name in ids]
    matrix = dijkstra(graph, directed=False, indices=leaf_indices)[:, leaf_indices]
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
        raise ValueError("Invalid tree distance matrix")
    a, b = np.triu_indices(len(ids), 1)
    return pd.DataFrame(
        {"protein_a": np.array(ids)[a], "protein_b": np.array(ids)[b], "distance": matrix[a, b]}
    )


def group_summary(hits, ids, thresholds):
    index = {name: i for i, name in enumerate(ids)}
    if not set(hits["query"]) <= index.keys() or not set(hits["target"]) <= index.keys():
        raise ValueError("Search contains identifiers outside the fixed cohort")
    if hits.duplicated(["query", "target"]).any():
        raise ValueError("Multiple alignments per directed sequence pair")
    for column in ["fident", "qcov", "tcov"]:
        if not hits[column].between(0, 1).all():
            raise ValueError(f"Invalid {column}")
    rows = []
    members = []
    for threshold in thresholds:
        keep = hits[
            hits.fident.ge(threshold)
            & hits.qcov.ge(0.8)
            & hits.tcov.ge(0.8)
            & hits.evalue.le(0.001)
            & hits["query"].ne(hits["target"])
        ]
        i = keep["query"].map(index).to_numpy()
        j = keep["target"].map(index).to_numpy()
        graph = csr_matrix((np.ones(len(keep)), (i, j)), shape=(len(ids), len(ids)))
        count, labels = connected_components(graph, directed=False)
        sizes = np.bincount(labels)
        pairs = int(np.sum(sizes * (sizes - 1) // 2))
        rows.append(
            dict(
                identity_threshold=threshold,
                n_groups=int(count),
                largest_group=int(sizes.max()),
                singletons=int((sizes == 1).sum()),
                retained_pairs=pairs,
                retained_pair_fraction=pairs / (len(ids) * (len(ids) - 1) // 2),
            )
        )
        members.extend(
            dict(identity_threshold=threshold, accession=name, group=int(group))
            for name, group in zip(ids, labels, strict=True)
        )
    return pd.DataFrame(rows), pd.DataFrame(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmseqs", type=Path, default=ROOT / ".tools/mmseqs/bin/mmseqs")
    parser.add_argument("--output", type=Path, default=ROOT / "results/ppk1_all_pairs_preflight")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    manifest_path = ROOT / "docs/evidence/ppk1/input-manifest.json"
    source = ROOT / "data/experimental/ppk1/source"
    audit(source, manifest_path)
    manifest = json.loads(manifest_path.read_text())
    sequences = records(source / f"{PREFIX}.fasta")
    sequences.pop(manifest["outgroup_accession"])
    ids = sorted(sequences)
    tree = Phylo.read(source / f"{PREFIX}.tre", "newick")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    fasta = output / "cohort.fasta"
    fasta.write_text("".join(f">{name}\n{sequences[name]}\n" for name in ids))
    distances = pair_distances(tree, ids)
    distances.to_parquet(output / "tree_distances.parquet", index=False)
    # Check a fixed spread of pairs independently against Bio.Phylo traversal.
    for row in distances.iloc[np.linspace(0, len(distances) - 1, 100, dtype=int)].itertuples():
        np.testing.assert_allclose(
            row.distance, tree.distance(row.protein_a, row.protein_b), rtol=0, atol=1e-12
        )
    reference = manifest["reference_accession"]
    ranked = sorted((tree.distance(reference, name), name) for name in ids if name != reference)
    length_order = sorted(ids, key=lambda name: (len(sequences[name]), name))
    selected = list(dict.fromkeys([reference] + length_order[:5] + length_order[-5:]))
    available = [name for _, name in ranked if name not in selected]
    selected += [
        available[i] for i in np.linspace(0, len(available) - 1, 32 - len(selected), dtype=int)
    ]
    if len(selected) != 32 or len(set(selected)) != 32:
        raise ValueError("Expected 32 distinct pilot proteins")
    pilot = pd.DataFrame(
        [
            dict(
                accession=name,
                sequence_length=len(sequences[name]),
                reference_distance=tree.distance(reference, name),
            )
            for name in selected
        ]
    )
    pilot.to_csv(output / "pilot_cohort.csv", index=False)
    command = [
        str(args.mmseqs),
        "easy-search",
        str(fasta),
        str(fasta),
        str(output / "sequence_hits.tsv"),
        str(output / "mmseqs_tmp"),
        "--threads",
        str(args.threads),
        "--exhaustive-search",
        "1",
        "--max-seqs",
        str(len(ids)),
        "--min-seq-id",
        "0",
        "-c",
        "0",
        "-e",
        "1000000",
        "--alignment-mode",
        "3",
        "--format-output",
        ",".join(COLUMNS),
    ]
    started = time.monotonic()
    with (output / "mmseqs.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - started
    hits = pd.read_csv(output / "sequence_hits.tsv", sep="\t", names=COLUMNS)
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    summary, members = group_summary(hits, ids, thresholds)
    summary.to_csv(output / "sequence_group_summary.csv", index=False)
    members.to_csv(output / "sequence_group_membership.csv", index=False)
    provenance = dict(
        schema="ppk1-all-pairs-preflight/v1",
        n_proteins=len(ids),
        n_unique_tree_pairs=len(distances),
        n_directed_sequence_hits=len(hits),
        expected_directed_sequence_pairs_including_self=len(ids) ** 2,
        missing_sequence_hits=len(ids) ** 2 - len(hits),
        tree_distance_checks=100,
        mmseqs_seconds=elapsed,
        command=command,
        tool_sha256=hashlib.sha256(args.mmseqs.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        pilot_selection="Reference, five shortest and five longest sequences; "
        "remaining slots evenly spaced across reference-distance ranks; no structure scores",
        structural_scores_status="Not yet calculated",
    )
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()

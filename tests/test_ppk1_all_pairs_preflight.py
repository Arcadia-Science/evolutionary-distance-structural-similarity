"""Validate empirical all-pairs distances and sequence-graph interpretation."""

import importlib.util
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from Bio import Phylo

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    spec = importlib.util.spec_from_file_location(
        "ppk1_preflight", SCRIPTS / "ppk1_all_pairs_preflight.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
finally:
    sys.path.pop(0)


def test_tree_pairs_include_zero_length_edges_and_match_direct_traversal():
    tree = Phylo.read(StringIO("((a:0,b:0):2,(c:3,d:4):0);"), "newick")
    frame = module.pair_distances(tree, ["a", "b", "c", "d"])
    assert len(frame) == 6
    assert not frame.duplicated(["protein_a", "protein_b"]).any()
    np.testing.assert_allclose(
        frame.distance,
        [tree.distance(row.protein_a, row.protein_b) for row in frame.itertuples()],
    )


def test_groups_use_either_direction_transitive_paths_and_preserve_isolated_proteins():
    hits = pd.DataFrame(
        [
            ("a", "b", 0.6, 0.9, 0.9, 1e-10),
            ("c", "b", 0.4, 0.9, 0.9, 1e-10),
            ("c", "d", 0.8, 0.9, 0.7, 1e-10),
        ],
        columns=["query", "target", "fident", "qcov", "tcov", "evalue"],
    )
    summary, _ = module.group_summary(hits, list("abcde"), [0.3, 0.5, 0.9])
    assert summary.n_groups.tolist() == [3, 4, 5]
    assert summary.largest_group.tolist() == [3, 2, 1]
    # a-c is retained through connectivity, despite having no direct hit.
    assert summary.retained_pairs.tolist() == [3, 1, 0]
    assert summary.singletons.tolist() == [2, 3, 5]
    empty, _ = module.group_summary(hits.iloc[:0], list("abcde"), [0.3])
    assert empty.n_groups.iloc[0] == 5
    with pytest.raises(ValueError, match="Multiple alignments"):
        module.group_summary(pd.concat([hits, hits]), list("abcde"), [0.3])

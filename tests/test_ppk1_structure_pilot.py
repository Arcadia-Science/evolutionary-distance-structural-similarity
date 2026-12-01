"""Check structural input identity, matrix completeness, and symmetric scoring."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    spec = importlib.util.spec_from_file_location(
        "ppk1_structure_pilot", SCRIPTS / "ppk1_structure_pilot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
finally:
    sys.path.pop(0)


def pdb_payload(residues=("ALA", "GLY"), chains=("A", "A")):
    rows = ["TITLE     ALPHAFOLD MONOMER PREDICTION"]
    for i, (residue, chain, confidence) in enumerate(
        zip(residues, chains, [90, 40], strict=True), 1
    ):
        rows.append(
            f"ATOM  {i:5d}  CA  {residue:3s} {chain}{i:4d}    "
            f"{float(i):8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{confidence:6.2f}           C"
        )
    return ("\n".join(rows) + "\n").encode()


def test_structure_sequence_identity_and_confidence_are_audited():
    row = module.inspect_pdb(pdb_payload(), "AG")
    assert row["n_residues"] == 2
    assert row["mean_plddt"] == 65
    assert row["fraction_plddt_below_50"] == 0.5
    with pytest.raises(ValueError, match="sequence does not match"):
        module.inspect_pdb(pdb_payload(), "AA")
    with pytest.raises(ValueError, match="one protein chain"):
        module.inspect_pdb(pdb_payload(chains=("A", "B")), "AG")
    with pytest.raises(ValueError, match="Duplicate CA"):
        module.inspect_pdb(pdb_payload() + pdb_payload().splitlines()[-1], "AG")


def complete_scores():
    return pd.DataFrame(
        [
            ["a.pdb", "a.pdb", 100, 100, 100, 1, 1, 1, 1, 1, 0, 1, "100M"],
            ["a.pdb", "b.pdb", 100, 200, 100, 1, 0.5, 0.8, 0.4, 0.9, 2, 0.5, "100M"],
            ["b.pdb", "a.pdb", 200, 100, 100, 0.5, 1, 0.5, 0.9, 0.95, 2, 0.5, "100M"],
            ["b.pdb", "b.pdb", 200, 200, 200, 1, 1, 1, 1, 1, 0, 1, "200M"],
        ],
        columns=module.FIELDS,
    )


def test_missing_pairs_are_not_filled_and_incorrect_lengths_are_rejected():
    frame = complete_scores()
    module.validate_scores(frame, dict(a=100, b=200))
    with pytest.raises(ValueError, match="complete directed"):
        module.validate_scores(frame.iloc[:-1], dict(a=100, b=200))
    with pytest.raises(ValueError, match="lengths do not match"):
        module.validate_scores(frame, dict(a=100, b=199))
    frame.loc[1, "qtmscore"] = np.nan
    with pytest.raises(ValueError, match="Invalid structural"):
        module.validate_scores(frame, dict(a=100, b=200))


def test_symmetric_scores_include_both_lengths_and_query_orientations():
    frame = module.validate_scores(complete_scores(), dict(a=100, b=200))
    pairs = module.symmetric_pairs(frame)
    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row.n_orientations == 2
    assert row.symmetric_full_length_tm == pytest.approx(0.65)
    assert row.symmetric_alignment_tm == pytest.approx(0.925)
    assert row.orientation_difference == pytest.approx(0.1)
    assert row.minimum_coverage == 0.5
    pd.testing.assert_frame_equal(pairs, module.symmetric_pairs(frame.iloc[::-1]))


def test_gap_columns_do_not_count_as_paired_residue_coverage():
    frame = complete_scores()
    frame.loc[1, "cigar"] = "40M10I10D40M"
    frame.loc[0, "alntmscore"] = 1.001
    audited = module.validate_scores(frame, dict(a=100, b=200))
    assert audited.loc[1, "paired_qcov"] == 0.8
    assert audited.loc[1, "paired_tcov"] == 0.4
    assert audited.loc[0, "alntmscore"] == 1.001
    frame.loc[1, "qtmscore"] = 1.001
    with pytest.raises(ValueError, match="Invalid structural output: qtmscore"):
        module.validate_scores(frame, dict(a=100, b=200))

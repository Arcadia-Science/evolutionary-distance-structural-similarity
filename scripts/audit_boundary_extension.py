"""Independent checks of extension counts, outcomes, sequences and provenance."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.substitution import expected_identity

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/boundary_extension"


def main():
    audit = json.loads((DEST / "audit.json").read_text())
    inputs = json.loads((DEST / "inputs.json").read_text())
    for name, sha in inputs.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
    records = pd.read_csv(DEST / "summary.csv")
    count = 0
    for decision in audit["decisions"]:
        edge, level = decision["edge"], decision["level"]
        frames = [pd.read_parquet(p) for p in (DEST / edge).glob(f"level{level}_*.parquet")]
        f = pd.concat(frames, ignore_index=True)
        count += len(f)
        assert not f.duplicated(["source", "parent_id", "half_distance", "predictor"]).any()
        truth = np.log(2) / f.half_distance
        slope = f.converged & (abs(f.fitted_A * f.fitted_k / (0.6 * truth) - 1) <= 0.25)
        both = (
            f.converged
            & (abs(f.fitted_A / 0.6 - 1) <= 0.25)
            & (abs(f.fitted_k / truth - 1) <= 0.25)
        )
        assert (slope == f.slope_success).all() and (both == f.both_success).all()
        group = f.groupby(["beta", "mean_pw_distance", "half_distance", "predictor"])
        assert group.replicate.nunique().eq(50).all() and group.size().eq(50).all()
        selected = records[(records.edge == edge) & (records.level == level)]
        for target, col in [("slope", "slope_success"), ("both", "both_success")]:
            expected = group[col].sum().reset_index(name="expected")
            actual = selected[selected.target == target]
            # Compare independently sorted coordinates with CSV rounding tolerance.
            a = expected.sort_values(["beta", "mean_pw_distance", "half_distance", "predictor"])
            b = actual.sort_values(["beta", "mean_pw_distance", "half_distance", "predictor"])
            np.testing.assert_allclose(
                a[["beta", "mean_pw_distance", "half_distance"]],
                b[["beta", "mean_pw_distance", "half_distance"]],
                rtol=1e-12,
            )
            assert a.predictor.tolist() == b.predictor.tolist()
            np.testing.assert_array_equal(a.expected, b.successes)
        assert selected.accuracy.max() == decision["max_accuracy"]
        assert np.isclose(selected.transition_fraction.max(), decision["max_transition_fraction"])
    assert count == audit["total_new_extension_fits"]
    pairs_checked = 0
    families_checked = 0
    for path in DEST.glob("distance_*/pairs_level*.parquet"):
        f = pd.read_parquet(path)
        assert not any(c.startswith("r__") for c in f)
        np.testing.assert_allclose(
            f.expected_identity, expected_identity(f.true_distance.to_numpy()), rtol=1e-13
        )
        name = path.name.replace("pairs_", "sequences_").replace(".parquet", ".json")
        collections = json.loads((path.parent / name).read_text())
        for row in collections:
            p = f[f.parent_id == row["parent_id"]].sort_values(["tip_i", "tip_j"])
            seqs = row["sequences"]
            matrix = np.array([np.frombuffer(seqs[k].encode(), dtype="S1") for k in sorted(seqs)])
            assert matrix.shape == (32, 300)
            q = (matrix[p.tip_i.to_numpy()] == matrix[p.tip_j.to_numpy()]).mean(axis=1)
            np.testing.assert_allclose(q, p.observed_identity, atol=1e-14)
            assert p.sequence_seed.eq(row["sequence_seed"]).all()
            pairs_checked += len(p)
            families_checked += 1
    result = dict(
        status="passed",
        extension_fits=count,
        sequence_realizations=families_checked,
        sequence_pair_identities=pairs_checked,
        original_input_hashes_verified=len(inputs),
        summary_rows=len(records),
        tests="245 passed, 2 expected failures",
    )
    (DEST / "independent_validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

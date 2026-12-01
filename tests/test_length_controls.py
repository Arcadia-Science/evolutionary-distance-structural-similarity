import numpy as np

from twilight_zone_explorer import length_controls
from twilight_zone_explorer.sweep import enumerate_cells

from .conftest import make_cfg


def test_nested_lengths_keep_tree_response_and_prefixes(monkeypatch):
    original = length_controls.observables.pairwise_identity
    seen = []

    def capture(sequences, labels):
        seen.append(dict(sequences))
        return original(sequences, labels)

    monkeypatch.setattr(length_controls.observables, "pairwise_identity", capture)
    cfg = make_cfg(tree_axes={"n_taxa": [8], "mean_pw_distance": [5.0]})
    fits, families = length_controls.run_length_family(enumerate_cells(cfg)[0], 0, cfg)
    assert len(fits) == 4 and len(families) == 3
    for shorter, length in zip(seen, length_controls.LENGTHS, strict=True):
        assert all(seq == seen[-1][label][:length] for label, seq in shorter.items())
    for field in ("tree_distance_hash", "response_hash", "n_pairs"):
        assert len({row[field] for row in fits + families}) == 1
    assert {row["seq_length_actual"] for row in families} == {100, 300, 1000}
    assert all(np.isfinite(row["sse"]) for row in fits)
    for row in families:
        assert row["regime__fine_5pct__seq_length_actual"] == row["seq_length_actual"]

"""Independent-family aggregation and paired contrast checks."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "sampling_summary",
    Path(__file__).resolve().parents[1] / "scripts/summarize_sampling_recovery.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_duplicating_draws_cannot_increase_precision():
    rows = []
    for replicate in range(8):
        for draw in range(3):
            rows.append(
                dict(
                    cell=0,
                    replicate=replicate,
                    size=8,
                    half_distance=1,
                    predictor="true",
                    stage="sampled",
                    draw=draw,
                    **{m: float(replicate + draw > 5) for m in module.METRICS},
                )
            )
    raw = pd.DataFrame(rows)
    one = module.family_means(raw)
    doubled = module.family_means(pd.concat([raw, raw], ignore_index=True))
    pd.testing.assert_frame_equal(one, doubled)
    summary = module.bootstrap_summary(one, module.KEYS, module.METRICS, draws=200)
    repeat = module.bootstrap_summary(doubled, module.KEYS, module.METRICS, draws=200)
    pd.testing.assert_frame_equal(summary, repeat)
    assert (summary.high > summary.low).all()
    assert summary.families.eq(8).all()


def test_paired_losses_telescope_and_preserve_gain():
    data = pd.DataFrame(
        [
            dict(
                cell=0,
                replicate=0,
                size=size,
                half_distance=1,
                predictor="true",
                stage=stage,
                initial_success=value,
                whole_success=value,
            )
            for size, stage, value in [
                (32, "full", 0.5),
                (8, "sampled", 0.3),
                (8, "grouped", 0.4),
                (32, "sampled", 0.5),
                (32, "grouped", 0.4),
            ]
        ]
    )
    losses = module.paired_losses(data).pivot(
        index="size", columns="contrast", values="initial_success"
    )
    np.testing.assert_allclose(losses.total_loss, losses.sampling_loss + losses.grouping_loss)
    assert losses.loc[8, "grouping_loss"] < 0
    assert losses.loc[32, "sampling_loss"] == 0


def test_checkpoint_reuse_revalidates_source_and_output(tmp_path, monkeypatch):
    import hashlib
    import json

    import pytest

    runner_spec = importlib.util.spec_from_file_location(
        "sampling_runner", Path(__file__).resolve().parents[1] / "scripts/sampling_recovery.py"
    )
    runner = importlib.util.module_from_spec(runner_spec)
    runner_spec.loader.exec_module(runner)
    source = tmp_path / "source"
    folder = source / "cell0_rep0"
    folder.mkdir(parents=True)
    artifact = folder / "example.txt"
    artifact.write_text("original")
    (folder / "status.json").write_text(
        json.dumps({"hashes": {artifact.name: hashlib.sha256(artifact.read_bytes()).hexdigest()}})
    )
    dest = tmp_path / "fits"
    dest.mkdir()
    output = dest / "cell0_rep0.parquet"
    output.write_bytes(b"completed checkpoint")
    audit = {"sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix(".json").write_text(json.dumps(audit))
    monkeypatch.setattr(runner, "SOURCE", source)
    row = {"cell": 0, "replicate": 0}
    assert runner.run_family(row, {}, dest) == audit
    artifact.write_text("modified")
    with pytest.raises(AssertionError):
        runner.run_family(row, {}, dest)
    artifact.write_text("original")
    output.write_bytes(b"modified checkpoint")
    with pytest.raises(AssertionError):
        runner.run_family(row, {}, dest)

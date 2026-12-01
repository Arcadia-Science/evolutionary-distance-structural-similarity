import pandas as pd

from twilight_zone_explorer.io import (
    package_versions,
    provenance,
    read_parquet,
    write_parquet,
    write_resolved_config,
)

from .conftest import make_cfg


def test_round_trip_preserves_provenance(tmp_path):
    cfg = make_cfg()
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    path = write_parquet(df, tmp_path / "cells" / "cell_00000.parquet", cfg)
    back, meta = read_parquet(path)
    pd.testing.assert_frame_equal(df, back)
    assert meta["config_hash"] == cfg.config_hash
    assert "created_utc" in meta and "package_versions" in meta
    assert meta["dirty"] in {"True", "False"}


def test_provenance_records_numpy(tmp_path):
    """Byte-identical reproduction is only defined within one numpy build, so the version
    has to be recorded rather than assumed."""
    assert "numpy" in package_versions()
    assert package_versions()["numpy"] != "absent"
    assert provenance(make_cfg())["git_sha"]


def test_resolved_config_is_written(tmp_path):
    import yaml

    cfg = make_cfg()
    path = write_resolved_config(cfg, tmp_path)
    payload = yaml.safe_load(path.read_text())
    assert payload["config"]["name"] == cfg.name
    assert payload["provenance"]["config_hash"] == cfg.config_hash


def test_data_is_reproducible_but_files_are_not_byte_identical(tmp_path):
    """A precise claim, because the loose version is false.

    Provenance stamps ``created_utc``, so two writes of the same table differ in their
    bytes. Reproducibility here is a property of the data, not of the file.
    """
    import time

    cfg = make_cfg()
    df = pd.DataFrame({"a": [1, 2, 3]})
    p1 = write_parquet(df, tmp_path / "one.parquet", cfg)
    time.sleep(0.01)
    p2 = write_parquet(df, tmp_path / "two.parquet", cfg)

    d1, m1 = read_parquet(p1)
    d2, m2 = read_parquet(p2)
    pd.testing.assert_frame_equal(d1, d2)
    assert m1["config_hash"] == m2["config_hash"]
    assert m1["created_utc"] != m2["created_utc"]
    assert p1.read_bytes() != p2.read_bytes()


def test_dynamic_metrics_survive_cell_ordering_and_parquet(tmp_path, monkeypatch):
    from twilight_zone_explorer import sweep

    row = {
        "cell_id": 0,
        "estimand_version": "test",
        "regime__custom__variance": 0.2,
        "target__slope__estimate": 0.3,
        "future_metric": 0.4,
    }
    monkeypatch.setattr(sweep, "run_replicate", lambda *args: [row])
    cfg = make_cfg(runtime={"replicates": 1})
    frame = sweep._run_cell({}, cfg)
    path = write_parquet(frame, tmp_path / "fits.parquet", cfg)
    restored, _ = read_parquet(path)
    assert restored.iloc[0].to_dict() == row

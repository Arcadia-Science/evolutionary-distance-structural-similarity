"""Missing manifests must not bless orphaned fits; proven migrations still resume."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from twilight_zone_explorer.fit_identity import require_verified_migration

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = {"schema": "test", "sources": {}, "numerical_environment": "test"}


def script(name, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize("runner", ["sampling_recovery", "separate_group_recovery"])
@pytest.mark.parametrize("orphan", ["pair", "parquet_only", "sidecar_only"])
def test_runners_reject_orphans_before_creating_manifest(tmp_path, monkeypatch, runner, orphan):
    module = script(runner, monkeypatch)
    source, nested, pooled = (tmp_path / name for name in ("source", "nested", "pooled"))
    save(source / "audit.json", {"status": "passed", "independently_checked_collections": 1})
    save(
        source / "manifest.json",
        {
            "config": {
                "substitution": {"matrix": "WAG", "gamma_alpha": [1.0], "p_inv": [0.0]},
                "noise": {"sigma0": [0.02], "sigma1": [0.0]},
            }
        },
    )
    save(nested / "audit.json", {"status": "passed", "output_hashes": {}})
    save(pooled / "manifest.json", {"fit_identity": IDENTITY})
    save(pooled / "audit.json", {"complete": True, "families": 1, "families_audited": []})
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "__file__", str(tmp_path / "scripts" / f"{runner}.py"))
    monkeypatch.setattr(module, "SOURCE", source)
    monkeypatch.setattr(module, "POOLED", pooled)
    if runner == "sampling_recovery":
        monkeypatch.setattr(module, "NESTED", nested)
    monkeypatch.setattr(module, "design_counts", lambda: (1, 1, 1))
    monkeypatch.setattr(module, "fit_identity", lambda root: IDENTITY)
    monkeypatch.setattr(module, "digest", lambda path: "source-checksum")
    dest = tmp_path / "destination"
    dest.mkdir()
    if orphan != "sidecar_only":
        (dest / "cell0_rep0.parquet").write_bytes(b"historical fit")
    if orphan != "parquet_only":
        save(dest / "cell0_rep0.json", {"sha256": hashlib.sha256(b"historical fit").hexdigest()})
    before = {p.name: p.read_bytes() for p in dest.iterdir()}
    monkeypatch.setattr(sys, "argv", [runner, "--dest", str(dest), "--limit", "1"])
    with pytest.raises(ValueError, match="manifest is missing.*migration provenance"):
        module.main()
    assert before == {p.name: p.read_bytes() for p in dest.iterdir()}


def test_verified_migration_provides_accepted_provenance(tmp_path, monkeypatch):
    module = script("reuse_equivalent_focal_fits", monkeypatch)
    previous, base = tmp_path / "previous", tmp_path / "focal_family"
    source = base / "focal_family_grouping"
    old_family = previous / "mixed_family_confirmation/cell0_rep0"
    new_family = source / "cell0_rep0"
    for family in (old_family, new_family):
        family.mkdir(parents=True)
        pd.DataFrame({"true_distance": [1.0]}).to_parquet(family / "target_pairs.parquet")
        (family / "truth.csv").write_text("id,family,tip\na,0,0\n")
        (family / "hits.tsv").write_text("same graph")
    save(source / "audit.json", {"status": "passed"})
    (source / "scores.csv").write_text("cell,replicate\n0,0\n")
    for stage in ("sampling_recovery", "separate_group_recovery"):
        save(previous / stage / "manifest.json", {"fit_identity": IDENTITY, "sources": {}})
        path = previous / stage / "cell0_rep0.parquet"
        path.write_bytes(b"verified old fit")
        save(path.with_suffix(".json"), {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "BASE", base)
    monkeypatch.setattr(module, "SOURCE", source)
    monkeypatch.setattr(module, "fit_identity", lambda root: IDENTITY)
    monkeypatch.setattr(module, "graph", lambda folder: (None, None, 32))
    monkeypatch.setattr(
        module,
        "nested_masks",
        lambda *a, **kw: [(n, np.array([True]), np.array([True])) for n in (8, 16, 24, 32)],
    )
    monkeypatch.setattr(sys, "argv", ["reuse", "--previous", str(previous)])
    module.main()
    for stage in ("sampling_recovery", "separate_group_recovery"):
        dest = base / stage
        require_verified_migration(dest, source, IDENTITY)
        with pytest.raises(ValueError, match="migration provenance"):
            require_verified_migration(
                dest, source, {**IDENTITY, "numerical_environment": "changed"}
            )
        path = dest / "cell0_rep0.parquet"
        before = path.read_bytes()
        path.write_bytes(b"changed fit")
        with pytest.raises(ValueError, match="migration provenance"):
            require_verified_migration(dest, source, IDENTITY)
        path.write_bytes(before)
    (new_family / "hits.tsv").write_text("changed graph")
    with pytest.raises(ValueError, match="migration provenance"):
        require_verified_migration(base / "sampling_recovery", source, IDENTITY)


def test_empty_destination_needs_no_migration_provenance(tmp_path):
    require_verified_migration(tmp_path, tmp_path / "source", IDENTITY)

"""Required computational identity for pooled and separate-group checkpoint reuse."""

import hashlib
import json
from pathlib import Path

from .numerical_environment import numerical_environment

# Predictor conversion, fitting/scoring, masks and their transitive scientific dependencies.
MODULES = (
    "fit_identity",
    "inference",
    "relationships",
    "substitution",
    "observables",
    "trees",
    "rng",
    "config",
    "regimes",
    "sampling",
    "sampling_recovery",
    "separate_group_recovery",
    "sequence_grouping",
    "numerical_environment",
)


def fit_identity(root):
    paths = [f"src/twilight_zone_explorer/{name}.py" for name in MODULES]
    paths += [
        "scripts/sampling_recovery.py",
        "scripts/separate_group_recovery.py",
        "scripts/matched_removal.py",
    ]
    return {
        "schema": "group-fit-identity/v1",
        "sources": {
            name: hashlib.sha256((Path(root) / name).read_bytes()).hexdigest() for name in paths
        },
        "numerical_environment": numerical_environment()["signature"],
    }


def require_fit_identity(manifest, expected):
    actual = manifest.get("fit_identity")
    if actual != expected:
        old = actual.get("sources", {}) if isinstance(actual, dict) else {}
        changed = sorted(
            name for name, digest in expected["sources"].items() if old.get(name) != digest
        )
        raise ValueError(
            "Checkpoint computational identity is missing or changed; use a fresh output "
            "directory and recompute fits. Do not relabel historical checkpoints. "
            + (
                "Changed/missing sources: " + ", ".join(changed)
                if changed
                else "Identity schema or numerical build differs."
            )
        )


def family_input_hashes(folder):
    """Bind verified migrations to the pair data and graph used for equivalence checks."""
    return {
        name: hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest()
        for name in ("truth.csv", "target_pairs.parquet", "hits.tsv")
    }


def require_verified_migration(destination, source, identity):
    """A manifest-free destination may contain only proven migrated family fits."""
    families = {
        path.stem
        for pattern in ("cell*_rep*.parquet", "cell*_rep*.json")
        for path in Path(destination).glob(pattern)
    }
    for name in sorted(families):
        path = Path(destination) / f"{name}.parquet"
        stamp = path.with_suffix(".json")
        try:
            audit = json.loads(stamp.read_text())
            reuse = audit.get("reuse", {})
            require_fit_identity(reuse, identity)
            valid = audit["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() and reuse.get(
                "input_hashes"
            ) == family_input_hashes(Path(source) / name)
            if valid:
                continue
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        raise ValueError(
            f"Checkpoint manifest is missing and {path} has no valid migration provenance. "
            "Restore the original manifest or recompute in a fresh output directory."
        )

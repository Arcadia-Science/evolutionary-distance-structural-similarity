"""Parquet schemas, provenance stamping, and resolved-config output (spec §5, §7)."""

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from . import budgets, mediating, regimes, substitution
from .config import SweepConfig
from .estimands import VERSION as ESTIMAND_VERSION
from .numerical_environment import numerical_environment
from .regime_metrics import METRIC_SCHEMA_VERSION

_PROVENANCE_PACKAGES = ("numpy", "scipy", "pandas", "pyarrow", "dendropy", "pydantic")

# Preferred ordering, not a closed schema. Scenario-dependent regime__ and target__
# columns, plus future extras, are retained by sweep._run_cell and Parquet IO.
FIT_COLUMNS: tuple[str, ...] = (
    "config_hash",
    "cell_id",
    "replicate",
    # cell coordinates
    "n_taxa",
    "mean_pw_distance",
    "beta",
    "clock_cv",
    "gamma_alpha",
    "p_inv",
    "seq_length",
    "sigma0",
    "sigma1",
    # truth
    "true_form",
    "true_params",
    "coupling_true",
    "phi_recoverable",
    "phi_converged",
    # fit
    "fitted_form",
    "fitted_params",
    "fitted_params_ci",
    "coupling_hat",
    "coupling_ci",
    "bootstrap_joint_draws",
    "estimand_version",
    "d_hat_ceiling",
    "aic",
    "converged",
    "n_pairs",
    "n_pairs_used",
    # variance / non-independence
    "ess_pairs",
    "ess_raw_ratio",
    "ess_degenerate",
    "n_blocks",
    "ci_width_block",
    "ci_width_naive",
    # mediating layer
    "dist_mean",
    "dist_cv",
    "dist_skew",
    "mean_reliability",
    "frac_rel_below_0.5",
    "frac_rel_below_0.1",
    "floor_relative_identity__twilight_frac",
    "floor_relative_identity__midnight_frac",
    "twilight_frac",
    "midnight_frac",
    "saturated_frac",
    "clipped_frac",
    "sigma_at_median_d",
    "seq_length_actual",
    # scoring
    "param_recovered",
    "ci_covers",
    "ci_covers_marginal",
    "selected_form",
)


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() if out.returncode == 0 else "nogit"
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def git_dirty() -> bool:
    """True if the working tree has uncommitted changes.

    Without this, "reproducible from (config, git_sha)" is false whenever someone runs
    with local edits -- and silently so.
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=10
        )
        return bool(out.stdout.strip()) if out.returncode == 0 else True
    except (OSError, subprocess.SubprocessError):
        return True


def package_versions() -> dict[str, str]:
    versions = {}
    for pkg in _PROVENANCE_PACKAGES:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "absent"
    return versions


def provenance(cfg: SweepConfig) -> dict[str, str]:
    return {
        "config_hash": cfg.config_hash,
        "config_name": cfg.name,
        "git_sha": git_sha(),
        "dirty": str(git_dirty()),
        "package_versions": json.dumps(package_versions(), sort_keys=True),
        "numerical_signature": numerical_environment()["signature"],
        "created_utc": datetime.now(UTC).isoformat(),
        **metric_provenance(cfg),
    }


def metric_provenance(cfg: SweepConfig) -> dict[str, str]:
    """Describe actual metric semantics, including dirty source and model contents."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted([*root.rglob("*.py"), *root.glob("data/models/*.paml")]):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    meta = {
        "seed_policy": cfg.runtime.seed_policy,
        "seed_hash": cfg.seed_hash,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "estimand_version": ESTIMAND_VERSION,
        "floor_relative_identity_version": mediating.BAND_VERSION,
        "floor_relative_identity_definition": (
            "clip((q-q_floor)/(1-q_floor),0,1); thresholds in floor_relative_identity_thresholds; "
            "legacy twilight_frac/midnight_frac are deprecated aliases"
        ),
        "floor_relative_identity_thresholds": json.dumps(
            {
                "twilight": cfg.mediating.twilight_rel_identity,
                "midnight_upper": cfg.mediating.midnight_rel_identity,
            },
            sort_keys=True,
        ),
        "band_spec_version": regimes.BAND_SPEC_VERSION,
        "budget_version": budgets.BUDGET_VERSION,
        "model_version": substitution.MODEL_VERSION,
        "inversion_policy": regimes.INVERSION_POLICY,
        "resolution_scenarios": json.dumps(
            [asdict(s) for s in cfg.resolution_scenarios], sort_keys=True
        ),
        "sequence_lengths": json.dumps(cfg.substitution.seq_length),
        "source_fingerprint": digest.hexdigest(),
        "snr_definition": "within-zone-clean-variance/nominal-preclip-noise-variance",
        "regime_accounting_pairs": "all-unique-pairs-before-inference-filtering",
    }
    meta["metric_signature"] = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    return meta


def write_parquet(
    df: pd.DataFrame,
    path: str | Path,
    cfg: SweepConfig,
    *,
    extra_metadata: dict[str, str] | None = None,
) -> Path:
    """Write a DataFrame to parquet with provenance in the schema metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = {
        **(table.schema.metadata or {}),
        **{k.encode(): v.encode() for k, v in provenance(cfg).items()},
    }
    for key, value in (extra_metadata or {}).items():
        if key.encode() in meta:
            raise ValueError(f"Cannot override provenance field {key!r}")
        meta[key.encode()] = value.encode()
    if "seq_length_actual" in df:
        meta[b"sequence_lengths_actual"] = json.dumps(
            sorted(int(v) for v in df.seq_length_actual.dropna().unique())
        ).encode()
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        pq.write_table(table.replace_schema_metadata(meta), temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def read_parquet(path: str | Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read a parquet file written by :func:`write_parquet`, returning (df, provenance)."""
    table = pq.read_table(path)
    raw = table.schema.metadata or {}
    meta = {k.decode(): v.decode() for k, v in raw.items() if k not in {b"pandas", b"ARROW:schema"}}
    return table.to_pandas(), meta


def write_resolved_config(cfg: SweepConfig, results_dir: str | Path) -> Path:
    """Write the fully-resolved config next to the results (spec §7)."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "config.resolved.yaml"
    payload = {
        "config": cfg.model_dump(mode="json"),
        "provenance": provenance(cfg),
    }
    with open(path, "w") as fh:
        yaml.safe_dump(payload, fh, sort_keys=True, default_flow_style=False)
    return path

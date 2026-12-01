import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from twilight_zone_explorer.boundary_extension import fit_record, sensitivity_diagnostics
from twilight_zone_explorer.cli import app
from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.dense_core import validate_parent_config
from twilight_zone_explorer.estimands import aggregate_targets, target_metrics
from twilight_zone_explorer.grouping import retention_budget
from twilight_zone_explorer.mediating import distance_summaries


@pytest.mark.parametrize(
    "section,name,value",
    [
        ("tree_axes", "n_taxa", [4, 8]),
        ("tree_axes", "clock_cv", [0.0, 0.3]),
        ("substitution", "seq_length", [12, 24]),
        ("noise", "sigma1", [0.5]),
        ("inference", "bootstrap", 10),
        ("inference", "distance_estimator", "identity_raw"),
    ],
)
def test_worker_rejects_ignored_settings(section, name, value):
    cfg = load_config("config/dense_core.yaml")
    setattr(getattr(cfg, section), name, value)
    with pytest.raises(ValueError, match=name):
        validate_parent_config(cfg, 0, 0, [0.1])


def test_worker_rejects_invalid_halfway_distances():
    cfg = load_config("config/dense_core.yaml")
    for values in [[], [0], [np.nan], [-1]]:
        with pytest.raises(ValueError, match="half_distances"):
            validate_parent_config(cfg, 0, 0, values)


def test_zero_truth_is_unavailable_not_failure():
    rows = [target_metrics(0, 0), target_metrics(0, 0.001)]
    frame = pd.DataFrame([{"target__x__" + k: v for k, v in r.items()} for r in rows])
    out = aggregate_targets(frame)
    assert np.isnan(out["target__x__accuracy_25pct"])
    assert out["target__x__n_relative_ineligible"] == 2
    for truth, estimate in [(1, 1), (1, np.nan)]:
        frame.loc[len(frame)] = {
            "target__x__" + k: v for k, v in target_metrics(truth, estimate).items()
        }
    out = aggregate_targets(frame)
    assert out["target__x__accuracy_25pct"] == 0.5
    assert out["target__x__n_relative_eligible"] == 2


def test_floor_relative_names_keep_legacy_meaning():
    d = np.ones((3, 3)) - np.eye(3)
    q = np.full((3, 3), 0.2)
    out = distance_summaries(d, q, seq_length=300)
    assert out["floor_relative_identity__twilight_frac"] == out["twilight_frac"] == 1
    assert out["floor_relative_identity__midnight_frac"] == out["midnight_frac"] == 0


def test_constant_budget_has_no_defined_variance_share():
    out = retention_budget([0.1] * 3, [True, False, False])
    assert out["V_all"] == 0
    assert np.isnan(out["retained_variance_share"])


def test_sensitivity_distinguishes_transition_from_degenerate_ranges():
    x = np.geomspace(0.01, 10, 100)
    good = sensitivity_diagnostics(x, 0.6, 1)
    linear = sensitivity_diagnostics(x, 0.6, 1e-10)
    saturated = sensitivity_diagnostics(x, 0.6, 1e8)
    assert good["sensitivity_ratio"] > 0.05
    assert linear["sensitivity_ratio"] < 1e-8
    assert saturated["sensitivity_ratio"] == 0
    assert saturated["sensitivity_norm"] > 0  # amplitude still has sensitivity
    assert "sensitivity_ratio" in fit_record(x, 0.6 * -np.expm1(-x), np.log(2))


def test_cli_help_and_config_errors(tmp_path):
    runner = CliRunner()
    assert runner.invoke(app, ["--help"]).exit_code == 0
    valid = runner.invoke(app, ["validate-config", "config/dense_core.yaml"])
    assert valid.exit_code == 0 and "config_hash" in valid.output
    invalid = tmp_path / "bad.yaml"
    invalid.write_text("name: invalid\n")
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("name: [\n")
    for path in [invalid, malformed, tmp_path / "missing.yaml"]:
        result = runner.invoke(app, ["validate-config", str(path)])
        assert result.exit_code != 0 and "config" in result.output


def test_absolute_accuracy_uses_declared_tolerance():
    frame = pd.DataFrame(
        [
            {"target__x__" + k: v for k, v in target_metrics(0, e).items()}
            for e in [0, 0.001, 0.1, np.nan]
        ]
    )
    out = aggregate_targets(frame, absolute_tolerance=0.002)
    assert out["target__x__accuracy_absolute"] == 0.5
    assert np.isnan(out["target__x__accuracy_25pct"])
    with pytest.raises(ValueError):
        aggregate_targets(frame, absolute_tolerance=-1)


def test_cli_tiny_sweep_writes_output(tmp_path):
    from .conftest import make_cfg

    cfg = make_cfg()
    cfg.tree_axes.n_taxa = [4]
    cfg.tree_axes.mean_pw_distance = [1.0]
    cfg.tree_axes.beta = [0.0]
    cfg.tree_axes.clock_cv = [0.0]
    cfg.substitution.seq_length = [20]
    cfg.substitution.gamma_alpha = [1.0]
    cfg.substitution.p_inv = [0.0]
    cfg.noise.sigma0 = [0.02]
    cfg.noise.sigma1 = [0.0]
    cfg.relationships = cfg.relationships[:1]
    cfg.relationships[0].params = {k: [v[0]] for k, v in cfg.relationships[0].params.items()}
    cfg.runtime.replicates = 1
    cfg.runtime.n_jobs = 1
    cfg.runtime.results_dir = str(tmp_path / "output")
    cfg.inference.bootstrap = 0
    path = tmp_path / "tiny.json"
    path.write_text(cfg.model_dump_json())  # JSON is also valid YAML.
    result = CliRunner().invoke(app, ["sweep", str(path)])
    assert result.exit_code == 0, result.output
    assert list((tmp_path / "output" / "cells").glob("*.parquet"))


def test_public_fitter_preserves_compatibility():
    from twilight_zone_explorer.inference import _fit_one, fit_single_form

    x = np.linspace(0, 5, 30)
    y = 0.6 * -np.expm1(-x)
    assert fit_single_form("ou_saturating", x, y) == _fit_one("ou_saturating", x, y)

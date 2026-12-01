"""Report the four OU half-response identity scenarios; no natural-rate claims."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.io import metric_provenance, read_parquet
from twilight_zone_explorer.regimes import r_of_d
from twilight_zone_explorer.substitution import expected_identity
from twilight_zone_explorer.sweep import enumerate_cells


def main():
    cfg = load_config("config/identity_anchored_pilot.yaml")
    dest = Path(cfg.runtime.results_dir)
    model = dict(
        matrix=cfg.substitution.matrix,
        alpha=cfg.substitution.gamma_alpha[0],
        p_inv=cfg.substitution.p_inv[0],
    )
    ks = cfg.relationships[0].params["k"]
    anchors = []
    for k in ks:
        distance = np.log(2) / k
        q = float(expected_identity(distance, **model))
        row = dict(k=k, half_distance=distance, half_identity=q)
        for scenario in cfg.resolution_scenarios:
            r = float(r_of_d(distance, cfg.substitution.seq_length[0], scenario, **model))
            row[f"r_{scenario.label}"] = r
            row[f"zone_{scenario.label}"] = (
                "daylight" if r >= 0.8 else "twilight" if r >= 0.2 else "midnight"
            )
        anchors.append(row)
    np.testing.assert_allclose(
        [a["half_identity"] for a in anchors], [0.6, 0.35, 0.2, 0.1], atol=1e-9
    )
    (dest / "relationship_anchors.json").write_text(json.dumps(anchors, indent=2) + "\n")
    pd.DataFrame(anchors).to_csv(dest / "relationship_anchors.csv", index=False)

    power, meta = read_parquet(dest / "power.parquet")
    assert meta["config_hash"] == cfg.config_hash
    assert meta["metric_signature"] == metric_provenance(cfg)["metric_signature"]
    assert len(power) == len(enumerate_cells(cfg)) == 180
    assert power.cell_id.nunique() == len(power)
    assert power.replicates.eq(cfg.runtime.replicates).all()
    assert power["target__slope__n_intervals"].eq(0).all()
    keep = [
        "cell_id",
        "replicate",
        "fitted_form",
        "true_form",
        "converged",
        "target__slope__estimate",
    ]
    for scenario in cfg.resolution_scenarios:
        keep += [
            f"regime__{scenario.label}__V_{z}"
            for z in ("total", "daylight", "twilight", "midnight")
        ]
    fits = pd.read_parquet(dest / "fits.parquet", columns=keep)
    truth = fits[fits.fitted_form == fits.true_form]
    assert len(truth) == 27000
    assert len(fits) == len(truth) * len(cfg.inference.candidate_forms)
    assert not truth.duplicated(["cell_id", "replicate"]).any()
    assert truth.groupby("cell_id").size().eq(cfg.runtime.replicates).all()
    for scenario in cfg.resolution_scenarios:
        prefix = f"regime__{scenario.label}__V_"
        np.testing.assert_allclose(
            truth[[prefix + z for z in ("daylight", "twilight", "midnight")]].sum(axis=1),
            truth[prefix + "total"],
            atol=1e-16,
            rtol=1e-12,
        )
    power["k"] = power.true_params.map(lambda s: json.loads(s)["k"])
    power["half_identity_pct"] = power.k.map(
        lambda k: round(100 * float(expected_identity(np.log(2) / k, **model)))
    )
    metrics = [
        "target__slope__accuracy_25pct",
        "power_param_recovery",
        "target__slope__accuracy_10pct",
        "target__k__accuracy_25pct",
        "target__S_inf__accuracy_25pct",
    ]
    for metric in metrics:
        p, n, z = power[metric], power.replicates, 1.959963984540054
        center = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        power[metric + "__mc_lo"] = center - half
        power[metric + "__mc_hi"] = center + half
    power.to_csv(dest / "cell_summary.csv", index=False)
    selected = power[
        (power.n_taxa == 32)
        & (power.beta == 0)
        & power.half_identity_pct.isin([35, 10])
        & power.mean_pw_distance.isin([5, 20, 40])
    ]
    selected.to_csv(dest / "next_control_settings.csv", index=False)
    extra = [
        f"regime__{s.label}__{m}_{z}"
        for s in cfg.resolution_scenarios
        for m in ("V", "F", "frac_pairs")
        for z in ("daylight", "twilight", "midnight")
    ]
    overview = power.groupby(["half_identity_pct", "mean_pw_distance"])[metrics + extra].mean()
    overview.to_csv(dest / "overview_by_identity_and_depth.csv")
    power.groupby(["half_identity_pct", "n_taxa"])[metrics].mean().to_csv(
        dest / "overview_by_size.csv"
    )

    summary = dict(
        settings=len(power),
        datasets=len(truth),
        fitted_rows=len(fits),
        nonfinite_slope=int((~np.isfinite(truth["target__slope__estimate"])).sum()),
        nonconverged=int((~truth.converged.astype(bool)).sum()),
        confidence_intervals_available=False,
    )
    (dest / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(overview[metrics[:3]].round(3).to_string())


if __name__ == "__main__":
    main()

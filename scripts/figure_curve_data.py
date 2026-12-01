"""Embed saved dense-core fits in the standalone curve comparison."""

import json

import numpy as np
import pandas as pd
from arcadia_plot_style import render_figure_colors


def curve_comparison(root):
    fits = pd.read_parquet(root / "results/dense_core/fits.parquet")
    pairs = pd.read_parquet(root / "results/dense_core/pairs.parquet")
    cells = {}
    for (predictor, depth, half), group in fits.groupby(["predictor", "depth_index", "half_index"]):
        assert len(group) == 50 and group.replicate.nunique() == 50
        assert group.beta.eq(0).all()
        a = float(group["target__S_inf__truth"].iloc[0])
        k = float(group["target__k__truth"].iloc[0])
        observed = pairs[pairs.parent_id.isin(group.parent_id)]
        assert len(observed) == 50 * 496
        distances = observed[
            "true_distance" if predictor == "true" else "inferred_distance"
        ].to_numpy()
        scores = 1 - np.clip(
            a * (-np.expm1(-k * observed.true_distance.to_numpy()))
            + 0.02 * observed.standard_noise.to_numpy(),
            0,
            1,
        )
        bounds = [
            float(distances.min()),
            float(distances.max()),
            float(scores.min()),
            float(scores.max()),
        ]
        assert np.isfinite(bounds).all() and bounds[0] >= 0
        curves = []
        for _, row in group.sort_values("replicate").iterrows():
            ae, ke = row["target__S_inf__estimate"], row["target__k__estimate"]
            valid = bool(row.converged and np.isfinite([ae, ke]).all())
            whole = valid and abs(ae / a - 1) <= 0.25 and abs(ke / k - 1) <= 0.25
            assert whole == bool(row.both_parameters_25pct)
            initial = valid and abs(ae * ke / (a * k) - 1) <= 0.25
            curves.append(
                [float(ae) if valid else None, float(ke) if valid else None, initial, whole]
            )
        cells[f"{predictor}:{depth}:{half}"] = dict(
            d=float(group.mean_pw_distance.iloc[0]),
            h=float(group.half_distance.iloc[0]),
            a=a,
            k=k,
            fits=curves,
            observed_bounds=bounds,
        )
    assert len(cells) == 512
    markup = render_figure_colors(
        (root / "scripts/figure_templates/curve-comparison.html").read_text()
    )
    return markup.replace(
        "__CURVE_DATA__", json.dumps(cells, allow_nan=False, separators=(",", ":"))
    )

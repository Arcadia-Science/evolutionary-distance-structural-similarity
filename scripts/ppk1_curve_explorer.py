"""Render a self-contained slider from saved PPK1 curves; no browser-side fitting."""

import base64
import json
from pathlib import Path

import numpy as np
from arcadia_plot_style import render_figure_colors
from figure_page import fixed_aspect_css
from publication_figures import figure_path

TEMPLATE = Path(__file__).parent / "figure_templates/ppk1-curve-explorer.html"


def explorer_data(predictions, baseline, support, config):
    thresholds = config.get("explorer_identity_thresholds", [config["primary_identity_threshold"]])
    if not thresholds or config["primary_identity_threshold"] not in thresholds:
        raise ValueError("Explorer thresholds must include the primary threshold")
    grid = baseline.distance.to_numpy()

    def values(array):
        return [float(x) if np.isfinite(x) else None for x in array]

    def entry(frame, arm, n, draw):
        bounds = support[support.arm.eq(arm) & support.n_proteins.eq(n) & support.draw.eq(draw)]
        if (
            len(bounds) != 1
            or len(frame) != len(grid)
            or not np.allclose(frame.distance.to_numpy(), grid, rtol=0, atol=1e-12)
        ):
            raise ValueError("Explorer requires one support record and an identical curve grid")
        row = bounds.iloc[0]
        return dict(
            score=values(frame.score),
            bounds=values([row.distance_q_low, row.distance_q_high]),
            pairs=int(row.n_pairs),
        )

    full = support[support.draw.eq(-1)].iloc[0]
    payload = dict(
        distance=values(grid),
        full=entry(baseline, "all_pairs", full.n_proteins, -1),
        sizes=config["sample_sizes"],
        repeats=config["repeats"],
        threshold=config["primary_identity_threshold"],
        thresholds=thresholds,
        tail_percent=100 * config["display_tail_fraction"],
        samples={},
    )
    scores = list(baseline.score)
    for n in config["sample_sizes"]:
        selected = predictions[predictions.n_proteins.eq(n) & predictions.draw.ge(0)]
        entries = {}
        for arm, name in [("all_pairs", "all")] + [
            (f"within_groups_{threshold:g}", f"grouped_{threshold:g}") for threshold in thresholds
        ]:
            frame = selected[selected.arm.eq(arm)]
            if set(frame.draw.unique()) != set(range(config["repeats"])):
                raise ValueError("Explorer requires every configured sampling repeat")
            curves = []
            for _, repeat in frame.groupby("draw", sort=True):
                repeat = repeat.sort_values("distance")
                if len(repeat) != len(grid) or not np.allclose(
                    repeat.distance.to_numpy(), grid, rtol=0, atol=1e-12
                ):
                    raise ValueError("Explorer requires an identical curve grid")
                curves.append(repeat.score.to_numpy())
            matrix = np.asarray(curves)
            count = np.isfinite(matrix).sum(axis=0)
            median, low, high = (np.full(len(grid), np.nan) for _ in range(3))
            for i in np.flatnonzero(count):
                available = matrix[np.isfinite(matrix[:, i]), i]
                median[i] = np.median(available)
                # A single supported repeat supplies a line, but no spread estimate.
                if count[i] >= 2:
                    low[i], high[i] = np.quantile(available, [0.05, 0.95])
            entries[name] = dict(
                score=values(median),
                low=values(low),
                high=values(high),
                count=count.tolist(),
            )
            scores.extend(median)
            scores.extend(low)
            scores.extend(high)
        payload["samples"][str(n)] = entries
    # Keep axes fixed across settings, with the upper limit at the maximum similarity.
    finite = np.asarray(scores)[np.isfinite(scores)]
    payload["ylim"] = [
        float(np.floor(finite.min() * 100) / 100 - 0.01),
        1.0,
    ]
    return payload


def render_explorer(payload):
    """Standalone explorer HTML for a payload from explorer_data."""
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    fonts = []
    for family, name, weight in [
        ("Next", "Regular", 400),
        ("Next", "Medium", 500),
        ("Next", "SemiBold", 600),
        ("Mono", "Regular", 400),
    ]:
        path = (
            TEMPLATE.parents[2]
            / "reports/assets/fonts"
            / f"AtkinsonHyperlegible{family}-{name}.ttf"
        )
        font = base64.b64encode(path.read_bytes()).decode()
        fonts.append(
            f"@font-face{{font-family:'Atkinson Hyperlegible {family}';"
            f"src:url(data:font/ttf;base64,{font}) format('truetype');"
            f"font-weight:{weight};font-style:normal;font-display:swap;}}"
        )
    html = render_figure_colors(TEMPLATE.read_text())
    html = html.replace("@@BASE_CSS@@", fixed_aspect_css()).replace("@@FONTS@@", "".join(fonts))
    return render_figure_colors(html.replace("@@DATA@@", encoded))


def write_explorer(predictions, baseline, support, config, *, output_dir=None):
    html = render_explorer(explorer_data(predictions, baseline, support, config))
    target = figure_path("ppk_explorer", "html")
    if output_dir is not None:
        target = Path(output_dir) / target.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html)

"""Pairwise expected-identity guides and observed family-level twilight coverage."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from arcadia_plot_style import BACKGROUND, INK
from scipy.optimize import brentq

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.substitution import expected_identity

ROOT = Path(__file__).resolve().parents[1]
TWILIGHT_COLOR = "#8F8885"


@lru_cache(maxsize=1)
def expected_boundaries():
    """Distances at 35% then 20% expected identity under the saved core model."""
    cfg = load_config(ROOT / "config/dense_core.yaml")
    model = dict(
        matrix=cfg.substitution.matrix,
        alpha=cfg.substitution.gamma_alpha[0],
        p_inv=cfg.substitution.p_inv[0],
    )
    return tuple(
        brentq(lambda d, q=q: float(expected_identity(d, **model)) - q, 0, 1e4)
        for q in [0.35, 0.20]
    )


def mark_expected_twilight(ax, *, y=0.79):
    """Annotate pairwise axes only; never use on family-mean-distance heatmaps."""
    low, high = expected_boundaries()
    for d in [low, high]:
        ax.axvline(d, color=TWILIGHT_COLOR, ls=":", lw=1.7, zorder=0.5)
    transform = ax.get_xaxis_transform()
    ax.annotate(
        "",
        xy=(low, y),
        xytext=(high, y),
        xycoords=transform,
        arrowprops=dict(arrowstyle="|-|", color=TWILIGHT_COLOR, lw=1.5),
    )
    ax.text(
        np.sqrt(low * high),
        y + 0.035,
        "Expected twilight zone\n20–35% identity",
        transform=transform,
        ha="center",
        va="bottom",
        fontsize=8,
        color=INK,
        bbox=dict(facecolor=BACKGROUND, edgecolor="none", alpha=0.9, pad=1),
    )


def family_coverage(pairs, design):
    """Count observed identities inclusively; one record per independent family."""
    assert design.parent_id.is_unique
    q = pairs.observed_identity
    assert np.isfinite(q).all() and q.between(0, 1).all()
    assert not pairs.duplicated(["parent_id", "tip_i", "tip_j"]).any()
    per_family = (
        pairs.assign(twilight=q.between(0.20, 0.35))
        .groupby("parent_id")
        .agg(pairs=("twilight", "size"), twilight_pairs=("twilight", "sum"))
        .reset_index()
    )
    assert per_family.pairs.eq(496).all()
    assert set(per_family.parent_id) == set(design.parent_id)
    per_family["twilight_fraction"] = per_family.twilight_pairs / per_family.pairs
    return per_family.merge(design, on="parent_id", validate="one_to_one")


def write_core_coverage():
    """Reuse exactly the beta=0 heatmap families, independent of structural timing."""
    paths = [ROOT / f"results/dense_core/{name}.parquet" for name in ["pairs", "fits"]]
    pairs, fits = (pd.read_parquet(p) for p in paths)
    design = fits[["parent_id", "depth_index", "mean_pw_distance", "beta"]].drop_duplicates()
    assert len(design) == 800 and design.beta.eq(0).all()
    family = family_coverage(pairs, design)
    summary = family.groupby(["depth_index", "mean_pw_distance", "beta"], as_index=False).agg(
        families=("parent_id", "size"), mean_twilight_fraction=("twilight_fraction", "mean")
    )
    assert len(summary) == 16 and summary.families.eq(50).all()
    dest = ROOT / "results/twilight_plot_context"
    dest.mkdir(exist_ok=True)
    family.to_csv(dest / "families.csv", index=False)
    summary.to_csv(dest / "summary.csv", index=False)
    low, high = expected_boundaries()
    pd.DataFrame({"expected_identity": [0.35, 0.20], "pairwise_distance": [low, high]}).to_csv(
        dest / "expected_boundaries.csv", index=False
    )
    provenance = {
        "definition": "0.20 <= observed identity <= 0.35; known aligned positions",
        "interpretation": "Family-balanced mean pair fraction, not twilight-only recovery",
        "families": 800,
        "pairs_per_family": 496,
        "beta": 0,
        "sources": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths + [ROOT / "config/dense_core.yaml", Path(__file__)]
        },
        "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob("*.csv")},
    }
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return summary

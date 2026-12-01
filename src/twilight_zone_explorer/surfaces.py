"""Power surfaces, iso-power horizons, and the mediating-layer collapse (spec §6.10)."""

from pathlib import Path

import numpy as np
import pandas as pd


def build_surfaces(power_df: pd.DataFrame, value: str = "power_param_recovery") -> dict:
    """Reshape into (mean_pw_distance x beta) grids, one per relationship and noise level."""
    out: dict = {}
    keys = [
        c
        for c in (
            "true_form",
            "true_params",
            "n_taxa",
            "clock_cv",
            "gamma_alpha",
            "p_inv",
            "seq_length",
            "sigma0",
            "sigma1",
        )
        if c in power_df.columns
    ]
    # Only fields that actually differ between surfaces belong in a figure title; the rest
    # are constant for the whole run and live in config.resolved.yaml. A title naming all
    # eight is unreadable, and because bbox_inches="tight" grows the canvas to fit the
    # title, it silently squashes the plot it is describing.
    varying = {k for k in keys if power_df[k].nunique() > 1}
    titled = [k for k in keys if k in varying or k == "true_form"]
    for key, grp in power_df.groupby(keys, sort=True):
        pivot = grp.pivot_table(
            index="mean_pw_distance", columns="beta", values=value, dropna=False
        )
        key_t = key if isinstance(key, tuple) else (key,)
        out[key_t] = {
            "depths": pivot.index.to_numpy(dtype=float),
            "betas": pivot.columns.to_numpy(dtype=float),
            "power": pivot.to_numpy(dtype=float),
            "value": value,
            # field names travel with the values so figures can be labelled readably
            # instead of titled with a bare tuple.
            "key_fields": tuple(keys),
            "label": ", ".join(f"{k}={v}" for k, v in zip(keys, key_t, strict=True) if k in titled),
        }
    return out


def iso_power_horizons(surface: dict, threshold: float = 0.8) -> dict:
    """Interpolate a single successful band only when the observed grid supports one.

    Disconnected successful ranges and missing cells are explicitly flagged and
    return unavailable inner/outer values instead of an enclosing envelope.
    """
    depths, betas, power = surface["depths"], surface["betas"], surface["power"]
    inner, outer = [], []
    disconnected = np.zeros(betas.size, dtype=bool)
    incomplete = np.zeros(betas.size, dtype=bool)
    band_count = np.zeros(betas.size, dtype=int)
    censored_inner = np.zeros(betas.size, dtype=bool)
    censored_outer = np.zeros(betas.size, dtype=bool)
    for j in range(betas.size):
        col = power[:, j]
        ok = np.isfinite(col)
        incomplete[j] = not ok.all()
        above_mask = ok & (col >= threshold)
        band_count[j] = int(np.sum(above_mask & ~np.r_[False, above_mask[:-1]]))
        disconnected[j] = band_count[j] > 1
        if incomplete[j] or disconnected[j]:
            inner.append(np.nan)
            outer.append(np.nan)
            continue
        d, p = depths[ok], col[ok]
        above = np.flatnonzero(p >= threshold)
        if above.size == 0:
            inner.append(np.nan)
            outer.append(np.nan)
            continue

        def cross(i0: int, i1: int, d=d, p=p) -> float:
            # d and p are bound as defaults: the closure is only used inside this
            # iteration, but binding makes that explicit rather than incidental.
            p0, p1 = p[i0], p[i1]
            if p1 == p0:
                return float(d[i1])
            t = (threshold - p0) / (p1 - p0)
            return float(d[i0] + t * (d[i1] - d[i0]))

        # A boundary only exists if the threshold crossing is actually bracketed by the
        # grid. If power is still above threshold at the deepest cell, there is no outer
        # boundary *in this grid* -- reporting the grid edge would invent one, and the
        # headline result is exactly this boundary, so the distinction matters. NaN means
        # "not observed"; `censored_*` says which side ran off the end.
        lo, hi = above[0], above[-1]
        if lo > 0:
            inner.append(cross(lo - 1, lo))
        else:
            inner.append(np.nan)
            censored_inner[j] = True
        if hi < d.size - 1:
            outer.append(cross(hi + 1, hi))
        else:
            outer.append(np.nan)
            censored_outer[j] = True
    return {
        "betas": betas,
        "disconnected": disconnected,
        "incomplete": incomplete,
        "successful_band_count": band_count,
        "inner": np.asarray(inner, dtype=float),
        "outer": np.asarray(outer, dtype=float),
        "censored_inner": censored_inner,
        "censored_outer": censored_outer,
        "threshold": threshold,
    }


# phi_recoverable is a *shape* descriptor and cannot be a sufficient statistic for power:
# for an unclipped OU curve S_inf cancels out of phi entirely, yet changing S_inf at fixed
# structural noise plainly changes recoverability. So the amplitude (coupling), the noise
# scale, and the sequence length have to enter alongside it.
MEDIATING_PREDICTORS = (
    "dist_mean",
    "dist_cv",
    "dist_skew",
    "mean_reliability",
    "frac_rel_below_0.5",
    "frac_rel_below_0.1",
    "log_ess_pairs",
    "phi_recoverable",
    "coupling_true",
    "sigma_at_median_d",
    "seq_length",
)


def fit_collapse_model(fit_df: pd.DataFrame, seed: int = 0):
    """Logistic regression of per-replicate success on the mediating layer (Phase 2).

    Grouped by axis coordinates so the held-out score measures transfer to *unseen cells*
    rather than to unseen replicates of seen cells. This is the demonstration that the map
    is a statement about distance distributions rather than about our particular knobs.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = fit_df.copy()
    truth = df["fitted_form"] == df["true_form"]
    df = df[truth]
    df["log_ess_pairs"] = np.log(pd.to_numeric(df["ess_pairs"], errors="coerce").clip(lower=1.0))
    cols = [c for c in MEDIATING_PREDICTORS if c in df.columns]
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    y = df["param_recovered"].astype(int).to_numpy()
    groups = df["cell_id"].to_numpy()

    ok = X.notna().all(axis=1).to_numpy()
    X, y, groups = X[ok].to_numpy(), y[ok], groups[ok]
    if np.unique(y).size < 2:
        return {"auc": float("nan"), "note": "single-class outcome; no discrimination to measure"}

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    n_groups = np.unique(groups).size
    scores = []
    if n_groups >= 3:
        for tr, te in GroupKFold(n_splits=min(5, n_groups)).split(X, y, groups):
            if np.unique(y[tr]).size < 2 or np.unique(y[te]).size < 2:
                continue
            model.fit(X[tr], y[tr])
            scores.append(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))
    model.fit(X, y)
    return {
        "model": model,
        "predictors": cols,
        "auc_grouped_cv": float(np.mean(scores)) if scores else float("nan"),
        "n_folds": len(scores),
    }


def save_surfaces(surfaces: dict, horizons: dict, results_dir: str | Path) -> Path:
    """Persist surfaces and horizons as a tidy CSV alongside the figures."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, surf in surfaces.items():
        hz = horizons[key]
        for j, beta in enumerate(surf["betas"]):
            rows.append(
                {
                    "key": "|".join(map(str, key)),
                    "beta": beta,
                    "inner_horizon": hz["inner"][j],
                    "outer_horizon": hz["outer"][j],
                    # "no crossing inside the grid" is a different statement from
                    # "a boundary sits at the grid edge"
                    "inner_censored": bool(hz["censored_inner"][j]),
                    "outer_censored": bool(hz["censored_outer"][j]),
                    "threshold": hz["threshold"],
                    "disconnected": bool(hz["disconnected"][j]),
                    "incomplete": bool(hz["incomplete"][j]),
                    "successful_band_count": int(hz["successful_band_count"][j]),
                }
            )
    path = results_dir / "horizons.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path

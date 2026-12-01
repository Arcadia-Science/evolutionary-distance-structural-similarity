"""Group-specific fits and family-balanced summaries without pooling components."""

import numpy as np
import pandas as pd

from .sampling import partition
from .sampling_recovery import fit_selected


def component_masks(edges, target, present, n_vertices=320):
    """Include singletons; determine membership from search connectivity only."""
    target = np.asarray(target, dtype=int)
    present = np.asarray(present, dtype=bool)
    if present.shape != target.shape or len(set(target)) != len(target):
        raise ValueError("Unique targets and an aligned presence mask required")
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    keep = np.ones(n_vertices, dtype=bool)
    keep[target[~present]] = False
    remaining = edges[keep[edges].all(axis=1)]
    labels = partition(n_vertices, remaining)
    i, j = np.triu_indices(len(target), 1)
    groups = []
    for label in np.unique(labels[target[present]]):
        members = np.flatnonzero(present & (labels[target] == label))
        inside = np.isin(i, members) & np.isin(j, members)
        groups.append((members, inside))
    groups.sort(key=lambda g: int(g[0][0]))
    return groups, labels, remaining


def diagnostics(x, d, y, mask, between, h, fit):
    """Truth-based diagnostics do not enter fitting or select group membership."""
    x, d, y = map(np.asarray, (x, d, y))
    clean = 0.6 * (-np.expm1(-np.log(2) * d / h))
    out = dict(
        true_distance_min=float(d[mask].min()) if mask.any() else np.nan,
        true_distance_max=float(d[mask].max()) if mask.any() else np.nan,
        predictor_min=float(x[mask].min()) if mask.any() else np.nan,
        predictor_max=float(x[mask].max()) if mask.any() else np.nan,
        observed_score_range=float(np.ptp(y[mask])) if mask.any() else np.nan,
        clean_score_range=float(np.ptp(clean[mask])) if mask.any() else np.nan,
        between_pairs=int(between.sum()),
        between_outside_fraction=np.nan,
        local_clean_rmse=np.nan,
        common_domain_rmse=np.nan,
        between_clean_rmse=np.nan,
    )
    if mask.any() and between.any():
        out["between_outside_fraction"] = float(
            ((x[between] < x[mask].min()) | (x[between] > x[mask].max())).mean()
        )
    if fit["status"] == "fitted":

        def prediction(z):
            return fit["amplitude"] * (-np.expm1(-fit["rate"] * z))

        out["local_clean_rmse"] = float(np.sqrt(np.mean((prediction(x[mask]) - clean[mask]) ** 2)))
        out["common_domain_rmse"] = float(np.sqrt(np.mean((prediction(d) - clean) ** 2)))
        if between.any():
            out["between_clean_rmse"] = float(
                np.sqrt(np.mean((prediction(x[between]) - clean[between]) ** 2))
            )
    return out


def fit_group(x, y, mask, half_distance):
    """Use exactly the existing fitter and success criteria, including input guards."""
    return fit_selected(x, y, mask, half_distance)


KEYS = ["cell", "replicate", "size", "draw", "half_distance", "predictor"]


def family_draw_summary(groups):
    """Group-weight and protein-weight within draws before averaging families."""
    required = [*KEYS, "group_id", "n_proteins", "status", "initial_success", "whole_success"]
    if not set(required).issubset(groups.columns):
        raise ValueError("Missing group outcomes or family/draw identifiers")
    if groups.duplicated([*KEYS, "group_id"]).any():
        raise ValueError("Duplicate group records")
    rows = []
    for key, frame in groups.groupby(KEYS, sort=False):
        row = dict(zip(KEYS, key, strict=True))
        sizes = frame.n_proteins.to_numpy()
        if sizes.sum() != row["size"] or np.any(sizes < 1):
            raise ValueError("Group sizes must partition the sampled proteins")
        valid = frame.status.eq("fitted")
        row.update(
            n_groups=len(frame),
            n_fitted_groups=int(valid.sum()),
            group_fit_fraction=float(valid.mean()),
            protein_fit_fraction=float(np.average(valid, weights=sizes)),
            singleton_group_fraction=float((sizes == 1).mean()),
            singleton_protein_fraction=float(sizes[sizes == 1].sum() / sizes.sum()),
            multiple_fitted_groups=bool(valid.sum() >= 2),
        )
        for target in ["initial", "whole"]:
            score = frame[f"{target}_success"].to_numpy(float)
            row[f"{target}_group_success"] = score.mean()
            row[f"{target}_protein_success"] = np.average(score, weights=sizes)
            row[f"{target}_any_success"] = bool(score.any())
        for name in ["initial", "amplitude", "rate"]:
            error = frame.loc[valid, f"{name}_relative_error"].to_numpy(float)
            ratios = 1 + error
            row[f"{name}_log10_sd"] = (
                float(np.std(np.log10(ratios), ddof=1)) if len(ratios) >= 2 else np.nan
            )
        for name in ["local_clean_rmse", "common_domain_rmse", "between_clean_rmse"]:
            row[name] = frame.loc[valid, name].mean()
        row["between_outside_fraction"] = frame.loc[valid, "between_outside_fraction"].mean()
        rows.append(row)
    return pd.DataFrame(rows)

"""Orchestrate cells x replicates: parallel, resumable (spec §8)."""

import itertools
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from .config import SweepConfig
from .io import FIT_COLUMNS, metric_provenance, read_parquet, write_parquet, write_resolved_config
from .numerical_environment import numerical_environment
from .pipeline import run_replicate
from .scoring import aggregate_cell, classify_boundary


def enumerate_cells(cfg: SweepConfig) -> list[dict]:
    """Expand the config grid into cells. ``cell_id`` is the index into this list.

    Cell order is fully determined by the config, so ``cell_id`` is stable across runs --
    which is what makes both the derived seeds and resume-by-filename meaningful.
    """
    cells: list[dict] = []
    for rel in cfg.relationships:
        param_names = sorted(rel.params)
        param_grids = [rel.params[k] for k in param_names]
        for (
            n_taxa,
            mpd,
            beta,
            clock_cv,
            alpha,
            p_inv,
            seq_len,
            sigma0,
            sigma1,
            theta_vals,
        ) in itertools.product(
            cfg.tree_axes.n_taxa,
            cfg.tree_axes.mean_pw_distance,
            cfg.tree_axes.beta,
            cfg.tree_axes.clock_cv,
            cfg.substitution.gamma_alpha,
            cfg.substitution.p_inv,
            cfg.substitution.seq_length,
            cfg.noise.sigma0,
            cfg.noise.sigma1,
            itertools.product(*param_grids),
        ):
            cells.append(
                {
                    "cell_id": len(cells),
                    "n_taxa": n_taxa,
                    "mean_pw_distance": mpd,
                    "beta": beta,
                    "clock_cv": clock_cv,
                    "gamma_alpha": alpha,
                    "p_inv": p_inv,
                    "seq_length": seq_len,
                    "sigma0": sigma0,
                    "sigma1": sigma1,
                    "true_form": rel.name,
                    "true_params": dict(zip(param_names, theta_vals, strict=True)),
                }
            )
    return cells


def _is_reusable(cells_dir: Path, cell: dict, cfg: SweepConfig) -> bool:
    """Whether an existing cell file can be skipped on a resume.

    Existence alone is not enough: the same path is reused for a *different* config, and a
    partial write from an interrupted run would be silently accepted. So check the
    provenance stamp and that the file actually reads back.
    """
    path = cells_dir / f"cell_{cell['cell_id']:05d}.parquet"
    if not path.exists():
        return False
    try:
        df, meta = read_parquet(path)
    except Exception:
        return False
    return (
        meta.get("config_hash") == cfg.config_hash
        and meta.get("metric_signature") == metric_provenance(cfg)["metric_signature"]
        and meta.get("numerical_signature") == numerical_environment()["signature"]
        and len(df) > 0
    )


def _run_cell(cell: dict, cfg: SweepConfig) -> pd.DataFrame:
    rows: list[dict] = []
    for rep in range(cfg.runtime.replicates):
        rows.extend(run_replicate(cell, rep, cfg))
    df = pd.DataFrame(rows)
    ordered = [c for c in FIT_COLUMNS if c in df.columns]
    extra = [c for c in df.columns if c not in ordered]
    return df[ordered + extra]


def run_sweep(cfg: SweepConfig, force: bool = False) -> Path:
    """Run every cell, one parquet each. Existing cell files are skipped unless ``force``.

    Parallelism is over cells; each replicate is self-contained and builds its own RNG
    from a derived seed inside the worker, so nothing stochastic crosses a process
    boundary (a Generator handed to a loky worker is pickled, and mutations to it are
    silently discarded on return).
    """
    results_dir = Path(cfg.runtime.results_dir)
    cells_dir = results_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    write_resolved_config(cfg, results_dir)

    todo = [c for c in enumerate_cells(cfg) if force or not _is_reusable(cells_dir, c, cfg)]

    def work(cell: dict) -> None:
        df = _run_cell(cell, cfg)
        write_parquet(df, cells_dir / f"cell_{cell['cell_id']:05d}.parquet", cfg)

    if todo:
        Parallel(n_jobs=cfg.runtime.n_jobs, verbose=5)(delayed(work)(c) for c in todo)
    return results_dir


def aggregate(results_dir: str | Path, cfg: SweepConfig) -> tuple[Path, Path]:
    """Concatenate per-cell parquet into ``fits.parquet`` and ``power.parquet``."""
    results_dir = Path(results_dir)
    files = sorted((results_dir / "cells").glob("cell_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no cell parquet files under {results_dir / 'cells'}")

    expected_signature = metric_provenance(cfg)["metric_signature"]
    frames = []
    for path in files:
        frame, meta = read_parquet(path)
        if (
            meta.get("config_hash") != cfg.config_hash
            or meta.get("metric_signature") != expected_signature
            or meta.get("numerical_signature") != numerical_environment()["signature"]
        ):
            raise ValueError(
                f"incompatible config, metric or numerical provenance in {path}; "
                "recompute or explicitly migrate legacy summaries before aggregation"
            )
        frames.append(frame)
    fits = pd.concat(frames, ignore_index=True)
    fits_path = write_parquet(fits, results_dir / "fits.parquet", cfg)

    power = pd.DataFrame([aggregate_cell(g, cfg) for _, g in fits.groupby("cell_id", sort=True)])

    # boundary_flag is a property of a power-vs-depth *series*, so it can only be
    # assigned after the cells are pooled -- hence here rather than in aggregate_cell.
    # `true_params` MUST be in the grouping. classify_boundary reads a power-versus-depth
    # series, so every non-depth coordinate has to be held fixed within a group -- including
    # the generating relationship's parameters. Omitting them pooled all four values of k in
    # the speed sweep into one series and mislabelled 53 of 252 cells. The power record
    # itself carried true_params correctly; only this grouping was wrong, which is why the
    # bug survived an earlier partial fix.
    strata = [
        c
        for c in (
            "n_taxa",
            "beta",
            "clock_cv",
            "gamma_alpha",
            "p_inv",
            "seq_length",
            "sigma0",
            "sigma1",
            "true_form",
            "true_params",
        )
        if c in power.columns
    ]
    power["boundary_flag"] = ""
    for _, idx in power.groupby(strata, sort=False).groups.items():
        sub = power.loc[idx].sort_values("mean_pw_distance")
        tags = classify_boundary(
            sub["mean_pw_distance"].to_numpy(),
            sub["power_param_recovery"].to_numpy(),
            cfg.scoring.power_threshold,
        )
        power.loc[sub.index, "boundary_flag"] = tags

    power_path = write_parquet(power, results_dir / "power.parquet", cfg)
    return fits_path, power_path

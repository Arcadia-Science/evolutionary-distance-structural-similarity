"""Typer entry points (spec §11). Installed as ``tze``."""

import json
from pathlib import Path

import typer
import yaml


def _load_cli_config(path):
    from .config import load_config

    try:
        return load_config(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc), param_hint="config") from exc


app = typer.Typer(add_completion=False, help=__doc__)


@app.command("validate-config")
def validate_config(config: Path = typer.Argument(..., help="path to a sweep YAML")) -> None:
    """Load, validate, and print the resolved config plus its stable hash."""
    from .config import axis_a_reach
    from .sweep import enumerate_cells

    cfg = _load_cli_config(config)
    typer.echo(json.dumps(cfg.model_dump(mode="json"), indent=2, sort_keys=True))
    cells = enumerate_cells(cfg)
    typer.echo("")
    typer.echo(f"config_hash : {cfg.config_hash}")
    typer.echo(f"cells       : {len(cells)}")
    typer.echo(
        f"replicates  : {cfg.runtime.replicates}  ({len(cells) * cfg.runtime.replicates} total)"
    )

    reach = axis_a_reach(cfg)
    typer.echo(
        f"axis A      : deepest mean pairwise distance {reach['deepest_mean_pw_distance']:g}, "
        f"reliability there {reach['reliability_at_deepest_mean']:.3f}"
    )
    if not reach["reaches_outer_horizon"]:
        typer.secho(
            "\nWARNING: at the deepest cell the mean pair still has reliability > 0.5, so most\n"
            "pairs sit well inside the light. Power vs depth will read as a ramp rather than a\n"
            "band, and the outer horizon will not appear -- not because it is absent, but because\n"
            "the grid does not reach it. Extend tree_axes.mean_pw_distance (e.g. out to 20).",
            fg=typer.colors.YELLOW,
        )


@app.command("sweep")
def sweep_cmd(
    config: Path = typer.Argument(...),
    force: bool = typer.Option(False, "--force", help="recompute cells that already exist"),
    dump_pairs: bool = typer.Option(False, "--dump-pairs", help="persist per-pair tables (large)"),
) -> None:
    """Run every cell (resumable), writing one parquet per cell."""
    from .sweep import run_sweep

    cfg = _load_cli_config(config)
    if dump_pairs:
        cfg.runtime.dump_pairs = True
    out = run_sweep(cfg, force=force)
    typer.echo(f"wrote cells to {out / 'cells'}")


@app.command("aggregate")
def aggregate_cmd(
    results_dir: Path = typer.Argument(...),
    config: Path = typer.Option(..., "--config", "-c", help="the config the sweep was run with"),
) -> None:
    """Concatenate per-cell parquet into fits.parquet and power.parquet."""
    from .sweep import aggregate

    fits, power = aggregate(results_dir, _load_cli_config(config))
    typer.echo(f"wrote {fits}\nwrote {power}")


@app.command("surfaces")
def surfaces_cmd(
    results_dir: Path = typer.Argument(...),
    threshold: float = typer.Option(0.8, "--threshold"),
    collapse: bool = typer.Option(
        False, "--collapse", help="fit the mediating-layer model (Phase 2)"
    ),
) -> None:
    """Build power surfaces, extract horizons, and render figures."""
    from .io import read_parquet
    from .surfaces import build_surfaces, fit_collapse_model, iso_power_horizons, save_surfaces
    from .viz.surfaces import plot_power_heatmap, plot_power_vs_depth

    results_dir = Path(results_dir)
    power_df, _ = read_parquet(results_dir / "power.parquet")
    surfaces = build_surfaces(power_df)
    horizons = {k: iso_power_horizons(s, threshold) for k, s in surfaces.items()}
    figs = results_dir / "figures"

    for key, surf in surfaces.items():
        tag = "_".join(str(k).replace(".", "p") for k in key)
        label = surf.get("label") or ", ".join(str(k) for k in key)
        plot_power_heatmap(
            surf, horizons[key], f"Parameter-recovery power - {label}", figs / f"heatmap_{tag}.png"
        )
        plot_power_vs_depth(surf, threshold, f"Power vs depth - {label}", figs / f"depth_{tag}.png")

    path = save_surfaces(surfaces, horizons, results_dir)
    typer.echo(f"wrote {path}\nwrote figures to {figs}")

    for key, hz in horizons.items():
        never = int(((hz["successful_band_count"] == 0) & ~hz["incomplete"]).sum())
        label = ", ".join(map(str, key))
        typer.echo(f"  {label}: {never}/{hz['betas'].size} beta columns never reach the threshold")

    if collapse:
        fits_df, _ = read_parquet(results_dir / "fits.parquet")
        res = fit_collapse_model(fits_df)
        typer.echo(f"collapse model AUC (grouped CV): {res.get('auc_grouped_cv')}")


@app.command("sanity")
def sanity_cmd(
    fast: bool = typer.Option(False, "--fast", help="loose tolerances, tiny sizes"),
) -> None:
    """Run the scientific acceptance checks (spec §9)."""
    import subprocess
    import sys

    args = [sys.executable, "-m", "pytest", "tests/test_sanity.py", "-v"]
    if fast:
        args += ["-m", "not slow"]
    raise typer.Exit(subprocess.call(args))


@app.command("diagnose")
def diagnose_cmd(
    msa: Path = typer.Option(..., "--msa"),
    surface: Path = typer.Option(..., "--surface"),
    tree: Path | None = typer.Option(None, "--tree"),
) -> None:
    """Per-family go/no-go (Phase 4)."""
    from .diagnostic import diagnose

    typer.echo(json.dumps(diagnose(msa, tree, surface, None), indent=2))


@app.command("validate")
def validate_cmd(
    manifest: Path = typer.Option(..., "--manifest"),
    surface: Path = typer.Option(..., "--surface"),
) -> None:
    """Experimental-set comparison table (Phase 4)."""
    from .validation import validate_against_experimental

    typer.echo(validate_against_experimental(manifest, surface, None, None).to_string())


if __name__ == "__main__":  # pragma: no cover
    app()

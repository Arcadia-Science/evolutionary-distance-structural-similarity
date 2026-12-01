"""Run the prespecified dense core; saved parent data support independent reanalysis."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.dense_core import PROTOCOL, run_parent
from twilight_zone_explorer.dense_protocol import (
    execution_metadata,
    require_matching_checkpoint,
    validate_dense_config,
)
from twilight_zone_explorer.io import (
    metric_provenance,
    read_parquet,
    write_parquet,
    write_resolved_config,
)


def main(config_path="config/dense_core.yaml", *, check_design=False):
    cfg = load_config(config_path)
    dest = Path(cfg.runtime.results_dir)
    grid = pd.read_csv("results/study_design/proposed_core_grid.csv")
    validate_dense_config(cfg, grid)
    halves = grid.drop_duplicates("half_index").sort_values("half_index").half_distance.to_numpy()
    np.testing.assert_allclose(cfg.relationships[0].params["k"], np.log(2) / halves)
    np.testing.assert_allclose(
        cfg.tree_axes.mean_pw_distance, sorted(grid.mean_pw_distance.unique())
    )
    if check_design:
        print(f"Validated {config_path}: 256 cells, 800 independent families; no simulations run.")
        return
    signature = metric_provenance(cfg)["metric_signature"]
    execution = execution_metadata(
        cfg, signature, __file__, "results/study_design/proposed_core_grid.csv"
    )
    # Validate before writing any configuration or result into an existing run.
    for path in list((dest / "cells").glob("*.parquet")) + list(dest.glob("*.parquet")):
        _, metadata = read_parquet(path)
        require_matching_checkpoint(metadata, execution)
    write_resolved_config(cfg, dest)

    def work(i):
        paths = [
            dest / "cells" / f"{kind}_{i:02d}.parquet" for kind in ["fits", "budgets", "pairs"]
        ]
        if all(p.exists() for p in paths):
            existing = [read_parquet(p) for p in paths]
            for _, metadata in existing:
                require_matching_checkpoint(metadata, execution)
            if all(
                m.get("metric_signature") == signature and m.get("config_hash") == cfg.config_hash
                for _, m in existing
            ):
                if [len(d) for d, _ in existing] == [1600, 800, 24800]:
                    return
        fits, budgets, pairs = [], [], []
        for rep in range(cfg.runtime.replicates):
            f, b, p = run_parent(i, rep, cfg, halves)
            fits.extend(f)
            budgets.extend(b)
            pairs.append(pd.DataFrame(p))
        for frame, path in zip(
            [pd.DataFrame(fits), pd.DataFrame(budgets), pd.concat(pairs)], paths, strict=True
        ):
            write_parquet(frame, path, cfg, extra_metadata=execution)
        print(f"Completed depth {i+1}/16", flush=True)

    Parallel(n_jobs=cfg.runtime.n_jobs, verbose=5)(delayed(work)(i) for i in range(16))
    frames = {}
    for kind in ["fits", "budgets", "pairs"]:
        frames[kind] = pd.concat(
            [read_parquet(dest / "cells" / f"{kind}_{i:02d}.parquet")[0] for i in range(16)],
            ignore_index=True,
        )
        write_parquet(frames[kind], dest / f"{kind}.parquet", cfg, extra_metadata=execution)
    fits, budgets, pairs = (frames[k] for k in ["fits", "budgets", "pairs"])
    assert len(fits) == 25600 and len(budgets) == 12800 and len(pairs) == 396800
    assert fits.parent_id.nunique() == 800
    assert not fits.duplicated(["parent_id", "half_index", "predictor"]).any()
    for key in ["identity_hash", "noise_hash", "tree_distance_hash"]:
        assert fits.groupby("parent_id")[key].nunique().eq(1).all()
    assert fits.groupby(["parent_id", "half_index"]).response_hash.nunique().eq(1).all()
    for basis in ["observed", "expected"]:
        prefix = f"identity__{basis}__"
        np.testing.assert_allclose(
            sum(budgets[prefix + z + "__V"] for z in ["daylight", "twilight", "midnight"]),
            budgets[prefix + "V_total"],
            atol=1e-16,
        )
        for label in ["fine_5pct", "coarse_25pct", "absolute_only"]:
            cols = [
                c for c in budgets if c.startswith(prefix + "cross__" + label) and c.endswith("__V")
            ]
            np.testing.assert_allclose(
                budgets[cols].sum(axis=1), budgets[prefix + "V_total"], atol=1e-16
            )
    manifest = dict(
        **execution,
        protocol=PROTOCOL,
        config_hash=cfg.config_hash,
        metric_signature=signature,
        parent_families=800,
        response_datasets=12800,
        fits=25600,
        nonconverged=int((~fits.converged).sum()),
        interval_calibration=False,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        grid_sha256=hashlib.sha256(
            Path("results/study_design/proposed_core_grid.csv").read_bytes()
        ).hexdigest(),
    )
    (dest / "validation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-design", action="store_true", help="Validate prerequisites only")
    main(check_design=parser.parse_args().check_design)

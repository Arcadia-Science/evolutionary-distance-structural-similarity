"""Execute the five prespecified topology extensions using the unchanged core protocol."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from dense_core import main as run_core
from dense_core_report import main as report_core

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.io import read_parquet
from twilight_zone_explorer.rng import spawn
from twilight_zone_explorer.trees import imbalance_indices, make_tree, true_pairwise_distances

EXTENSIONS = ["minus1p9", "minus1p5", "minus0p75", "plus2", "plus10"]


def main(*, check_design=False):
    sources = [("core", "config/dense_core.yaml")]
    if check_design:
        run_core("config/dense_core.yaml", check_design=True)
    for label in EXTENSIONS:
        config = f"config/dense_topology_{label}.yaml"
        print(f"Starting topology {label}", flush=True)
        run_core(config, check_design=check_design)
        if check_design:
            continue
        report_core(load_config(config).runtime.results_dir)
        sources.append((label, config))
    if check_design:
        return
    dest = Path("results/dense_topology")
    records = []
    for label, config in sources:
        cfg = load_config(config)
        source = Path(cfg.runtime.results_dir)
        budget = pd.read_parquet(
            source / "budgets.parquet",
            columns=[
                "parent_id",
                "tree_distance_hash",
                "identity__observed__daylight__pair_fraction",
                "identity__observed__twilight__pair_fraction",
                "identity__observed__midnight__pair_fraction",
            ],
        )
        budget = budget.drop_duplicates("parent_id").set_index("parent_id")
        import hashlib

        for i, d in enumerate(cfg.tree_axes.mean_pw_distance):
            for rep in range(cfg.runtime.replicates):
                parent = i * cfg.runtime.replicates + rep
                tree = make_tree(
                    32,
                    cfg.tree_axes.beta[0],
                    0.3,
                    d,
                    spawn(cfg.seed_hash, i, rep, "topology"),
                    "coalescent",
                )
                _, D = true_pairwise_distances(tree)
                pairs = D[np.triu_indices(32, 1)]
                assert (
                    hashlib.sha256(pairs.tobytes()).hexdigest()
                    == budget.loc[parent, "tree_distance_hash"]
                )
                records.append(
                    dict(
                        beta=cfg.tree_axes.beta[0],
                        source=label,
                        parent_id=parent,
                        depth_index=i,
                        mean_pw_distance=d,
                        **imbalance_indices(tree),
                        distance_q10=float(np.quantile(pairs, 0.1)),
                        distance_median=float(np.median(pairs)),
                        distance_q90=float(np.quantile(pairs, 0.9)),
                        distance_cv=float(np.std(pairs) / np.mean(pairs)),
                        daylight_pairs=budget.loc[
                            parent, "identity__observed__daylight__pair_fraction"
                        ],
                        twilight_pairs=budget.loc[
                            parent, "identity__observed__twilight__pair_fraction"
                        ],
                        midnight_pairs=budget.loc[
                            parent, "identity__observed__midnight__pair_fraction"
                        ],
                    )
                )
        _, meta = read_parquet(source / "fits.parquet")
        manifest = json.loads((source / "validation.json").read_text())
        assert meta["metric_signature"] == manifest["metric_signature"]
    pd.DataFrame(records).to_csv(dest / "parent_tree_metrics.csv", index=False)
    for kind in ["summary", "budget_summary", "paired_contrasts"]:
        frames = []
        for label, config in sources:
            cfg = load_config(config)
            frame = pd.read_csv(Path(cfg.runtime.results_dir) / (kind + ".csv"))
            frame["beta"] = cfg.tree_axes.beta[0]
            frame["source"] = label
            frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(dest / (kind + ".csv"), index=False)
    manifests = [
        json.loads((Path(load_config(c).runtime.results_dir) / "validation.json").read_text())
        for _, c in sources
    ]
    manifest = dict(
        betas=[load_config(c).tree_axes.beta[0] for _, c in sources],
        total_settings=1536,
        total_parent_families=4800,
        total_responses=76800,
        total_fits=153600,
        new_fits=128000,
        nonconverged=sum(m["nonconverged"] for m in manifests),
        core_reused=True,
        independent_across_beta=True,
        configs=[c for _, c in sources],
        source_manifests=manifests,
    )
    (dest / "validation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "source_manifests"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-design", action="store_true", help="Validate all six designs only")
    main(check_design=parser.parse_args().check_design)

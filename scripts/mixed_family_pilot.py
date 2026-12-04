"""Execute the frozen 45-collection raw-sequence feasibility pilot."""

import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from twilight_zone_explorer import observables, substitution, trees
from twilight_zone_explorer.config import SweepConfig, load_config
from twilight_zone_explorer.dense_core import identity_bands
from twilight_zone_explorer.grouping import identity_components, partition_scores, retention_budget
from twilight_zone_explorer.rng import derive_seed, spawn
from twilight_zone_explorer.sequence_grouping import SEARCH_FLAGS, search_components

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/mixed_family_pilot"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    subprocess.run([sys.executable, str(ROOT / "scripts/check_mmseqs.py")], check=True)
    raw = load_config(ROOT / "config/dense_core.yaml").model_dump(mode="json")
    raw["tree_axes"]["beta"] = [-1.9, 0.0, 10.0]
    raw["tree_axes"]["mean_pw_distance"] = [
        1.4390722014620525,
        4.348677982066173,
        13.141105896211556,
    ]
    raw["runtime"].update(seed=20260914, seed_policy="scientific_v1", replicates=5)
    cfg = SweepConfig.model_validate(raw)
    DEST.mkdir(parents=True, exist_ok=False)
    files = sorted((ROOT / "src/twilight_zone_explorer").rglob("*.py"))
    files += sorted((ROOT / "src/twilight_zone_explorer").rglob("*.paml"))
    files += [
        Path(__file__),
        ROOT / "docs/checkpoint-protocols.md",
        ROOT / "external-tools.lock.json",
        ROOT / "config/dense_core.yaml",
    ]
    save_json(
        DEST / "manifest.json",
        dict(
            protocol="mixed-family-pilot/v1",
            phase="pilot_only",
            planned_collections=45,
            config=cfg.model_dump(mode="json"),
            seed_hash=cfg.seed_hash,
            sources={str(p.relative_to(ROOT)): digest(p) for p in files},
            external_tool=json.loads((ROOT / "external-tools.lock.json").read_text()),
            external_tool_binary_sha256=digest(ROOT / ".tools/mmseqs/bin/mmseqs"),
            python=sys.version,
            platform=platform.platform(),
            packages={p: version(p) for p in ["numpy", "scipy", "pandas", "pyarrow", "pydantic"]},
        ),
    )
    scores, budgets = [], []
    i, j = np.triu_indices(32, 1)
    for shape_index, beta in enumerate(cfg.tree_axes.beta):
        for depth_index, depth in enumerate(cfg.tree_axes.mean_pw_distance):
            cell = shape_index * 3 + depth_index
            for rep in range(5):
                start = time.monotonic()
                dest = DEST / f"cell{cell}_rep{rep}"
                dest.mkdir()
                status = dict(
                    cell=cell, replicate=rep, beta=beta, mean_pw_distance=depth, status="started"
                )
                save_json(dest / "status.json", status)
                try:
                    # IDs and ordering use their own namespace, unrelated to sequence draws.
                    id_rng = spawn(cfg.seed_hash + ":identifiers", cell, rep, "sequences")
                    names = [f"p{x:04d}" for x in id_rng.permutation(320)]
                    records, truths = [], []
                    for family in range(10):
                        stream = rep * 10 + family
                        tree = trees.make_tree(
                            32, beta, 0.3, depth, spawn(cfg.seed_hash, cell, stream, "topology")
                        )
                        labels, distances = trees.true_pairwise_distances(tree)
                        seq_seed = derive_seed(cfg.seed_hash, cell, stream, "sequences")
                        seqs = substitution.simulate_columns(tree, length=300, seed=seq_seed)
                        (dest / f"truth_tree_{family}.nwk").write_text(trees.to_newick(tree))
                        for tip, label in enumerate(labels):
                            name = names[family * 32 + tip]
                            records.append((name, seqs[label]))
                            truths.append(
                                dict(
                                    id=name,
                                    family=family,
                                    tip=tip,
                                    sequence_seed=seq_seed,
                                    stream=stream,
                                )
                            )
                        if family == 0:
                            d = distances[i, j]
                            q = observables.pairwise_identity(seqs, labels)[i, j]
                    order = id_rng.permutation(320)
                    fasta = dest / "input.fasta"
                    fasta.write_text("".join(f">{records[k][0]}\n{records[k][1]}\n" for k in order))
                    ids = [records[k][0] for k in order]
                    truth = pd.DataFrame(truths).set_index("id").loc[ids].reset_index()
                    truth.to_csv(dest / "truth.csv", index=False)
                    hits = dest / "hits.tsv"
                    with tempfile.TemporaryDirectory(prefix="search-", dir=dest) as scratch:
                        command = [
                            str(ROOT / ".tools/mmseqs/bin/mmseqs"),
                            "easy-search",
                            str(fasta),
                            str(fasta),
                            str(hits),
                            scratch,
                            *SEARCH_FLAGS,
                        ]
                        status["command"] = command
                        save_json(dest / "status.json", status)
                        with (dest / "search.log").open("w") as log:
                            subprocess.run(
                                command,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                check=True,
                                timeout=120,
                            )
                    groups, edges = search_components(ids, hits.read_text())
                    truth["group"] = groups
                    truth.to_csv(dest / "partitions.csv", index=False)
                    anchor = ids.index(names[0])
                    metric = partition_scores(truth.family, groups, 0, anchor)
                    target_groups = groups[[ids.index(name) for name in names[:32]]]
                    retained = target_groups[i] == target_groups[j]
                    baseline = identity_components(q, 32, 0.3)
                    baseline_kept = baseline[i] == baseline[j]
                    noise = spawn(cfg.seed_hash, cell, rep * 10, "structure_noise").normal(
                        size=len(d)
                    )
                    pair_frame = pd.DataFrame(
                        dict(
                            tip_i=i,
                            tip_j=j,
                            true_distance=d,
                            known_alignment_identity=q,
                            retained=retained,
                            baseline_retained=baseline_kept,
                            standard_noise=noise,
                            identity_band=identity_bands(q),
                        )
                    )
                    pair_frame.to_parquet(dest / "target_pairs.parquet", index=False)
                    common = dict(cell=cell, replicate=rep, beta=beta, mean_pw_distance=depth)
                    for h in [0.1, 3.981071705534973, 100.0]:
                        clean = 0.6 * (1 - np.exp(-np.log(2) * d / h))
                        for response_name, response in [
                            ("clean", clean),
                            ("noisy", np.clip(clean + 0.02 * noise, 0, 1)),
                        ]:
                            for grouping, kept in [
                                ("mmseqs", retained),
                                ("known_alignment", baseline_kept),
                            ]:
                                budget = retention_budget(response, kept)
                                assert np.isclose(
                                    budget["V_all"],
                                    budget["V_retained"] + budget["V_lost"],
                                    rtol=1e-12,
                                    atol=1e-15,
                                )
                                budgets.append(
                                    dict(
                                        **common,
                                        half_distance=h,
                                        response=response_name,
                                        grouping=grouping,
                                        **budget,
                                    )
                                )
                    for band in ["daylight", "twilight", "midnight"]:
                        mask = identity_bands(q) == band
                        metric[band + "_pairs"] = int(mask.sum())
                        metric[band + "_retained"] = int((mask & retained).sum())
                    metric["baseline_pair_retention"] = float(baseline_kept.mean())
                    metric["direct_edges"] = len(edges)
                    scores.append(dict(**common, **metric))
                    status.update(
                        status="passed",
                        elapsed_seconds=time.monotonic() - start,
                        hashes={
                            p.name: digest(p)
                            for p in dest.iterdir()
                            if p.is_file() and p.name != "status.json"
                        },
                    )
                    save_json(dest / "status.json", status)
                    print(
                        f"{cell * 5 + rep + 1}/45: cell {cell}, replicate {rep}, "
                        f"pairs retained {metric['target_pair_retention']:.3f}, "
                        f"false joins {metric['false_joined_pairs']}",
                        flush=True,
                    )
                except Exception as exc:
                    status.update(
                        status="failed", error=repr(exc), elapsed_seconds=time.monotonic() - start
                    )
                    save_json(dest / "status.json", status)
                    raise
    pd.DataFrame(scores).to_csv(DEST / "scores.csv", index=False)
    pd.DataFrame(budgets).to_parquet(DEST / "budgets.parquet", index=False)
    save_json(
        DEST / "gate.json",
        dict(
            planned=45,
            attempted=45,
            passed=len(scores),
            failed=0,
            status="passed",
            performance_estimate=False,
        ),
    )


if __name__ == "__main__":
    main()

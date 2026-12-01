"""Frozen mixed-family confirmation collection; truth stays outside sequence search."""

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import observables, substitution, trees
from .config import SweepConfig
from .dense_core import identity_bands
from .grouping import identity_components, partition_scores, retention_budget
from .rng import derive_seed, spawn
from .sequence_grouping import SEARCH_FLAGS, search_components

PROTOCOL = "mixed-family-confirmation/v1"


IDENTITY_TARGETS = (0.70, 0.50, 0.35, 0.30, 0.20, 0.10)
EXPANDED_DISTANCES = (
    0.46824523963593595,
    1.1882725804475438,
    2.4323093805730442,
    3.205923144669257,
    6.444839545759205,
    25.863988199161145,
)
EXPANDED_PROTOCOL = "mixed-family-identity-expansion/v1"


def protocol(cfg):
    return EXPANDED_PROTOCOL if cfg.name == "mixed_family_identity_expansion_v1" else PROTOCOL


def namespace(cfg):
    return cfg.seed_hash + ":" + protocol(cfg)


def select_anchor(cfg, cell, replicate):
    return int(spawn(namespace(cfg) + ":anchor", cell, replicate, "sequences").integers(32))


def validate_config(cfg):
    """Reject drift in settings that this frozen collection runner holds fixed."""
    checks = {
        "n_taxa": cfg.tree_axes.n_taxa == [32],
        "beta": cfg.tree_axes.beta == [-1.9, 0.0, 10.0],
        "depth": cfg.tree_axes.mean_pw_distance
        == (
            list(EXPANDED_DISTANCES)
            if protocol(cfg) == EXPANDED_PROTOCOL
            else [1.4390722014620525, 4.348677982066173, 13.141105896211556]
        ),
        "clock": cfg.tree_axes.clock_cv == [0.3],
        "ages": cfg.tree_axes.height_model == "coalescent",
        "substitution": cfg.substitution.matrix == "WAG"
        and cfg.substitution.gamma_alpha == [1.0]
        and cfg.substitution.p_inv == [0.0]
        and cfg.substitution.seq_length == [300],
        "noise": cfg.noise.sigma0 == [0.02] and cfg.noise.sigma1 == [0.0],
        "relationship": len(cfg.relationships) == 1
        and cfg.relationships[0].name == "ou_saturating"
        and cfg.relationships[0].params["S_inf"] == [0.6]
        and cfg.relationships[0].params["k"]
        == [float(np.log(2) / h) for h in [0.1, 3.981071705534973, 100.0]],
        "simulator": cfg.runtime.simulator == "native",
        "seed_policy": cfg.runtime.seed_policy == "scientific_v1",
    }
    if not all(checks.values()):
        raise ValueError(
            "Frozen confirmation settings changed: "
            + ", ".join(key for key, passed in checks.items() if not passed)
        )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_collection(payload, cell, rep, output, root):
    cfg = SweepConfig.model_validate(payload)
    validate_config(cfg)
    output, ROOT = Path(output), Path(root)
    n_depths = len(cfg.tree_axes.mean_pw_distance)
    if not 0 <= cell < len(cfg.tree_axes.beta) * n_depths:
        raise ValueError(f"Invalid cell: {cell}")
    beta = cfg.tree_axes.beta[cell // n_depths]
    depth = cfg.tree_axes.mean_pw_distance[cell % n_depths]
    i, j = np.triu_indices(32, 1)
    budgets = []
    start = time.monotonic()
    dest = output / f"cell{cell}_rep{rep}"
    dest.mkdir()
    status = dict(cell=cell, replicate=rep, beta=beta, mean_pw_distance=depth, status="started")
    save_json(dest / "status.json", status)
    try:
        chosen_anchor = select_anchor(cfg, cell, rep)
        status["anchor_tip"] = chosen_anchor
        save_json(dest / "status.json", status)
        # IDs and ordering use their own namespace, unrelated to sequence draws.
        id_rng = spawn(namespace(cfg) + ":identifiers", cell, rep, "sequences")
        names = [f"p{x:04d}" for x in id_rng.permutation(320)]
        records, truths = [], []
        for family in range(10):
            stream = rep * 10 + family
            tree = trees.make_tree(
                32, beta, 0.3, depth, spawn(namespace(cfg), cell, stream, "topology")
            )
            labels, distances = trees.true_pairwise_distances(tree)
            seq_seed = derive_seed(namespace(cfg), cell, stream, "sequences")
            seqs = substitution.simulate_columns(
                tree,
                matrix=cfg.substitution.matrix,
                alpha=cfg.substitution.gamma_alpha[0],
                p_inv=cfg.substitution.p_inv[0],
                length=300,
                seed=seq_seed,
            )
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
        anchor = ids.index(names[chosen_anchor])
        metric = partition_scores(truth.family, groups, 0, anchor)
        target_groups = groups[[ids.index(name) for name in names[:32]]]
        retained = target_groups[i] == target_groups[j]
        baseline = identity_components(q, 32, 0.3)
        baseline_kept = baseline[i] == baseline[j]
        noise = spawn(namespace(cfg), cell, rep * 10, "structure_noise").normal(size=len(d))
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
        pd.DataFrame([dict(**common, anchor_tip=chosen_anchor, **metric)]).to_csv(
            dest / "score.csv", index=False
        )
        pd.DataFrame(budgets).to_parquet(dest / "budgets.parquet", index=False)
        status.update(
            status="passed",
            elapsed_seconds=time.monotonic() - start,
            hashes={
                p.name: digest(p) for p in dest.iterdir() if p.is_file() and p.name != "status.json"
            },
        )
        save_json(dest / "status.json", status)
        return status
    except Exception as exc:
        status.update(status="failed", error=repr(exc), elapsed_seconds=time.monotonic() - start)
        save_json(dest / "status.json", status)
        return status

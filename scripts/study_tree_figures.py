"""Replay-checked explanatory trees; fixed examples, no new experimental families."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from arcadia_plot_style import apply
from Bio import Phylo

from twilight_zone_explorer.config import load_config
from twilight_zone_explorer.rng import spawn
from twilight_zone_explorer.trees import make_tree, to_newick, true_pairwise_distances

apply()

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/study_consolidation"


def layout(tree):
    tips = tree.get_terminals()
    y = {tip: float(i) for i, tip in enumerate(tips)}
    for node in tree.get_nonterminals(order="postorder"):
        y[node] = np.mean([y[c] for c in node.clades])
    return tips, tree.depths(), y


def draw(ax, tree, xmax, present=None, *, color):
    tips, x, y = layout(tree)
    active = set(tips if present is None else [t for t in tips if t.name in present])
    for node in tree.find_clades(order="postorder"):
        if any(c in active for c in node.clades):
            active.add(node)
    for node in tree.get_nonterminals():
        ax.plot(
            [x[node], x[node]],
            [min(y[c] for c in node.clades), max(y[c] for c in node.clades)],
            color="#DBD1C3",
            lw=1,
        )
        for child in node.clades:
            ax.plot(
                [x[node], x[child]],
                [y[child], y[child]],
                color=color if child in active else "#DBD1C3",
                lw=1.3,
            )
            if child in active:
                ax.plot([x[node], x[node]], [y[node], y[child]], color=color, lw=1.1)
    ax.scatter(
        [x[t] for t in tips],
        [y[t] for t in tips],
        s=13,
        c=[color if t in active else "#DBD1C3" for t in tips],
        zorder=3,
    )
    ax.set_xlim(0, xmax)
    ax.set_ylim(-1, 32)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("Evolutionary distance (subs/site)", fontsize=9)


def main():
    DEST.mkdir(exist_ok=True)
    provenance = []
    selections = [
        (label, 8, replicate)
        for label in ["minus1p9", "minus1p5", "minus0p75", "core", "plus2", "plus10"]
        for replicate in range(3)
    ]
    selections += [("core", 0, 0), ("core", 15, 0)]
    for label, depth_index, replicate in selections:
        config = ROOT / (
            "config/dense_core.yaml" if label == "core" else f"config/dense_topology_{label}.yaml"
        )
        cfg = load_config(config)
        tree = make_tree(
            32,
            cfg.tree_axes.beta[0],
            0.3,
            cfg.tree_axes.mean_pw_distance[depth_index],
            spawn(cfg.seed_hash, depth_index, replicate, "topology"),
            "coalescent",
        )
        d = true_pairwise_distances(tree)[1][np.triu_indices(32, 1)]
        folder = ROOT / cfg.runtime.results_dir
        saved = pd.read_parquet(folder / "pairs.parquet")
        np.testing.assert_array_equal(
            d, saved[saved.parent_id == depth_index * 50 + replicate].true_distance
        )
        newick = to_newick(tree)
        suffix = (
            ("" if replicate == 0 else f"_rep{replicate}")
            if depth_index == 8
            else f"_depth{depth_index}"
        )
        path = DEST / f"example_{label}{suffix}.nwk"
        path.write_text(newick)
        parsed = Phylo.read(io.StringIO(newick), "newick")
        tips = {t.name: t for t in parsed.get_terminals()}
        independent = [
            parsed.distance(tips[f"t{i:04d}"], tips[f"t{j:04d}"])
            for i in range(32)
            for j in range(i + 1, 32)
        ]
        np.testing.assert_allclose(independent, d, rtol=1e-10, atol=1e-10)
        provenance.append(
            dict(
                source=label,
                parent_id=depth_index * 50 + replicate,
                depth_index=depth_index,
                replicate=replicate,
                mean_distance=float(d.mean()),
                tree_distance_sha256=hashlib.sha256(d.tobytes()).hexdigest(),
                config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            )
        )
    folder = ROOT / "results/mixed_family_confirmation/cell4_rep0"
    tree = Phylo.read(folder / "truth_tree_0.nwk", "newick")
    pairs = pd.read_parquet(folder / "target_pairs.parquet")
    tips = {t.name: t for t in tree.get_terminals()}
    np.testing.assert_allclose(
        [
            tree.distance(tips[f"t{p.tip_i:04d}"], tips[f"t{p.tip_j:04d}"])
            for p in pairs.itertuples()
        ],
        pairs.true_distance,
        rtol=1e-10,
        atol=1e-10,
    )
    order = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([20260915, 4, 0, 0]))
    ).permutation(32)
    selections = {n: sorted(f"t{i:04d}" for i in order[:n]) for n in [8, 16, 24, 32]}
    (DEST / "tree_examples.json").write_text(
        json.dumps(
            dict(
                status="passed",
                dense=provenance,
                sampling=dict(
                    cell=4,
                    replicate=0,
                    draw=0,
                    selected_tips=selections,
                    source_sha256=hashlib.sha256(
                        (folder / "truth_tree_0.nwk").read_bytes()
                    ).hexdigest(),
                ),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )
    print("Verified twenty dense tree replays and the saved nested sampling tree.")


if __name__ == "__main__":
    main()

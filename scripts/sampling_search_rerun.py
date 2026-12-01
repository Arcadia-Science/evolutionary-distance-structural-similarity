"""Matched full searches versus fixed-link thinning, with unchanged-input controls."""

import json
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version

import numpy as np
import pandas as pd
from matched_removal import ROOT, SOURCE, digest, traversal

from twilight_zone_explorer.grouping_paths import BASE, NESTED, design_counts
from twilight_zone_explorer.sequence_grouping import SEARCH_FLAGS, search_components

DEST = BASE / "sampling_search_rerun"


def run(cell, rep, size):
    folder = SOURCE / f"cell{cell}_rep{rep}"
    dest = DEST / f"cell{cell}_rep{rep}_n{size}"
    dest.mkdir()
    status = dict(cell=cell, replicate=rep, size=size, status="running")
    start = time.monotonic()
    try:
        prior = json.loads((folder / "status.json").read_text())
        for name, expected in prior["hashes"].items():
            assert digest(folder / name) == expected
        truth = pd.read_csv(folder / "truth.csv")
        target = truth[truth.family == 0].sort_values("tip").index.to_numpy()
        order = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([20260915, cell, rep, 0]))
        ).permutation(32)
        present = np.zeros(32, dtype=bool)
        present[order[:size]] = True
        keep = np.ones(len(truth), dtype=bool)
        keep[target[~present]] = False
        ids = truth.loc[keep, "id"].tolist()
        blocks = (folder / "input.fasta").read_text().split(">")[1:]
        assert [b.splitlines()[0] for b in blocks] == truth.id.tolist()
        fasta = dest / "input.fasta"
        fasta.write_text("".join(">" + b for b, k in zip(blocks, keep, strict=True) if k))
        if size == 32:
            assert fasta.read_bytes() == (folder / "input.fasta").read_bytes()
        old_lines = [
            line
            for line in (folder / "hits.tsv").read_text().splitlines()
            if all(x in set(ids) for x in line.split("\t")[:2])
        ]
        fixed, old_edges = search_components(ids, "\n".join(old_lines))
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
            with (dest / "search.log").open("w") as log:
                result = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, timeout=120, check=False
                )
            status["exit_code"] = result.returncode
            result.check_returncode()
        rerun, new_edges = search_components(ids, hits.read_text())
        for groups, edges in [(fixed, old_edges), (rerun, new_edges)]:
            independent = traversal(len(ids), edges)
            np.testing.assert_array_equal(
                groups[:, None] == groups, independent[:, None] == independent
            )
        lookup = {name: i for i, name in enumerate(ids)}
        tips = {
            int(row.tip): lookup[row.id] for row in truth[keep & (truth.family == 0)].itertuples()
        }
        pairs = pd.read_parquet(folder / "target_pairs.parquet")
        sampled = pairs.tip_i.isin(tips) & pairs.tip_j.isin(tips)
        assert sampled.sum() == size * (size - 1) // 2
        masks = []
        for groups in [fixed, rerun]:
            masks.append(
                np.array(
                    [
                        a in tips and b in tips and groups[tips[a]] == groups[tips[b]]
                        for a, b in zip(pairs.tip_i, pairs.tip_j, strict=True)
                    ]
                )
            )
        before, after = masks
        u, v = np.triu_indices(len(ids), 1)
        same_old, same_new = fixed[u] == fixed[v], rerun[u] == rerun[v]
        old_set, new_set = set(old_edges), set(new_edges)
        scores = dict(
            cell=cell,
            replicate=rep,
            size=size,
            target_pairs=int(sampled.sum()),
            edges_gained=len(new_set - old_set),
            edges_lost=len(old_set - new_set),
            target_gained=int((after & ~before).sum()),
            target_lost=int((before & ~after).sum()),
            collection_pairs_changed=int((same_new != same_old).sum()),
        )
        budgets = []
        for h in [0.1, 3.981071705534973, 100.0]:
            response = 0.6 * (1 - np.exp(-np.log(2) * pairs.true_distance.to_numpy() / h))
            square = (response - response.mean()) ** 2
            delta = (square[after].sum() - square[before].sum()) / 496
            direct = (square[after & ~before].sum() - square[before & ~after].sum()) / 496
            np.testing.assert_allclose(delta, direct, rtol=1e-12, atol=1e-16)
            budgets.append(
                dict(
                    cell=cell,
                    replicate=rep,
                    size=size,
                    half_distance=h,
                    V_fixed=square[before].sum() / 496,
                    V_rerun=square[after].sum() / 496,
                    V_change=delta,
                )
            )
        pd.DataFrame([scores]).to_csv(dest / "score.csv", index=False)
        pd.DataFrame(budgets).to_csv(dest / "budgets.csv", index=False)
        status.update(
            status="passed",
            elapsed_seconds=time.monotonic() - start,
            hashes={p.name: digest(p) for p in dest.iterdir() if p.is_file()},
        )
    except Exception as exc:
        status.update(status="failed", error=repr(exc), elapsed_seconds=time.monotonic() - start)
        raise
    finally:
        (dest / "status.json").write_text(json.dumps(status, indent=2))
    return scores, budgets


def validate_selected_audit():
    """Require the audit belonging to the same dataset as the search inputs."""
    audit_path = NESTED / "audit.json"
    audit = json.loads(audit_path.read_text())
    if audit.get("status") != "passed":
        raise ValueError(f"Selected nested-sampling audit did not pass: {audit_path}")


def main():
    cells, replicates, _ = design_counts()
    checked_replicates = min(5, replicates)
    planned = cells * checked_replicates * 2
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/install_external_tools.py"), "--check"], check=True
    )
    validate_selected_audit()
    DEST.mkdir(exist_ok=False)
    files = [
        ROOT / "scripts/sampling_search_rerun.py",
        ROOT / "scripts/matched_removal.py",
        ROOT / "src/twilight_zone_explorer/sequence_grouping.py",
        ROOT / "docs/focal-family-grouping.md",
        ROOT / "external-tools.lock.json",
        SOURCE / "manifest.json",
        SOURCE / "audit.json",
        BASE / "nested_sampling/manifest.json",
    ]
    (DEST / "manifest.json").write_text(
        json.dumps(
            dict(
                protocol="sampling-search-rerun/v1",
                searches=planned,
                sizes=[8, 32],
                replicates=list(range(checked_replicates)),
                draw=0,
                platform=platform.platform(),
                python=platform.python_version(),
                packages={p: version(p) for p in ["numpy", "scipy", "pandas", "pyarrow"]},
                binary_sha256=digest(ROOT / ".tools/mmseqs/bin/mmseqs"),
                flags=SEARCH_FLAGS,
                sources={str(p.relative_to(ROOT)): digest(p) for p in files},
            ),
            indent=2,
        )
    )
    scores, budgets = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [
            pool.submit(run, c, r, n)
            for r in range(checked_replicates)
            for c in range(cells)
            for n in [8, 32]
        ]
        for future in as_completed(futures):
            score, budget = future.result()
            scores.append(score)
            budgets.extend(budget)
            (DEST / "progress.json").write_text(
                json.dumps(dict(completed=len(scores), planned=planned))
            )
            if len(scores) % 9 == 0:
                print(f"{len(scores)}/{planned} searches complete", flush=True)
    frame = pd.DataFrame(scores).sort_values(["cell", "replicate", "size"])
    frame.to_csv(DEST / "scores.csv", index=False)
    pd.DataFrame(budgets).to_csv(DEST / "budgets.csv", index=False)
    frame.groupby(["cell", "size"]).sum(numeric_only=True).drop(
        columns="replicate"
    ).reset_index().to_csv(DEST / "summary.csv", index=False)
    (DEST / "audit.json").write_text(
        json.dumps(
            dict(
                status="passed",
                searches=planned,
                replay_changes=int(
                    frame.loc[frame["size"] == 32, "collection_pairs_changed"].sum()
                ),
                hashes={p.name: digest(p) for p in DEST.iterdir() if p.is_file()},
            ),
            indent=2,
        )
    )
    print(frame.groupby("size").sum(numeric_only=True).to_string())


if __name__ == "__main__":
    main()

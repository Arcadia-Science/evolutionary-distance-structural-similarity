"""Controlled tree generation (spec §6.1).

Three axes must be independently controllable: shape (beta), depth (subs/site), and
among-lineage rate variation (clock CV). Built in stages: beta-splitting topology ->
ultrametric node ages -> per-branch rate multipliers -> rescale.

Two design points that are corrections rather than choices:

* **Node ages come from a spectrum model, not ``Uniform(0, parent_age)``.** Drawing each
  child's age uniformly below its parent makes age decay like ``2^-k`` down a lineage, so
  a comb collapses ~85% of its pairs to ~zero distance (deepest edges ~1e-19 at n = 64)
  and, after any root-to-tip rescale, mean pairwise distance varies ~10x across beta --
  which confounds axis A with axis B and makes "combs stay habitable deeper" pass for a
  trivial reason. Instead ``n-1`` ages are drawn from a coalescent or uniform spectrum and
  assigned by descendant-clade-size rank, which is a valid linear extension of the
  ancestry order (a parent's clade strictly contains its child's, so it must be older).

* **Rescaling targets mean pairwise distance, not root-to-tip.** Mean pairwise distance is
  the quantity that actually matters (it is the mediating variable), and holding *it*
  fixed is what lets beta act purely on the distribution's shape.

The tree is a small struct of numpy arrays rather than a dendropy object: the patristic
matrix then falls out of a vectorised pass, and dendropy stays out of the hot loop (it is
used for Newick I/O and as a test oracle). Nodes are ordered parent-before-child, so
simulation is a single forward sweep.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import gammaln

from .config import BETA_CATERPILLAR_EPS


@dataclass(frozen=True)
class Tree:
    """A rooted binary tree with branch lengths, as parent-indexed numpy arrays.

    ``parent[0] == -1`` (the root) and ``parent[v] < v`` for every other node, so any
    root-to-tip computation is one forward pass.

    ``age`` holds the *pre-clock ultrametric* node ages. They are kept after the relaxed
    clock has broken ultrametricity because clade blocking needs a height that is still
    topologically meaningful and comparable across beta.
    """

    parent: np.ndarray
    edge_length: np.ndarray
    age: np.ndarray
    clade_size: np.ndarray
    leaf_indices: np.ndarray
    labels: tuple[str, ...]

    @property
    def n_taxa(self) -> int:
        return int(self.leaf_indices.size)

    @property
    def n_nodes(self) -> int:
        return int(self.parent.size)


def beta_split_sizes(n: int, beta: float, rng: np.random.Generator) -> tuple[int, int]:
    """Draw a split ``(i, n-i)`` of ``n`` leaves under Aldous' beta-splitting model.

    ``b_n(i) ~ Gamma(i+beta+1) Gamma(n-i+beta+1) / (Gamma(i+1) Gamma(n-i+1))``.
    beta = 0 -> Yule; beta = -1.5 -> PDA/uniform; beta -> inf -> balanced;
    beta -> -2 -> caterpillar.

    ``beta = -2`` is handled analytically. At exactly -2 the weight expression involves
    ``gammaln(0) = +inf`` at both ``i = 1`` and ``i = n-1``, so ``logw - logw.max()`` is
    ``inf - inf`` and every weight comes out NaN -- which surfaces as
    ``ValueError: Probabilities contain NaN`` from ``rng.choice``. The limit is the
    caterpillar split, so take it directly.
    """
    if n < 2:
        raise ValueError(f"cannot split {n} leaves")
    if n == 2:
        return 1, 1
    if beta <= -2.0 + BETA_CATERPILLAR_EPS:
        return (1, n - 1) if rng.random() < 0.5 else (n - 1, 1)

    i = np.arange(1, n)
    logw = (
        gammaln(i + beta + 1.0)
        + gammaln(n - i + beta + 1.0)
        - gammaln(i + 1.0)
        - gammaln(n - i + 1.0)
    )
    logw -= logw.max()
    w = np.exp(logw)
    w /= w.sum()
    left = int(rng.choice(i, p=w))
    return left, n - left


def build_topology(n: int, beta: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Build a rooted binary cladogram. Returns ``(parent, clade_size)``.

    Iterative rather than recursive: a caterpillar at n = 1024 would otherwise blow the
    Python recursion limit. Children are appended as their parent is expanded, so
    ``parent[v] < v`` holds by construction.
    """
    parent = [-1]
    size = [n]
    stack = [0]
    while stack:
        v = stack.pop()
        if size[v] == 1:
            continue
        a, b = beta_split_sizes(size[v], beta, rng)
        for s in (a, b):
            parent.append(v)
            size.append(s)
            stack.append(len(parent) - 1)
    return np.asarray(parent, dtype=np.int64), np.asarray(size, dtype=np.int64)


def _spectrum_ages(n: int, model: str, rng: np.random.Generator) -> np.ndarray:
    """``n-1`` internal node ages, ascending, from a shape-independent spectrum."""
    if model == "coalescent":
        k = np.arange(n, 1, -1)  # n, n-1, ..., 2
        waits = rng.exponential(1.0 / (k * (k - 1) / 2.0))
        return np.cumsum(waits)
    if model == "uniform":
        return np.sort(rng.random(n - 1))
    raise ValueError(f"unknown height model {model!r}")


def assign_node_ages(
    parent: np.ndarray,
    clade_size: np.ndarray,
    rng: np.random.Generator,
    model: str = "coalescent",
) -> tuple[np.ndarray, np.ndarray]:
    """Assign ultrametric ages and derive edge lengths. Returns ``(age, edge_length)``.

    Leaves are pinned to age 0 (applying a "draw below the parent" rule to a leaf would
    break ultrametricity, an ambiguity in the spec's wording).
    """
    n = int(clade_size[0])
    internal = np.flatnonzero(clade_size > 1)
    ages = _spectrum_ages(n, model, rng)

    # Sort internal nodes by clade size; a parent's clade strictly contains its child's,
    # so size order is a valid linear extension of the ancestry partial order. Ties are
    # between nodes that cannot be ancestor and descendant, so their order is free.
    rank = np.argsort(np.argsort(clade_size[internal], kind="stable"), kind="stable")

    age = np.zeros(parent.size, dtype=float)
    age[internal] = ages[rank]

    edge_length = np.zeros(parent.size, dtype=float)
    edge_length[1:] = age[parent[1:]] - age[1:]
    np.clip(edge_length, 0.0, None, out=edge_length)
    return age, edge_length


def apply_relaxed_clock(
    edge_length: np.ndarray, clock_cv: float, rng: np.random.Generator
) -> np.ndarray:
    """Multiply each edge by an independent lognormal rate multiplier of mean 1.

    ``sigma^2 = ln(1 + cv^2)``, ``mu = -sigma^2/2`` gives ``E[multiplier] = 1`` exactly, so
    the clock adds spread without shifting the mean.
    """
    if clock_cv <= 0.0:
        return edge_length.copy()
    sigma2 = np.log(1.0 + clock_cv**2)
    out = edge_length.copy()
    out[1:] *= rng.lognormal(-sigma2 / 2.0, np.sqrt(sigma2), out.size - 1)
    return out


def true_pairwise_distances(tree: Tree) -> tuple[tuple[str, ...], np.ndarray]:
    """Return ``(labels, D)`` with ``D[i,j]`` the patristic distance in subs/site.

    ``D[i,j] = depth_i + depth_j - 2 * depth_mrca``. Common ancestors of a pair are nested
    along the root path, and all edges are non-negative, so the MRCA is simply the common
    ancestor at maximum root-distance -- which lets the whole matrix be built by one sweep
    over nodes rather than a per-pair tree walk.
    """
    depth = np.zeros(tree.n_nodes, dtype=float)
    for v in range(1, tree.n_nodes):
        depth[v] = depth[tree.parent[v]] + tree.edge_length[v]

    leaf_pos = {int(v): i for i, v in enumerate(tree.leaf_indices)}
    n = tree.n_taxa
    # descendant-leaf incidence, built leaf-upward
    desc = np.zeros((tree.n_nodes, n), dtype=bool)
    for v, i in leaf_pos.items():
        desc[v, i] = True
    for v in range(tree.n_nodes - 1, 0, -1):
        desc[tree.parent[v]] |= desc[v]

    mrca_depth = np.zeros((n, n), dtype=float)
    for v in range(tree.n_nodes):
        d = desc[v]
        if d.sum() > 1:
            block = np.ix_(d, d)
            # NB: mrca_depth[block] is a fancy-indexed *copy*, so this must be an
            # assignment -- np.maximum(..., out=mrca_depth[block]) writes to a temporary.
            mrca_depth[block] = np.maximum(mrca_depth[block], depth[v])

    leaf_depth = depth[tree.leaf_indices]
    D = leaf_depth[:, None] + leaf_depth[None, :] - 2.0 * mrca_depth
    np.fill_diagonal(D, 0.0)
    np.clip(D, 0.0, None, out=D)
    D = (D + D.T) / 2.0
    return tree.labels, D


def mean_pairwise_distance(tree: Tree) -> float:
    _, D = true_pairwise_distances(tree)
    iu = np.triu_indices(tree.n_taxa, 1)
    return float(D[iu].mean())


def rescale_to_mean_pairwise(tree: Tree, target_mpd: float) -> Tree:
    """Scale all edges so the mean pairwise distance equals ``target_mpd``.

    A single global factor, so it leaves the relaxed clock's CV untouched -- but it must
    therefore be applied last.
    """
    current = mean_pairwise_distance(tree)
    if current <= 0.0:
        raise ValueError("degenerate tree: mean pairwise distance is zero")
    factor = target_mpd / current
    return Tree(
        parent=tree.parent,
        edge_length=tree.edge_length * factor,
        age=tree.age,
        clade_size=tree.clade_size,
        leaf_indices=tree.leaf_indices,
        labels=tree.labels,
    )


def make_tree(
    n: int,
    beta: float,
    clock_cv: float,
    mean_pw_distance: float,
    rng: np.random.Generator,
    height_model: str = "coalescent",
) -> Tree:
    """Build one tree. Pure with respect to ``rng``."""
    parent, clade_size = build_topology(n, beta, rng)
    age, edge_length = assign_node_ages(parent, clade_size, rng, height_model)
    edge_length = apply_relaxed_clock(edge_length, clock_cv, rng)
    leaf_indices = np.flatnonzero(clade_size == 1)
    labels = tuple(f"t{i:04d}" for i in range(leaf_indices.size))
    tree = Tree(parent, edge_length, age, clade_size, leaf_indices, labels)
    return rescale_to_mean_pairwise(tree, mean_pw_distance)


@lru_cache(maxsize=256)
def _balanced_colless_sackin(n: int) -> tuple[int, int]:
    """Colless and Sackin of the maximally balanced tree on ``n`` leaves.

    The maximally balanced tree attains the minimum of both indices, so this gives the
    exact lower end of the normalisation range. dendropy's own normalisation is not used:
    its ``normalize`` semantics shifted between major versions, so a version bump would
    silently change the numbers.
    """
    if n == 1:
        return 0, 0
    a, b = (n + 1) // 2, n // 2
    ca, sa = _balanced_colless_sackin(a)
    cb, sb = _balanced_colless_sackin(b)
    return ca + cb + abs(a - b), sa + sb + n


def imbalance_indices(tree: Tree) -> dict[str, float]:
    """Colless, Sackin and total cophenetic indices, raw and normalised to [0, 1]."""
    n = tree.n_taxa
    size = tree.clade_size
    internal = np.flatnonzero(size > 1)

    children: dict[int, list[int]] = {}
    for v in range(1, tree.n_nodes):
        children.setdefault(int(tree.parent[v]), []).append(v)

    colless = 0
    for v in internal:
        kids = children[int(v)]
        colless += abs(int(size[kids[0]]) - int(size[kids[1]]))

    node_depth = np.zeros(tree.n_nodes, dtype=np.int64)
    for v in range(1, tree.n_nodes):
        node_depth[v] = node_depth[tree.parent[v]] + 1
    sackin = int(node_depth[tree.leaf_indices].sum())

    # Total cophenetic index: sum over leaf pairs of their MRCA's node depth.
    tci = 0
    for v in internal:
        kids = children[int(v)]
        tci += int(size[kids[0]]) * int(size[kids[1]]) * int(node_depth[v])

    c_min, s_min = _balanced_colless_sackin(n)
    c_max = (n - 1) * (n - 2) // 2
    s_max = n * (n + 1) // 2 - 1
    tci_max = n * (n - 1) * (n - 2) // 6  # caterpillar

    def norm(x, lo, hi):
        return float((x - lo) / (hi - lo)) if hi > lo else 0.0

    return {
        "colless": float(colless),
        "sackin": float(sackin),
        "total_cophenetic": float(tci),
        "colless_norm": norm(colless, c_min, c_max),
        "sackin_norm": norm(sackin, s_min, s_max),
        "total_cophenetic_norm": norm(tci, 0, tci_max),
    }


def clade_blocks(tree: Tree, target_blocks: int) -> tuple[np.ndarray, int]:
    """Partition tips into correlated clade blocks. Returns ``(block_of_leaf, n_blocks)``.

    Targets a *block count* rather than a fixed height fraction. Cutting at
    ``0.5 * root_age`` yields only ~3 blocks (2.66 for a comb, 3.95 for a balanced tree at
    n = 64), so a 500-replicate bootstrap would be resampling a 10-point discrete
    distribution and the percentile CIs would be granular noise.

    The cut is made on the *pre-clock ultrametric* ages: after the relaxed clock the tree
    is no longer ultrametric, so "height" would be ambiguous and not comparable across beta.
    """
    age = tree.age
    root_age = float(age[0])
    candidates = np.unique(age[tree.clade_size > 1])

    def count_at(h: float) -> int:
        if h >= root_age:
            return 1
        crossing = (age[1:] <= h) & (age[tree.parent[1:]] > h)
        return int(crossing.sum())

    best_h, best_count = root_age, 1
    for h in np.sort(candidates)[::-1]:
        # cut just below this node's age so the node itself is severed from its parent
        h_cut = float(np.nextafter(h, -np.inf))
        cnt = count_at(h_cut)
        if abs(cnt - target_blocks) < abs(best_count - target_blocks):
            best_h, best_count = h_cut, cnt
        if cnt >= target_blocks:
            break

    # label each leaf by the severed subtree it falls in
    block_root = np.full(tree.n_nodes, -1, dtype=np.int64)
    for v in range(tree.n_nodes):
        if v == 0 or age[tree.parent[v]] > best_h >= age[v]:
            block_root[v] = v
        else:
            block_root[v] = block_root[tree.parent[v]]
    roots = np.unique(block_root[tree.leaf_indices])
    remap = {int(r): i for i, r in enumerate(roots)}
    block_of_leaf = np.asarray(
        [remap[int(block_root[v])] for v in tree.leaf_indices], dtype=np.int64
    )
    return block_of_leaf, len(roots)


def to_newick(tree: Tree) -> str:
    """Newick string with ``%.12g`` branch lengths, so the text is byte-stable."""
    children: dict[int, list[int]] = {}
    for v in range(1, tree.n_nodes):
        children.setdefault(int(tree.parent[v]), []).append(v)
    label_of = {int(v): tree.labels[i] for i, v in enumerate(tree.leaf_indices)}

    def render(v: int) -> str:
        if v in label_of:
            return f"{label_of[v]}:{tree.edge_length[v]:.12g}"
        inner = ",".join(render(c) for c in children[v])
        return f"({inner})" if v == 0 else f"({inner}):{tree.edge_length[v]:.12g}"

    return render(0) + ";"

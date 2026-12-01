import numpy as np
import pytest

from twilight_zone_explorer import trees as T


def test_beta_minus_two_does_not_crash(rng):
    """At beta = -2 the Aldous weights involve gammaln(0) = inf at both ends, so the
    naive expression yields NaN and rng.choice raises. The caterpillar limit is taken
    analytically instead -- and beta = -2.0 is the first value in the spec's own grid."""
    for _ in range(20):
        a, b = T.beta_split_sizes(64, -2.0, rng)
        assert {a, b} == {1, 63}


def test_split_sizes_valid(rng):
    for beta in (-2.0, -1.9, -1.5, 0.0, 1.0, 10.0):
        for n in (2, 3, 8, 64):
            a, b = T.beta_split_sizes(n, beta, rng)
            assert a >= 1 and b >= 1 and a + b == n


def test_exact_index_bounds():
    c_min, s_min = T._balanced_colless_sackin(64)
    assert (c_min, s_min) == (0, 384), "n = 2^6 is perfectly balanceable"
    assert (64 - 1) * (64 - 2) // 2 == 1953
    assert 64 * 65 // 2 - 1 == 2079


def test_parent_before_child(rng):
    parent, size = T.build_topology(64, 0.0, rng)
    assert parent[0] == -1
    assert np.all(parent[1:] < np.arange(1, parent.size)), "single forward pass requires this"
    assert int((size == 1).sum()) == 64


def test_imbalance_monotone_in_beta(rng):
    means = []
    for beta in (10.0, 1.0, 0.0, -1.5, -1.9):
        vals = [
            T.imbalance_indices(T.make_tree(64, beta, 0.0, 1.0, rng))["colless_norm"]
            for _ in range(40)
        ]
        means.append(np.mean(vals))
    assert all(a < b for a, b in zip(means, means[1:], strict=False)), f"not monotone: {means}"


def test_yule_sackin_matches_the_correct_expectation(rng):
    """The Yule expectation is 2n(H_n - 1), about 479 at n = 64 -- NOT n*ln(n), which is
    266 and off by a factor of 1.8."""
    n = 64
    obs = np.mean(
        [T.imbalance_indices(T.make_tree(n, 0.0, 0.0, 1.0, rng))["sackin"] for _ in range(400)]
    )
    expected = 2 * n * (sum(1.0 / k for k in range(1, n + 1)) - 1.0)
    assert abs(obs / expected - 1.0) < 0.05, f"observed {obs:.1f} vs expected {expected:.1f}"
    assert abs(obs / (n * np.log(n)) - 1.0) > 0.5, "n*ln(n) must NOT be the reference"


def test_ultrametric_before_the_clock(rng):
    parent, size = T.build_topology(32, 0.0, rng)
    age, edge = T.assign_node_ages(parent, size, rng)
    assert np.all(age[size == 1] == 0.0), "leaves are pinned to age zero"
    assert np.all(edge[1:] >= 0.0)
    tree = T.Tree(
        parent, edge, age, size, np.flatnonzero(size == 1), tuple(f"t{i}" for i in range(32))
    )
    depth = np.zeros(tree.n_nodes)
    for v in range(1, tree.n_nodes):
        depth[v] = depth[parent[v]] + edge[v]
    rtt = depth[tree.leaf_indices]
    assert np.allclose(rtt, rtt[0]), "pre-clock tree must be ultrametric"


def test_relaxed_clock_has_unit_mean_and_target_cv(rng):
    edge = np.ones(20001)
    for cv in (0.3, 1.0):
        out = T.apply_relaxed_clock(edge, cv, rng)[1:]
        assert abs(out.mean() - 1.0) < 0.05
        assert abs(out.std() / out.mean() - cv) < 0.05


def test_rescale_hits_the_target_exactly(rng):
    for beta in (-1.9, 0.0, 10.0):
        for target in (0.1, 2.5, 20.0):
            t = T.make_tree(32, beta, 0.3, target, rng)
            assert np.isclose(T.mean_pairwise_distance(t), target, rtol=1e-12)


def test_beta_varies_distribution_shape_at_matched_mean(rng):
    """The scientific content of axis disentanglement.

    Holding the mean fixed is a property of the rescale (asserted above); what matters is
    that beta still acts, through the *shape* of the distance distribution. If it did not,
    the imbalance axis would be inert and the M1 acceptance test meaningless.
    """
    cvs = {}
    for beta in (10.0, 0.0, -1.9):
        vals = []
        for _ in range(25):
            t = T.make_tree(64, beta, 0.3, 2.5, rng)
            _, D = T.true_pairwise_distances(t)
            d = D[np.triu_indices(64, 1)]
            vals.append(d.std() / d.mean())
        cvs[beta] = float(np.mean(vals))
    assert cvs[-1.9] > cvs[0.0] > cvs[10.0], f"beta must spread the distances: {cvs}"
    assert cvs[-1.9] > 2 * cvs[10.0], f"the effect should be large, got {cvs}"


def test_patristic_is_a_tree_metric(rng):
    import itertools

    t = T.make_tree(7, 0.0, 0.4, 1.0, rng)
    _, D = T.true_pairwise_distances(t)
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0.0)
    n = D.shape[0]
    for i, j, k in itertools.product(range(n), repeat=3):
        assert D[i, j] <= D[i, k] + D[k, j] + 1e-9
    for quartet in itertools.combinations(range(n), 4):
        i, j, k, m = quartet
        sums = sorted([D[i, j] + D[k, m], D[i, k] + D[j, m], D[i, m] + D[j, k]])
        assert abs(sums[1] - sums[2]) < 1e-9, "four-point condition"


def test_patristic_matches_dendropy(rng):
    """dendropy as an oracle only -- it is deliberately kept out of the hot loop."""
    import dendropy

    t = T.make_tree(8, 0.0, 0.4, 1.0, rng)
    labels, D = T.true_pairwise_distances(t)
    dt = dendropy.Tree.get(data=T.to_newick(t), schema="newick", rooting="force-rooted")
    pdm = dt.phylogenetic_distance_matrix()
    taxa = {tx.label.replace(" ", "_"): tx for tx in dt.taxon_namespace}
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            if i < j:
                assert np.isclose(pdm.patristic_distance(taxa[a], taxa[b]), D[i, j], rtol=1e-9)


def test_clade_blocks_hits_its_target(rng):
    """A fixed 0.5-height cut yields ~3 blocks, which makes a 500-draw bootstrap resample
    a 10-point discrete distribution. Targeting a count instead is the fix."""
    for beta in (10.0, 0.0, -1.9):
        counts = [T.clade_blocks(T.make_tree(64, beta, 0.3, 1.0, rng), 16)[1] for _ in range(25)]
        assert min(counts) >= 10, f"beta={beta} gave too few blocks: {min(counts)}"
        assert max(counts) <= 24, f"beta={beta} overshot: {max(counts)}"


def test_clade_blocks_partition_covers_every_tip(rng):
    t = T.make_tree(32, 0.0, 0.3, 1.0, rng)
    blocks, n_blocks = T.clade_blocks(t, 8)
    assert blocks.size == 32
    assert set(np.unique(blocks)) == set(range(n_blocks))


def test_newick_round_trips_through_dendropy(rng):
    import dendropy

    t = T.make_tree(16, -1.5, 0.3, 1.0, rng)
    dt = dendropy.Tree.get(data=T.to_newick(t), schema="newick")
    assert len(dt.leaf_nodes()) == 16


def test_make_tree_is_deterministic_given_a_seed():
    a = T.make_tree(32, 0.0, 0.3, 2.5, np.random.default_rng(7))
    b = T.make_tree(32, 0.0, 0.3, 2.5, np.random.default_rng(7))
    assert np.allclose(a.edge_length, b.edge_length)
    assert np.array_equal(a.parent, b.parent)


def test_degenerate_tree_rescale_raises(rng):
    parent, size = T.build_topology(4, 0.0, rng)
    zero = np.zeros(parent.size)
    t = T.Tree(parent, zero, zero, size, np.flatnonzero(size == 1), ("a", "b", "c", "d"))
    with pytest.raises(ValueError, match="degenerate"):
        T.rescale_to_mean_pairwise(t, 1.0)

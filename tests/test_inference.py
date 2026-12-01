import numpy as np

from twilight_zone_explorer import inference as I
from twilight_zone_explorer.relationships import FORMS

from .conftest import MATRIX


def test_recovers_theta_from_noiseless_data():
    x = np.linspace(0.01, 8.0, 500)
    for form, theta in (
        ("linear", {"s": 0.1}),
        ("ou_saturating", {"S_inf": 0.6, "k": 1.0}),
        ("sigmoid", {"S_inf": 0.6, "r": 3.0, "d0": 3.0}),
    ):
        S = FORMS[form](x, **theta)
        fit, sse, ok = I._fit_one(form, x, S)
        assert ok and sse < 1e-12
        for k, v in theta.items():
            assert abs(fit[k] - v) / v < 1e-4, f"{form}.{k}"


def test_aic_uses_a_consistent_constant_and_counts_sigma():
    assert I.aic_gaussian(2.0, 100, 2) - I.aic_gaussian(2.0, 100, 1) == 2.0
    assert np.isinf(I.aic_gaussian(0.0, 100, 1))
    assert np.isinf(I.aic_gaussian(np.inf, 100, 1))


def test_lower_sse_gives_lower_aic():
    assert I.aic_gaussian(1.0, 500, 2) < I.aic_gaussian(2.0, 500, 2)


def test_all_forms_share_one_n():
    """The rule that keeps power_shape_discrim from reading out saturation instead of
    shape: AIC scales with n, so a form fit on a different pair count is incomparable."""
    q = np.linspace(0.07, 0.99, 400)
    H, d_hat, sat, ceiling = I.h_space_predictors(
        q, matrix=MATRIX, alpha=1.0, p_inv=0.0, h_max_epsilon=1e-3
    )
    assert np.all(np.isfinite(d_hat)), "the H clamp must keep every converted distance finite"
    S = FORMS["ou_saturating"](d_hat, S_inf=0.6, k=1.0)
    fits = I.fit_all_forms(H, d_hat, S, ["ou_saturating", "chothia_lesk", "linear", "sigmoid"])
    assert len({f["n_pairs_used"] for f in fits.values()}) == 1
    assert all(f["n_pairs_used"] == 400 for f in fits.values())


def test_h_clamp_sets_a_finite_ceiling():
    q = np.array([0.001, 0.03, 0.5])
    _, d_hat, sat, ceiling = I.h_space_predictors(
        q, matrix=MATRIX, alpha=1.0, p_inv=0.0, h_max_epsilon=1e-3
    )
    assert np.isfinite(ceiling) and ceiling > 10.0
    assert sat[:2].all() and not sat[2]
    assert np.allclose(d_hat[:2], ceiling)


def test_ceiling_depends_on_epsilon():
    """The ceiling is a modelling choice, not a constant: d-hat diverges as q -> q_floor."""
    ceilings = [
        I.h_space_predictors(np.array([0.5]), matrix=MATRIX, alpha=1.0, p_inv=0.0, h_max_epsilon=e)[
            3
        ]
        for e in (1e-2, 1e-3, 1e-4)
    ]
    assert ceilings[0] < ceilings[1] < ceilings[2]


def test_aic_picks_the_generating_form(rng):
    q = np.linspace(0.99, 0.07, 800)
    H, d_hat, _, _ = I.h_space_predictors(
        q, matrix=MATRIX, alpha=1.0, p_inv=0.0, h_max_epsilon=1e-3
    )
    S = np.clip(
        FORMS["ou_saturating"](d_hat, S_inf=0.6, k=1.0) + rng.normal(0, 0.02, d_hat.size), 0, 1
    )
    fits = I.fit_all_forms(H, d_hat, S, ["ou_saturating", "linear"])
    assert fits["ou_saturating"]["aic"] < fits["linear"]["aic"]


def test_exact_fit_scores_best_not_worst():
    """An sse of exactly zero is the best attainable fit; only a non-finite sse is a
    failure. Conflating the two would make a perfect fit lose every model comparison."""
    assert I.aic_gaussian(0.0, 100, 2) == -np.inf
    assert I.aic_gaussian(np.nan, 100, 2) == np.inf


def test_ess_is_clipped_and_flags_degeneracy():
    n = 2016
    ess, raw, degen = I.effective_sample_size(n, 1e-4, 4e-4)
    assert np.isclose(ess, 504.0) and not degen

    ess, raw, degen = I.effective_sample_size(n, 4e-4, 1e-4)
    assert ess == n and raw > n and degen, "ess must never exceed the pair count"

    for bad in ((1e-4, 0.0), (0.0, 1e-4), (np.nan, 1e-4), (1e-4, np.nan)):
        ess, raw, degen = I.effective_sample_size(n, *bad)
        assert np.isnan(ess) and degen


def test_block_bootstrap_is_wider_than_naive(rng):
    """Non-independence must bite: pairs sharing history are not independent facts."""
    from twilight_zone_explorer import observables as O
    from twilight_zone_explorer import substitution as sub
    from twilight_zone_explorer import trees as T

    tree = T.make_tree(32, 0.0, 0.3, 2.0, rng)
    labels, D = T.true_pairwise_distances(tree)
    seqs = sub.simulate_columns(tree, matrix=MATRIX, alpha=1.0, p_inv=0.0, length=300, seed=11)
    q = O.pairwise_identity(seqs, labels)
    iu = np.triu_indices(32, 1)
    H, d_hat, _, _ = I.h_space_predictors(
        q[iu], matrix=MATRIX, alpha=1.0, p_inv=0.0, h_max_epsilon=1e-3
    )
    S = np.clip(
        FORMS["ou_saturating"](D[iu], S_inf=0.6, k=1.0) + rng.normal(0, 0.03, d_hat.size), 0, 1
    )
    fit, _, _ = I._fit_one("ou_saturating", d_hat, S)
    res = I.block_bootstrap_ci(
        tree,
        H,
        d_hat,
        S,
        iu[0],
        iu[1],
        "ou_saturating",
        B=120,
        target_blocks=8,
        ci_level=0.95,
        rng=rng,
        theta_hat=fit,
    )
    assert res["n_blocks"] >= 5
    assert (
        res["ci_width_block"] > res["ci_width_naive"]
    ), f"block {res['ci_width_block']:.4f} vs naive {res['ci_width_naive']:.4f}"
    assert 1.0 <= res["ess_pairs"] <= d_hat.size


def test_both_bootstrap_schemes_work_and_index_is_granular(rng):
    """The ``index`` scheme must actually do something -- a silently ignored config knob is
    worse than no knob. It should also be visibly coarser than Dirichlet weighting, which
    is the reason Dirichlet is the default.
    """
    from twilight_zone_explorer import observables as O
    from twilight_zone_explorer import substitution as sub
    from twilight_zone_explorer import trees as T

    tree = T.make_tree(32, 0.0, 0.3, 2.0, rng)
    labels, D = T.true_pairwise_distances(tree)
    seqs = sub.simulate_columns(tree, matrix=MATRIX, alpha=1.0, p_inv=0.0, length=300, seed=21)
    q = O.pairwise_identity(seqs, labels)
    iu = np.triu_indices(32, 1)
    H, d_hat, _, _ = I.h_space_predictors(
        q[iu], matrix=MATRIX, alpha=1.0, p_inv=0.0, h_max_epsilon=1e-3
    )
    S = np.clip(FORMS["linear"](D[iu], s=0.1) + rng.normal(0, 0.03, d_hat.size), 0, 1)
    fit, _, _ = I._fit_one("linear", d_hat, S)

    out = {}
    for scheme in ("dirichlet", "index"):
        out[scheme] = I.block_bootstrap_ci(
            tree,
            H,
            d_hat,
            S,
            iu[0],
            iu[1],
            "linear",
            B=150,
            target_blocks=8,
            ci_level=0.95,
            rng=np.random.default_rng(5),
            theta_hat=fit,
            scheme=scheme,
        )
    for scheme, res in out.items():
        assert np.isfinite(res["ci_width_block"]), scheme
        assert res["ci_width_block"] > 0, scheme
    assert (
        out["dirichlet"]["ci"]["s"] != out["index"]["ci"]["s"]
    ), "the two schemes must give different intervals, or `index` is being ignored"

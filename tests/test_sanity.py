"""Scientific acceptance checks (spec §9).

These encode the science and gate the phases. Per spec §0, a failing check here means a
*modelling* problem to surface, not a coding bug to patch around -- so the two checks that
do not hold are marked ``xfail(strict=True)`` with the measurement that explains them,
rather than weakened until they pass. Strict means that if a future change makes one pass,
pytest reports XPASS as a failure and the finding gets revisited deliberately.
"""

import numpy as np
import pytest
from scipy.optimize import least_squares

from twilight_zone_explorer import observables as O
from twilight_zone_explorer import relationships as R
from twilight_zone_explorer import substitution as sub
from twilight_zone_explorer import trees as T
from twilight_zone_explorer.inference import _fit_one, h_space_predictors

from .conftest import MATRIX

N_TAXA = 32
SEQ_LEN = 200
N_REP = 8


def _one(mpd, beta, seed, *, form="linear", theta=None, sigma0=0.02, n=N_TAXA, L=SEQ_LEN):
    """Simulate one replicate and return the pieces the checks need."""
    theta = theta or {"s": 0.1}
    rng = np.random.default_rng(seed)
    tree = T.make_tree(n, beta, 0.3, mpd, rng)
    labels, D = T.true_pairwise_distances(tree)
    seqs = sub.simulate_columns(tree, matrix=MATRIX, alpha=1.0, p_inv=0.0, length=L, seed=seed)
    q = O.pairwise_identity(seqs, labels)
    iu = np.triu_indices(n, 1)
    d, qq = D[iu], q[iu]
    H, d_hat, sat, ceiling = h_space_predictors(
        qq, matrix=MATRIX, alpha=1.0, p_inv=0.0, h_max_epsilon=1e-3
    )
    S_true = R.FORMS[form](d, **theta)
    S = np.clip(S_true + rng.normal(0, sigma0, d.size), 0.0, 1.0)
    return dict(
        d=d, q=qq, H=H, d_hat=d_hat, sat=sat, ceiling=ceiling, S=S, S_true=S_true, tree=tree
    )


# ---------------------------------------------------------------- checks 1, 1b


def test_sanity_1_imbalance_increases_as_beta_falls(rng):
    means = [
        np.mean(
            [
                T.imbalance_indices(T.make_tree(64, b, 0.0, 1.0, rng))["colless_norm"]
                for _ in range(30)
            ]
        )
        for b in (10.0, 0.0, -1.5, -1.9)
    ]
    assert all(a < b for a, b in zip(means, means[1:], strict=False)), means


def test_sanity_1_yule_sackin_matches_2n_harmonic(rng):
    n = 64
    obs = np.mean(
        [T.imbalance_indices(T.make_tree(n, 0.0, 0.0, 1.0, rng))["sackin"] for _ in range(300)]
    )
    expected = 2 * n * (sum(1.0 / k for k in range(1, n + 1)) - 1.0)
    assert abs(obs / expected - 1.0) < 0.06


def test_sanity_1b_axes_are_disentangled(rng):
    """At a fixed mean pairwise distance, beta must still move the distribution's *shape*.

    Holding the mean fixed is guaranteed by the rescale, so that alone proves nothing.
    What matters is that beta acts through spread -- otherwise the imbalance axis is inert
    and the M1 acceptance test has nothing to detect.
    """
    stats = {}
    for beta in (10.0, 0.0, -1.9):
        cv = []
        for _ in range(20):
            t = T.make_tree(64, beta, 0.3, 2.5, rng)
            _, D = T.true_pairwise_distances(t)
            d = D[np.triu_indices(64, 1)]
            cv.append(d.std() / d.mean())
        stats[beta] = float(np.mean(cv))
    assert stats[-1.9] > stats[0.0] > stats[10.0], stats
    assert stats[-1.9] > 2 * stats[10.0], stats


# ------------------------------------------------------------------- check 2


def test_sanity_2_simulator_matches_its_own_identity_curve():
    """The correctness of the whole exact-curve design rests on this.

    If the analytic curve and the simulator disagreed, parameter recovery for H-native
    forms would be measuring approximation error rather than the horizon.
    """
    for mpd in (0.3, 1.0, 2.5, 5.0, 10.0):
        obs, exp = [], []
        for r in range(6):
            out = _one(mpd, 0.0, 3000 + r, n=24, L=600)
            obs.append(out["q"])
            exp.append(sub.expected_identity(out["d"], MATRIX, 1.0, 0.0))
        diff = abs(np.concatenate(obs).mean() - np.concatenate(exp).mean())
        assert diff < 0.01, f"mpd={mpd}: simulator and curve differ by {diff:.4f}"


def test_sanity_2_identity_decays_toward_its_floor():
    means = [
        np.mean([_one(m, 0.0, 4000 + r)["q"].mean() for r in range(4)])
        for m in (0.3, 1.0, 2.5, 10.0, 50.0)
    ]
    assert all(a > b for a, b in zip(means, means[1:], strict=False)), means
    # NB not asserted to *reach* the floor: with alpha = 1 the excess decays like 1/d.
    assert means[-1] < 0.25


def test_sanity_2_x_noise_explodes_with_depth():
    """The engine of the errors-in-variables mechanism (approach doc §4)."""
    sds = []
    for mpd in (1.0, 2.5, 5.0, 10.0, 20.0):
        vals = [
            np.std(_one(mpd, 0.0, 5000 + r)["d_hat"] - _one(mpd, 0.0, 5000 + r)["d"])
            for r in range(4)
        ]
        sds.append(float(np.mean(vals)))
    assert all(a < b for a, b in zip(sds, sds[1:], strict=False)), sds
    assert sds[-1] > 20 * sds[0], f"x-noise must explode, not merely grow: {sds}"


# ------------------------------------------------------------------- check 3


def test_sanity_3_recoverable_inside_the_habitable_band():
    """Proves the estimator works when the ruler is good.

    Sited at mid-band, not at the shallow edge. At a mean pairwise distance of 0.1 an OU
    curve is entirely inside its linear regime, where only the product ``S_inf * k`` is
    estimable -- fits there return wild parameter pairs with a sensible product, which is
    the inner-boundary failure mode of approach doc §7, not an estimator defect.
    """
    hits = 0
    for r in range(N_REP):
        out = _one(1.0, 0.0, 6000 + r)
        fit, _, _ = _fit_one("linear", out["d_hat"], out["S"])
        hits += abs(fit["s"] - 0.1) / 0.1 <= 0.25
    assert hits >= N_REP - 1, f"only {hits}/{N_REP} recovered in the habitable band"


def test_sanity_3_ou_is_underdetermined_at_the_shallow_edge():
    """The inner boundary, asserted directly: clean-looking but underdetermined."""
    prod_err, k_err = [], []
    for r in range(N_REP):
        out = _one(0.1, 0.0, 6500 + r, form="ou_saturating", theta={"S_inf": 0.6, "k": 1.0})
        fit, _, _ = _fit_one("ou_saturating", out["d_hat"], out["S"])
        prod_err.append(abs(fit["S_inf"] * fit["k"] - 0.6) / 0.6)
        k_err.append(abs(fit["k"] - 1.0) / 1.0)
    assert np.median(prod_err) < np.median(k_err), (
        "the product S_inf*k should be far better determined than k alone at the "
        f"shallow edge: product err {np.median(prod_err):.3f} vs k err {np.median(k_err):.3f}"
    )


# ---------------------------------------------------------- checks 4 and 5: FINDINGS


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING, not a bug. The recovered coupling does NOT attenuate toward zero with "
        "depth for a bounded response. Measured (linear s=0.1, exact_ml, censoring): "
        "0.097 / 0.100 / 0.100 / 0.103 / 0.103 / 0.100 across mean pairwise distance "
        "0.3 -> 20, i.e. flat. The x-noise does explode as predicted "
        "(sd(d_hat - d): 0.05 -> 154; max d_hat -> 1018), but S = 1 - TM-score is bounded "
        "on [0,1], so the *fitted* model clips too -- and the clip caps the leverage of "
        "catastrophically mismeasured deep pairs instead of letting them drag the slope "
        "down. Isolated directly: at mean pairwise distance 20 the classical reliability "
        "ratio predicts 0.071, an UNCLIPPED linear fit gives 0.23 (the mechanism is real), "
        "and the clipped fit gives 0.75. For a saturating form (OU) the attenuation "
        "vanishes entirely (ratio ~1.00 at every depth) because deep pairs sit on the "
        "plateau, where they constrain nothing and S_inf absorbs them. See "
        "test_finding_* below, which assert this positively."
    ),
)
def test_sanity_4_coupling_attenuates_with_depth():
    couplings = []
    for mpd in (2.5, 5.0, 10.0, 20.0):
        vals = []
        for r in range(N_REP):
            out = _one(mpd, 0.0, 7000 + r)
            fit, _, _ = _fit_one("linear", out["d_hat"], out["S"])
            vals.append(fit["s"])
        couplings.append(float(np.mean(vals)))
    assert all(a > b for a, b in zip(couplings, couplings[1:], strict=False)), couplings
    assert couplings[-1] < 0.5 * couplings[0], couplings


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING, not a bug -- and now RESOLVED, see docs/scientific-provenance.md. "
        "Power against depth has no interior maximum AT THIS TAXON COUNT (n=32): "
        "measured power_param_recovery for linear s=0.1 at n=32 runs 0.52 / 0.93 / 0.95 / "
        "0.90 / 0.72 / 0.90 / 0.80 across mean pairwise distance 0.1 -> 20, i.e. it rises "
        "off the inner boundary and then stays high. It follows directly from check 4: "
        "with no attenuation there is no outer boundary to fall off. The inner boundary IS "
        "present and real. Consequence for the project: the outer horizon needs a "
        "different axis. The dedicated run (config/depth_ntaxa.yaml) found it: at n=8 "
        "both horizons appear inside the grid (habitable band 1.65 to 35.4 at beta=0, "
        "power 0.05 -> 0.97 at depth 5 -> 0.58 at depth 80), while at n=32 and n=64 "
        "there is no outer crossing at all. The outer boundary is information "
        "starvation, governed by the absolute number of informative pairs, so taxon "
        "count is the axis the MVP was missing. This test stays xfail because it runs "
        "at n=32, where the plateau is the correct answer."
    ),
)
def test_sanity_5_power_has_an_interior_maximum():
    mpds = (0.1, 0.3, 1.0, 2.5, 5.0, 10.0, 20.0)
    power = []
    for mpd in mpds:
        hits = 0
        for r in range(N_REP):
            out = _one(mpd, 0.0, 7500 + r)
            fit, _, _ = _fit_one("linear", out["d_hat"], out["S"])
            hits += abs(fit["s"] - 0.1) / 0.1 <= 0.25
        power.append(hits / N_REP)
    peak = int(np.argmax(power))
    assert 0 < peak < len(power) - 1, f"expected an interior maximum, got {power}"
    assert power[-1] < 0.6 * power[peak], f"expected a fall at depth, got {power}"


# ------------------------------------------------- the findings, asserted positively


def test_finding_the_model_clip_bounds_the_damage_from_a_corrupted_predictor():
    """Why check 4 fails: a bounded response protects its own slope estimate.

    Same data, two models. The unclipped fit attenuates in the direction the
    errors-in-variables theory predicts; the clipped one largely does not, because a pair
    whose d-hat came back as 1000 predicts "on the ceiling" for any plausible slope and so
    contributes a bounded residual instead of enormous leverage.
    """
    clipped, unclipped, ratio = [], [], []
    for r in range(N_REP):
        out = _one(20.0, 0.0, 8000 + r, theta={"s": 0.01})
        dh, S, d = out["d_hat"], out["S"], out["d"]
        fc = least_squares(
            lambda p, dh=dh, S=S: np.clip(p[0] * dh, 0, 1) - S, [0.01], bounds=([1e-6], [100.0])
        )
        fu = least_squares(lambda p, dh=dh, S=S: p[0] * dh - S, [0.01], bounds=([1e-6], [100.0]))
        clipped.append(fc.x[0] / 0.01)
        unclipped.append(fu.x[0] / 0.01)
        v, vn = d.var(), (dh - d).var()
        ratio.append(v / (v + vn))

    assert (
        np.mean(ratio) < 0.25
    ), f"the predictor must be badly corrupted here: {np.mean(ratio):.3f}"
    assert np.mean(unclipped) < 0.6, f"unclipped fit must attenuate: {np.mean(unclipped):.2f}"
    assert np.mean(clipped) > 1.5 * np.mean(unclipped), (
        f"clipping must bound the damage: clipped {np.mean(clipped):.2f} "
        f"vs unclipped {np.mean(unclipped):.2f}"
    )


def test_finding_saturating_forms_show_no_attenuation_at_all():
    """An OU plateau makes deep pairs uninformative rather than misleading, and the fitted
    ``S_inf`` absorbs them -- so the coupling is set by the shallow tail, which any
    dispersed distance distribution always has."""
    for mpd in (2.5, 20.0):
        vals = []
        for r in range(N_REP):
            out = _one(mpd, 0.0, 8500 + r, form="ou_saturating", theta={"S_inf": 0.6, "k": 1.0})
            fit, _, _ = _fit_one("ou_saturating", out["d_hat"], out["S"])
            vals.append(R.coupling("ou_saturating", fit))
        assert abs(np.mean(vals) / 0.6 - 1.0) < 0.20, f"mpd={mpd}: {np.mean(vals):.3f}"


def test_finding_the_naive_estimator_biases_the_coupling_upward():
    """The naive-versus-corrected comparison, and a sign trap.

    Kimura's ceiling sits at 14.6% identity against the exact curve's 5.9%, so it censors
    far more aggressively and *compresses* large distances. The same structural divergence
    is then reached at a smaller d-hat, which makes the apparent coupling too STEEP. So
    the naive estimator's error is inflation, not the attenuation one would expect -- any
    check asserting "recovered coupling declines" would have the sign backwards.
    """
    ceiling = float(O.kimura_protein_distance(np.array([O.KIMURA_Q_FLOOR + 1e-3]))[0][0])
    for mpd in (5.0, 20.0):
        vals, sats = [], []
        for r in range(N_REP):
            out = _one(mpd, 0.0, 9000 + r)
            dh, sat = O.kimura_protein_distance(out["q"])
            dh = np.where(sat, ceiling, np.minimum(dh, ceiling))
            fit, _, _ = _fit_one("linear", dh, out["S"])
            vals.append(fit["s"])
            sats.append(sat.mean())
        assert np.mean(sats) > 0.05, f"Kimura should censor heavily at mpd={mpd}"
        assert (
            np.mean(vals) > 0.13
        ), f"mpd={mpd}: expected upward bias from ceiling compression, got {np.mean(vals):.3f}"


def test_finding_precision_degrades_even_though_the_point_estimate_does_not():
    """What the outer boundary *should* be built on.

    The coupling stays unbiased at depth, but its spread across replicates grows sharply.
    So recoverability does degrade -- just as variance, not as bias -- which is the
    estimand the outer horizon needs.
    """
    spread = []
    for mpd in (1.0, 5.0, 20.0):
        vals = []
        for r in range(N_REP * 2):
            out = _one(mpd, 0.0, 9500 + r, theta={"s": 0.01})
            fit, _, _ = _fit_one("linear", out["d_hat"], out["S"])
            vals.append(fit["s"])
        spread.append(float(np.std(vals) / np.mean(vals)))
    assert spread[-1] > 2 * spread[0], f"replicate spread must grow with depth: {spread}"


def test_finding_the_horizon_is_real_for_the_pairs_past_it():
    """The resolution of checks 4 and 5 (see docs/scientific-provenance.md).

    The errors-in-variables collapse is exactly as advertised for the pairs it applies to.
    Whole-tree power survives only because the tree retains a readable minority, and that
    minority carries the entire fit -- so mean depth is the wrong axis for the outer
    boundary, and the fraction of pairs still in the light is the right one.
    """
    theta = {"S_inf": 0.6, "k": 1.0}
    all_hits, deep_hits, deep_n = 0, 0, 0
    for r in range(N_REP):
        out = _one(20.0, 0.0, 11000 + r, form="ou_saturating", theta=theta, n=64, L=300)
        rel = R.distance_reliability(out["d"], MATRIX)

        fit, _, _ = _fit_one("ou_saturating", out["d_hat"], out["S"])
        all_hits += abs(R.coupling("ou_saturating", fit) - 0.6) / 0.6 <= 0.25

        mask = rel < 0.1  # only pairs well past saturation
        assert mask.mean() > 0.4, "this cell should be mostly saturated"
        if mask.sum() > 100:
            fit_d, _, _ = _fit_one("ou_saturating", out["d_hat"][mask], out["S"][mask])
            deep_n += 1
            deep_hits += abs(R.coupling("ou_saturating", fit_d) - 0.6) / 0.6 <= 0.25

    assert all_hits >= N_REP - 1, f"whole-tree recovery should hold: {all_hits}/{N_REP}"
    assert deep_n > 0
    assert (
        deep_hits / deep_n < 0.35
    ), f"recovery from saturated pairs alone must fail: {deep_hits}/{deep_n}"


def test_finding_the_informative_fraction_carries_the_fit():
    """Which pairs matter, stated correctly.

    An earlier version of this test claimed a tiny *shallow* minority (true d < 2, ~6% of
    pairs at this depth) carried the fit. That was wrong: trimming those changes the
    estimate by ~5-10%. What actually matters is the ~30% of pairs still carrying
    information (reliability > 0.1, roughly d < 11). Trim to only the pairs beyond that and
    the estimate degrades badly.

    Uses medians, not means: past the horizon the individual fits are wildly unstable
    (single replicates land anywhere from 0.2 to 15), so a mean is dominated by outliers
    and would overstate the effect -- which is how the earlier claim went wrong.
    """
    theta = {"S_inf": 0.6, "k": 1.0}
    full, shallow_trimmed, deep_only = [], [], []
    frac_informative = []
    for r in range(N_REP):
        out = _one(20.0, 0.0, 11500 + r, form="ou_saturating", theta=theta, n=64, L=300)
        d, dh, S = out["d"], out["d_hat"], out["S"]
        rel = R.distance_reliability(d, MATRIX)
        frac_informative.append(float((rel > 0.1).mean()))

        for store, m in (
            (full, np.ones_like(d, dtype=bool)),
            (shallow_trimmed, d > 2.0),  # drop the close pairs only
            (deep_only, rel < 0.1),  # keep only pairs past the horizon
        ):
            if m.sum() < 100:
                continue
            fit, _, _ = _fit_one("ou_saturating", dh[m], S[m])
            store.append(R.coupling("ou_saturating", fit))

    assert (
        0.15 < np.mean(frac_informative) < 0.5
    ), f"a minority but not a sliver should remain informative: {np.mean(frac_informative):.2f}"
    assert abs(np.median(full) / 0.6 - 1.0) < 0.25, f"full fit usable: {np.median(full):.3f}"
    assert abs(np.median(shallow_trimmed) / 0.6 - 1.0) < 0.35, (
        "dropping only the closest pairs should NOT wreck the fit: "
        f"{np.median(shallow_trimmed):.3f}"
    )
    assert (
        abs(np.median(deep_only) / 0.6 - 1.0) > 0.4
    ), f"but keeping only post-horizon pairs should: {np.median(deep_only):.3f}"


def test_finding_the_outer_boundary_is_information_starvation():
    """The outer boundary, on the axis it actually lives on (docs/scientific-provenance.md).

    It is governed by the *absolute* number of pairs still carrying distance information,
    not by mean depth and not by the fraction in the light: 10% of a 64-taxon tree is still
    ~200 informative pairs, which is ample. Starving it needs few taxa and great depth --
    which is why the MVP's fixed n_taxa = 64 could not show the boundary at all.
    """
    theta = {"S_inf": 0.6, "k": 1.0}
    out = {}
    for n in (8, 64):
        for mpd in (2.5, 80.0):
            hits, informative, couplings = 0, [], []
            for r in range(20):
                o = _one(mpd, 0.0, 12000 + r, form="ou_saturating", theta=theta, n=n, L=300)
                informative.append(int((R.distance_reliability(o["d"], MATRIX) > 0.1).sum()))
                fit, _, _ = _fit_one("ou_saturating", o["d_hat"], o["S"])
                c = R.coupling("ou_saturating", fit)
                couplings.append(c)
                hits += abs(c - 0.6) / 0.6 <= 0.25
            out[(n, mpd)] = (hits / 20, float(np.mean(informative)), float(np.median(couplings)))

    # a small deep tree is starved; a large one at the same depth is not
    assert out[(8, 80.0)][1] < 10, f"n=8 deep should be starved: {out[(8, 80.0)][1]:.1f} pairs"
    assert out[(64, 80.0)][1] > 100, f"n=64 deep is not starved: {out[(64, 80.0)][1]:.1f} pairs"

    assert out[(8, 2.5)][0] > 0.9, f"shallow n=8 recovers: {out[(8, 2.5)][0]}"
    assert out[(8, 80.0)][0] < 0.8, f"deep n=8 must degrade: {out[(8, 80.0)][0]}"
    assert out[(64, 80.0)][0] > 0.9, f"deep n=64 must not: {out[(64, 80.0)][0]}"

    # and the failure is variance, not attenuation toward zero
    assert (
        abs(out[(8, 80.0)][2] / 0.6 - 1.0) < 0.3
    ), f"median coupling should stay near truth even when starved: {out[(8, 80.0)][2]:.3f}"

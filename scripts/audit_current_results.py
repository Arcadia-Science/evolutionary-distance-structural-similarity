"""Read-only audit: rederive dense scores, budgets and selected fit optima from saved data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import binom

from twilight_zone_explorer.regimes import ALL_SCENARIOS, dhat_table, r_of_d
from twilight_zone_explorer.substitution import expected_identity


def main():
    summary = pd.read_csv("results/dense_topology/summary.csv")
    out = dict(
        fits_checked=0,
        budgets_reconstructed=0,
        profile_checks=0,
        materially_lower_sse=0,
        max_budget_error=0.0,
        max_r_error=0.0,
    )
    profiles = []
    for source in summary.source.unique():
        root = (
            Path("results/dense_core")
            if source == "core"
            else Path("results/dense_topology") / source
        )
        fits = pd.read_parquet(root / "fits.parquet")
        budgets = pd.read_parquet(root / "budgets.parquet")
        pairs = pd.read_parquet(root / "pairs.parquet")
        assert not fits.duplicated(["parent_id", "half_index", "predictor"]).any()
        assert fits.groupby(["parent_id", "half_index"]).response_hash.nunique().eq(1).all()
        params = pd.DataFrame([json.loads(x) for x in fits.fitted_params], index=fits.index)
        truth_k = np.log(2) / fits.half_distance
        errors = dict(
            k=(params.k - truth_k) / truth_k,
            S_inf=(params.S_inf - 0.6) / 0.6,
            slope=(params.k * params.S_inf - 0.6 * truth_k) / (0.6 * truth_k),
        )
        expected = summary[summary.source == source].set_index(["cell_id", "predictor"])
        for target, err in errors.items():
            np.testing.assert_allclose(err, fits[f"target__{target}__relative_error"], atol=1e-10)
            for tol in [10, 25, 50]:
                actual = (
                    fits.assign(ok=(err.abs() <= tol / 100) & fits.converged)
                    .groupby(["cell_id", "predictor"])
                    .ok.mean()
                )
                np.testing.assert_allclose(
                    actual, expected.loc[actual.index, f"{target}__accuracy_{tol}pct"], atol=1e-14
                )
        both = (errors["k"].abs() <= 0.25) & (errors["S_inf"].abs() <= 0.25) & fits.converged
        assert np.array_equal(both, fits.both_parameters_25pct)
        actual = fits.assign(ok=both).groupby(["cell_id", "predictor"]).ok.mean()
        np.testing.assert_allclose(
            actual, expected.loc[actual.index, "both__accuracy_25pct"], atol=1e-14
        )
        out["fits_checked"] += len(fits)
        for basis in ["observed", "expected"]:
            prefix = f"identity__{basis}__"
            np.testing.assert_allclose(
                sum(budgets[prefix + z + "__V"] for z in ["daylight", "twilight", "midnight"]),
                budgets[prefix + "V_total"],
                atol=1e-16,
            )
        # Fixed corners and interior points; first parent only. No selection by outcome.
        for depth in [0, 5, 10, 15]:
            parent = depth * 50
            p = pairs[pairs.parent_id == parent]
            d = p.true_distance.to_numpy()
            for half in [0, 5, 10, 15]:
                f = fits[(fits.parent_id == parent) & (fits.half_index == half)]
                h = f.half_distance.iloc[0]
                clean = 0.6 * (-np.expm1(-np.log(2) * d / h))
                b = budgets[(budgets.parent_id == parent) & (budgets.half_index == half)].iloc[0]
                for basis in ["observed", "expected"]:
                    q = p[basis + "_identity"].to_numpy()
                    square = (clean - clean.mean()) ** 2
                    masks = {
                        "daylight": q > 0.35,
                        "twilight": (q >= 0.2) & (q <= 0.35),
                        "midnight": q < 0.2,
                    }
                    for zone, mask in masks.items():
                        error = abs(np.mean(square * mask) - b[f"identity__{basis}__{zone}__V"])
                        out["max_budget_error"] = max(out["max_budget_error"], float(error))
                        assert error < 1e-14
                out["budgets_reconstructed"] += 1
                y = np.clip(clean + 0.02 * p.standard_noise.to_numpy(), 0, 1)
                # Independent optimizer: profile A analytically, search one-dimensional log(k).
                for _, row in f.iterrows():
                    x = d if row.predictor == "true" else p.inferred_distance.to_numpy()

                    def profile(logk, x=x, y=y):
                        z = -np.expm1(-np.exp(logk) * x)
                        A = np.clip(z @ y / (z @ z), 1e-6, 1)
                        return float(np.sum((A * z - y) ** 2))

                    grid = np.linspace(np.log(1e-4), np.log(50), 201)
                    vals = np.array([profile(t) for t in grid])
                    i = int(vals.argmin())
                    opt = minimize_scalar(
                        profile,
                        bounds=(grid[max(0, i - 1)], grid[min(200, i + 1)]),
                        method="bounded",
                    )
                    best = min(vals.min(), opt.fun)
                    gain = row.sse - best
                    material = gain > max(1e-8, 1e-5 * row.sse)
                    out["profile_checks"] += 1
                    out["materially_lower_sse"] += int(material)
                    profiles.append(
                        dict(
                            source=source,
                            cell_id=int(row.cell_id),
                            predictor=row.predictor,
                            sse=float(row.sse),
                            profile_sse=best,
                            gain=gain,
                        )
                    )
    for L in [100, 300, 1000]:
        table = dhat_table(L)
        for spec in ALL_SCENARIOS:
            ds = np.geomspace(0.001, 150, 101)
            for d, fast in zip(ds, r_of_d(ds, L, spec), strict=True):
                ok = np.isfinite(table) & (np.abs(table - d) <= spec.delta_abs + spec.delta_rel * d)
                brute = binom.pmf(np.arange(L + 1), L, expected_identity(d))[ok].sum()
                out["max_r_error"] = max(out["max_r_error"], float(abs(brute - fast)))
    assert out["max_r_error"] < 1e-12
    dest = Path("results/assessment_2026_09_11")
    dest.mkdir(exist_ok=True)
    pd.DataFrame(profiles).to_csv(dest / "profile_checks.csv", index=False)
    (dest / "checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

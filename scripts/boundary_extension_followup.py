"""One declared confirmation level and a diagnostic for saturated parameter agreement."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from boundary_extension import DEST, ROOT, SOURCES, extension, source, summary
from joblib import Parallel, delayed

from twilight_zone_explorer.substitution import expected_identity, q_floor


def main():
    for name in ["audit", "decisions"]:
        archived = DEST / f"{name}_initial.json"
        if not archived.exists():
            shutil.copy2(DEST / f"{name}.json", archived)
    audit = json.loads((DEST / "audit_initial.json").read_text())
    decisions = json.loads((DEST / "decisions_initial.json").read_text())
    paths = [
        ROOT / "docs/checkpoint-protocols.md",
        Path(__file__),
        ROOT / "scripts/boundary_extension.py",
        ROOT / "src/twilight_zone_explorer/boundary_extension.py",
    ]
    inputs = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    checkpoint = DEST / "followup_inputs.json"
    if checkpoint.exists():
        assert json.loads(checkpoint.read_text()) == inputs
    else:
        checkpoint.write_text(json.dumps(inputs, indent=2))
    Parallel(n_jobs=4)(delayed(extension)(s, "halfway_low", 7) for s in SOURCES)
    fits = pd.concat(
        [pd.read_parquet(DEST / "halfway_low" / f"level7_{s}.parquet") for s in SOURCES]
    )
    tab = summary(fits, "halfway_low", 7)
    low = bool(tab.accuracy.max() <= 0.1 and tab.transition_fraction.max() <= 0.01)
    previous = [d for d in decisions if d["edge"] == "halfway_low"][-1]
    streak = previous["consecutive_low_levels"] + 1 if low else 0
    decision = dict(
        edge="halfway_low",
        level=7,
        max_accuracy=float(tab.accuracy.max()),
        max_transition_fraction=float(tab.transition_fraction.max()),
        low_tail=low,
        consecutive_low_levels=streak,
        closed=streak >= 2,
        phase="declared_followup",
    )
    decisions.append(decision)
    old = pd.read_csv(DEST / "summary.csv")
    old = old[~((old.edge == "halfway_low") & (old.level == 7))]
    pd.concat([old, tab], ignore_index=True).to_csv(DEST / "summary.csv", index=False)
    audit["decisions"] = decisions
    audit["total_new_extension_fits"] += len(fits)
    audit["edge_status"]["halfway_low"] = (
        "closed_operationally" if decision["closed"] else "unresolved_after_followup"
    )
    audit["followup_protocol"] = "docs/checkpoint-protocols.md"
    (DEST / "decisions.json").write_text(json.dumps(decisions, indent=2))
    # Counterfactual timing comparisons use exactly the same observed predictors and noise.
    ranges = []
    exact_same = 0
    families = 0
    example = []
    max_excess = 0.0
    max_rescaling_error = 0.0
    halves = np.sort(pd.read_parquet(source("core") / "fits.parquet").half_distance.unique())
    for label in SOURCES:
        pairs = pd.read_parquet(DEST / "distance_high" / f"pairs_level6_{label}.parquet")
        farfits = pd.read_parquet(DEST / "distance_high" / f"level6_{label}.parquet")
        for parent, p in pairs.groupby("parent_id"):
            d = p.true_distance.to_numpy()
            z = p.standard_noise.to_numpy()
            clean = 0.6 * (1 - np.exp(-(np.log(2) / halves[:, None]) * d))
            noisy = np.clip(clean + 0.02 * z, 0, 1)
            hashes = [hashlib.sha256(y.tobytes()).hexdigest() for y in noisy]
            same = len(set(hashes)) == 1
            exact_same += same
            families += 1
            ranges.extend(np.ptp(clean, axis=1).tolist())
            max_excess = max(max_excess, float(expected_identity(d.min()) - q_floor()))
            for scale in [1e-6, 1e6]:
                scaled = 0.6 * (1 - np.exp(-(np.log(2) / (halves[:, None] * scale)) * (d * scale)))
                max_rescaling_error = max(
                    max_rescaling_error, float(np.max(np.abs(scaled - clean)))
                )
            if label == "minus0p75" and parent == 750:
                assert same
                g = farfits[
                    (farfits.parent_id == parent) & (farfits.predictor == "inferred")
                ].sort_values("half_distance")
                example = g[
                    ["half_distance", "fitted_A", "fitted_k", "slope_success", "both_success"]
                ].to_dict("records")
    all_summary = pd.read_csv(DEST / "summary.csv")
    deep = all_summary[(all_summary.edge == "distance_high") & (all_summary.level == 6)]
    diagnostic = dict(
        final_mean_distance=120e6,
        families=families,
        identical_responses_across_all_16_timings=int(exact_same),
        max_clean_response_range=float(max(ranges)),
        noise_sd=0.02,
        fraction_ranges_below_one_percent_noise=float((np.array(ranges) < 0.0002).mean()),
        max_expected_identity_above_equilibrium=max_excess,
        equilibrium_identity=float(q_floor()),
        largest_true_distance_agreement=float(deep[deep.predictor == "true"].accuracy.max()),
        largest_inferred_distance_agreement=float(
            deep[deep.predictor == "inferred"].accuracy.max()
        ),
        rescaling_max_error=max_rescaling_error,
        example_source="minus0p75",
        example_parent_id=750,
        example=example,
    )
    (DEST / "saturation_diagnostic.json").write_text(json.dumps(diagnostic, indent=2))
    audit["saturation_diagnostic"] = diagnostic
    (DEST / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(dict(decision=decision, diagnostic=diagnostic), indent=2), flush=True)


if __name__ == "__main__":
    main()

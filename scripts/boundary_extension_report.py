"""Summarize the completed edge protocol without changing the original dense results."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/boundary_extension"
NAMES = {
    "distance_low": "Smaller evolutionary distances",
    "distance_high": "Greater evolutionary distances",
    "halfway_low": "Earlier TM-score decline",
    "halfway_high": "Later TM-score decline",
}


def main():
    audit = json.loads((DEST / "audit.json").read_text())
    assert audit["status"] == "passed" and audit["original_fits_unchanged"]
    summary = pd.read_csv(DEST / "summary.csv")
    decisions = pd.read_json(DEST / "decisions.json")
    rows = []
    for edge, name in NAMES.items():
        selected = summary[summary.edge == edge]
        last = int(selected.level.max())
        end = selected[selected.level == last]
        axis = "mean_pw_distance" if edge.startswith("distance") else "half_distance"
        first = selected[selected.level == 0][axis].iloc[0]
        final = end[axis].iloc[0]
        status = (
            "Met stop rule"
            if audit["edge_status"][edge] == "closed_operationally"
            else "Unresolved at cap"
        )
        if edge == "distance_high" and "saturation_diagnostic" in audit:
            status = "Saturated; agreement rule unmet"
        rows.append(
            [
                name,
                f"{first:g}",
                f"{final:g}",
                str(last),
                f"{end.accuracy.max():.1%}",
                f"{end.transition_fraction.max():.2%}",
                status,
            ]
        )
    heads = [
        "Direction",
        "Original edge",
        "Farthest tested value",
        "Added levels",
        "Largest final recovery frequency",
        "Largest final changing-pair fraction",
        "Assessment",
    ]
    table = (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + h + "</th>" for h in heads)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join("<td>" + x + "</td>" for x in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )
    closed = sum(s == "closed_operationally" for s in audit["edge_status"].values())
    b = audit["bounds_audit"]
    changed = sum(r["original"] != r["wide"] for r in b["recovery_cell_counts"])
    html = f"""<h2>How far is far enough?</h2>
<p>Successful parameter estimates still occurred at the edge of the original grid:
at its largest mean distance,
whole-curve recovery still met the 80% benchmark in 92 of 96 combinations with true distances and
52 of 96 with sequence-estimated distances. We therefore tested additional levels beyond all four
edges of the mean-distance and halfway-distance ranges, following a stopping rule written before
examining those extension
results.</p>
<p><strong>{closed} of four edges met the stated stopping rule.</strong> Each required two
successive added levels with observed recovery no greater than 10% in every tested condition and
no more than 1% of pairs on the changing part of the clean TM-score curve
(scores between 0.46 and 0.94). The maxima below
include all six regimes and 16 original values of the other axis; recovery additionally includes
both estimation targets (initial rate and whole curve) and
both distance inputs (true and sequence-estimated).</p>
{table}
<p>Axis values are substitutions/site: mean evolutionary distance for the first two rows, and
distance to expected TM-score 0.7 for the last two. This is evidence that the sampled strips reach
ranges where little information about the decline remains under this model, not proof that
the complete parameter space has been
exhausted. Tenfold spacing does not locate exact boundaries or rule out narrow intermediate
recovery regions. See the <a href="#boundary-explorer">edge-extension explorer</a> for all
evaluated levels and uncertainty for each individual recovery frequency.</p>
<p><strong>Does the allowed fitting range change the results?</strong> All {b['fits']:,}
original fits were repeated on
their saved observations with a wider allowed rate range. There were
{b['slope_verdict_changes']:,} changed initial-rate verdicts and {b['both_verdict_changes']:,}
changed whole-curve verdicts; {changed} of the 24 counts of successful grid combinations
across the six tree regimes,
two distance inputs and two estimation targets
changed. The main maps remain results for their stated original fitting bounds; the extension
explorer uses wider bounds at both old and new points.</p>"""
    html += (
        f"<p>Wider bounds materially reduced residual error in {b['material_sse_improvements']:,} "
        f"fits, and {b['wide_rate_bound_hits']:,} fits reached a wide rate bound. "
        "Thus stability of the recovery counts does not establish stability or identifiability "
        "of individual parameter estimates. The largest change in a fit's predicted response "
        f"was {b['prediction_rmse_change_max']:.4f} in root-mean-square TM-score units.</p>"
    )
    html += (
        f"<p>The extensions added {audit['total_new_extension_fits']:,} fits at "
        f"{len(decisions)} evaluated levels beyond the original edges. Very large or small "
        "distances here are mathematical stress tests of the assumed model, not claims "
        "about plausible distances in natural protein families.</p>"
    )
    diagnostic = audit["saturation_diagnostic"]
    html += (
        "<h3>Saturation can look like recovery by coincidence</h3>"
        "<p>The substitution model allows the same amino-acid position to change repeatedly, "
        "including changing back. At sufficiently large divergence, the final sequences "
        "provide little information about additional evolutionary distance. Separately, "
        "our imposed TM-score curve approaches 0.4.</p>"
        f"<p>At mean distance {diagnostic['final_mean_distance']:g}, "
        f"{diagnostic['identical_responses_across_all_16_timings']} of "
        f"{diagnostic['families']} families produced exactly the same noisy structural "
        "observations across all 16 timing values. The largest clean within-family score "
        f"range across pairs was {diagnostic['max_clean_response_range']:.2g}, "
        "compared with noise SD 0.02. "
        "Expected sequence identity was at most "
        f"{diagnostic['max_expected_identity_above_equilibrium']:.2g} above its equilibrium "
        f"value of {diagnostic['equilibrium_identity']:.3f}.</p>"
        f"<p>Despite that loss of information, up to "
        f"{diagnostic['largest_inferred_distance_agreement']:.0%} of inferred-distance fits "
        "landed within 25% of a particular generating parameter value. The same data can "
        "arise from different timings, so that agreement does not identify the timing. "
        "The deep edge is therefore marked <strong>saturated, with the raw-agreement "
        "stopping rule unmet</strong>, rather than called a successfully closed recovery "
        "boundary. Continuing indefinitely to force agreement to zero would be misleading.</p>"
        "<p>The early-change edge needed one further confirmation level after the initial "
        "six-level cap. That seventh level was specified in a separate follow-up protocol "
        "before its result was examined; the original decisions remain archived.</p>"
        "<h3>Extending one axis at a time cannot test every possible combination</h3>"
        "<p>The assigned curve depends on the ratio d/h. Multiplying evolutionary distance "
        "and halfway distance by the same factor leaves every clean TM-score unchanged. "
        "Thus extending both axes together can preserve structural information beyond "
        "these strips. This does not preserve sequence identities. The checks establish "
        "edge behavior with the other axis held to its original range, not exhaustion "
        "of every informative parameter combination.</p>"
    )
    (ROOT / "reports/boundary-findings.html").write_text(html)
    note = (
        "# Boundary-extension results\n\n"
        "Protocol: [checkpoint protocol]"
        "(../../docs/checkpoint-protocols.md#boundary-extension).\n\n"
        f"{closed}/4 edges met the operational two-step rule. Original results were preserved.\n\n"
        + (
            "| "
            + " | ".join(heads)
            + " |\n| "
            + " | ".join(["---"] * len(heads))
            + " |\n"
            + "\n".join("| " + " | ".join(row) + " |" for row in rows)
        )
        + f"\n\nWider-bound audit: {json.dumps(b, indent=2)}\n\n"
        + f"There are {len(decisions)} extension levels and "
        + f"{audit['total_new_extension_fits']:,} extension fits. "
        + "Pointwise intervals are descriptive after adaptive stopping, not simultaneous "
        + "guarantees. Untested corners and parameter axes remain outside this claim.\n"
    )
    note += "\n\n## Saturation diagnostic\n\n" + json.dumps(diagnostic, indent=2)
    note += (
        "\n\nThe early-change seventh level follows the explicitly recorded "
        "[follow-up protocol](../../docs/checkpoint-protocols.md#boundary-follow-up). "
        "Scale invariance of d/h "
        "prevents a claim of global finite-grid coverage.\n"
    )
    (DEST / "README.md").write_text(note)
    print("Wrote boundary findings and documentation")


if __name__ == "__main__":
    main()

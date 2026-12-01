# Simulation methods and reproduction

Use [publication reproduction](publication-reproduction.md) to rebuild results from
saved checkpoints. The commands below generate new simulations; run them in a
separate checkout/output workspace when comparing with the published results.
For exact historical fits, install and verify the
[artifact-locked numerical environment](numerical-reproducibility.md) first.

## Dense grid

`config/dense_core.yaml` defines the beta = 0 experiment; the five
`config/dense_topology_*.yaml` configurations add beta = −1.9, −1.5, −0.75, 2 and 10.
Each regime crosses 16 logarithmically spaced mean pairwise distances (0.03–120
substitutions/site) with 16 structural halfway distances (0.1–100).
There are 50 independent 32-protein families at each regime/distance setting:
4,800 families, 1,536 parameter combinations and 153,600 fits across two predictors.
The 16 structural timings reuse each family's tree, sequences and pairwise noise.
Families are independent across beta and mean-distance settings; protein pairs,
timings and paired fits are not independent replicates.

Trees use beta splitting, a coalescent node-age spectrum assigned by descendant
clade-size rank, and independent lognormal branch-rate multipliers of mean 1 and
coefficient of variation 0.3. Rescaling fixes each tree's mean pairwise distance.
These comparisons test the full tree-generation recipe, not topology in isolation.
Sequences have 300 positions, WAG substitutions, continuous gamma site rates
(shape and mean 1), no invariant sites and no insertions or deletions.

For distance d, assign T(d) = 0.4 + 0.6 exp(−k d), with k = ln(2)/h.
Distance d is the sum of branch lengths connecting two proteins, measured in
expected amino-acid substitutions per site. The halfway distance h is where the
clean score reaches 0.7. Smaller h means faster change per unit evolutionary
distance. The model assumes a lower limit of 0.4.
Add independent Gaussian pairwise noise of SD 0.02 and clip scores to [0,1].
The code stores structural difference S = 1 − T. It does not simulate structures.
Sequence distances invert the generating model's expected identity using matches
at known aligned positions; identity at or below the stationary floor + 0.001
is censored to a finite maximum distance. This tests matching model assumptions.

Fit T(x) = 1 − A(1 − exp(−k x)) to individual pairs with equal weights, once using
true distances and once using sequence-estimated distances. The same noisy scores
enter both fits. Amplitude is profiled analytically and the log-rate range searched
and refined, including endpoint candidates. Bounds are A in [1e−6,1] and
k in [1e−4,50]. A finite converged fit passes initial-rate recovery when Ak is within
25% of truth, or whole-curve recovery when both A and k individually are within 25%.
These criteria are not nested. Bound hits are flagged; convergence does not establish
identifiability or global optimality.

```sh
python scripts/study_design.py
python scripts/dense_core.py --check-design
python scripts/dense_topology.py --check-design
python scripts/dense_core.py
python scripts/dense_core_report.py
python scripts/dense_topology.py
python scripts/dense_topology_report.py
```

`study_design.py` generates the fixed 256-cell design without any pilot results.
The two `--check-design` commands validate the core and all five topology
configurations without launching simulations or creating result checkpoints.
The optional `study_design.py --audit-existing PATH/TO/cell_summary.csv` retains
the historical pilot-comparison audit; it is not a simulation prerequisite.

The configurations retain the original `legacy` seed policy and master seed
20260101. Do not change configuration fields, including legacy worker settings,
when attempting exact replay. New studies should use `scientific_v1`; switching
the historical configurations to that policy changes their random realizations.
Outputs include pairs, fits, budgets, resolved configurations, source hashes and
validation records under `results/dense_core/` and `results/dense_topology/`.
Current runs use the corrected fitter; the original saved dense fits were corrected
without regenerating observations. See [scientific provenance](scientific-provenance.md).

## Recovery comparisons

These analyses read saved fits and do not run new simulations:

| Analysis | Script | Statistical comparison |
| --- | --- | --- |
| True versus sequence distances, beta = 0 | `scripts/paired_recovery_comparison.py` | Exact two-sided McNemar tests; Holm correction across 512 cell/target tests |
| Initial versus whole-curve recovery, beta = 0 | `scripts/paired_target_comparison.py` | Exact two-sided McNemar tests; separate Holm correction across 512 cell/predictor tests |
| Initial versus whole-curve recovery across six regimes | `scripts/report_topology_interactive.py` | Sequence-distance fits; Holm correction across 1,536 paired cell tests |
| Beta −1.9 versus beta 10 | `scripts/report_beta_contrast.py` | Two-sided Fisher exact tests on independent families; Holm correction across 512 cell/target tests |

McNemar tests compare the two discordant success counts; no discordances gives
p = 1. Positive predictor loss means true-distance recovery exceeds sequence-based
recovery. Positive target difference means initial-rate recovery exceeds whole-curve
recovery. Multiplicity corrections are separate testing families, not joint control
over every analysis. These comparisons were exploratory, not preregistered.

For the paired predictor/target analyses, cell intervals subtract simultaneous
97.5% Clopper–Pearson bounds on the two discordant probabilities, giving conservative
95% pointwise bounds. They are not inversions of adjusted tests. Grid-average
intervals use 10,000 whole-family bootstrap draws within the 16 distance strata,
seed 20260919, retaining all timings and paired outcomes. The 256 fixed conditions
receive equal weight. No pooled test treats repeated timings as independent families.

## Distance and identity summaries

`scripts/report_distance_spread.py` reads saved distances for all 4,800 families.
TREEEXAMPLES additionally uses all 496 pairs per family from 50 families per beta
at D = 2.501611799840559 (depth index 8). The 24,800 pairs per regime are dependent.
The summary generator writes `results/distance_spread/plotted_pair_distances.parquet`
and family-level distributions, quantiles, relative spreads and provenance.

`scripts/distance_identity_lookup.py` evaluates expected identity under WAG +
Gamma(1). Expected 35% and 20% identities occur at distances approximately
2.4323093806 and 6.4448395458. These are model-specific pairwise thresholds;
they do not classify every pair in a family by its mean distance.
The recovery figure's identity context counts observed 20–35% identity pairs
within each family, then averages families at each distance once, independent of
structural timing. `scripts/report_paired_recovery.py` writes these summaries and
their provenance to `results/twilight_plot_context/`.

## Noise and other saved controls

NOISE uses `results/matched_controls/fits.parquet`: six conditions (D = 5, 20, 40
crossed with two halfway distances), 150 families per condition, and paired clean,
noisy-unclipped and noisy-clipped scores. `scripts/report_noise_sensitivity.py`
recalculates recovery from these original saved fits. Recovery percentages have
pointwise 95% Wilson intervals; paired losses use 10,000 whole-family bootstrap
draws within each condition, seed 20261006. These controls retain the original
fitting procedure, unlike the corrected dense grid, and cover only six conditions.

The producer is `scripts/matched_controls.py` with `config/matched_controls.yaml`.
Additional reusable control tables come from `scripts/length_controls.py` and
`scripts/clamp_controls.py`; the latter preserves the sequence-length control's
seed configuration for matching. Rebuilding those producers with current code
does not reconstruct the historical optimizer. Exact historical replay requires
the archived source/configuration recorded with the checkpoints.

For grouping and subsampling, use [the focal-family workflow](focal-family-grouping.md),
[pooled fits](sampling-recovery.md) and [separate-group fits](separate-group-recovery.md).
The [figure-generation guide](publication-dimensions.md) describes final export sizing.

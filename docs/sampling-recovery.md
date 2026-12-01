# Curve recovery after sampling and grouping

The current study uses **900 independent 32-protein families**, with six mean
evolutionary distances crossed with beta −1.9, 0 and 10 and 50 families per
combination. Each family is searched against itself; **no background sequences**
are generated, searched or retained during sampling. See the
[current focal-family workflow](focal-family-grouping.md).

## Analysis

This analysis reuses focal-family sequences, search links and structural observations
to compare full-family fits, fits to all sampled pairs, and fits pooling only
within-group pairs. The [sampling summary](../reports/publication-assets/tables/sampling-recovery-summary.csv)
and [paired contrasts](../reports/publication-assets/tables/sampling-recovery-contrasts.csv)
contain the numerical results.

## Design and estimands

The [current protocol](focal-family-grouping.md) specifies the cohort and search
scope. The fitting and resampling analyses are exploratory, not preregistered.
[Scientific provenance](scientific-provenance.md) distinguishes the older mixed-family
checkpoints from the current study.

- Eighteen evolutionary conditions: three beta values crossed with mean distances
  approximately 0.468, 1.188, 2.432, 3.206, 6.445 and 25.864 substitutions/site.
  These correspond to reference expected identities of 70%, 50%, 35%, 30%, 20%
  and 10%; they are not family-average observed identities.
- Structural halfway distances 0.1, 3.981071705534973 and 100 substitutions/site,
  amplitude 0.6, noise SD 0.02 and the original clipping rule. Timings reuse the
  sequences and noise, preserving observations for shared pairs.
- Twenty nested permutations per family, sampled at 8, 16, 24 and 32 proteins.
  Connectivity is recomputed from saved links among retained family members.
  The permutation recipe is `SeedSequence([20260915, cell, replicate, draw])`
  with PCG64. No background proteins can provide connecting paths.
- Three stages: full family; all pairs among sampled proteins; pooled within-group
  pairs among the same proteins. Full and sampled coincide at 32 proteins.
- True and sequence-estimated distances feed the same amplitude-profile fitter.
  Sequence distances use known-position identities. Grouping uses MMseqs2 links
  with 30% identity, 80% bidirectional coverage and E-value at most 0.001.
  Searches are not rerun for every subset.
- Initial-rate success means Ak within 25% of truth; whole-curve success means
  A and k each within 25%. Fewer than three pairs or two distinct positive
  distances is an unsuccessful input, not an excluded observation. Numerical
  convergence or passing the input guard does not establish identifiability.
- Draws and the three timings are averaged within each family. Families then
  receive equal weight across all 18 equally sized conditions. Pointwise intervals
  use 2,000 whole-family bootstrap resamples within those conditions, seed 20260919,
  preserving paired outcomes. These are not simultaneous intervals or calibrated
  parameter intervals for individual fits.

## Meaning of the losses

Choose eight of 32 homologs uniformly at random and fit all 28 pairs. Remove
unsampled proteins from the saved search graph and find the remaining connected
groups. Direct or indirect links can connect proteins; every within-group pair
need not have a qualifying direct hit.

If the eight proteins split into groups of five and three, 13 within-group pairs
remain and 15 between-group pairs are excluded. Refit using those 13 pairs, pooled
using known simulated family membership. This is a hypothetical example; actual
group sizes vary. The [separate-group analysis](separate-group-recovery.md) instead
fits each group independently.

Sampling loss is full-family recovery minus all-sampled-pair recovery. Grouping
loss is all-sampled-pair recovery minus pooled-within-group recovery for the same
sample. These are changes in parameter-recovery frequency, not fractions of
pairs lost. Sampling eight proteins removes 94.4% of possible pairs, but does not
remove 94.4% of recovery probability. Condition-specific contrasts preserve gains
as well as losses; individual conditions need not follow the average trend.

At eight proteins, 1,494 of 18,000 family–draw subsets (8.3%) have fewer than three
within-group pairs. They count as unsuccessful for all three structural timings
and both distance predictors. Repeated records across timings and predictors
are not independent replicates. All sampled-all-pair inputs were fitted. See
[fit status](../reports/publication-assets/tables/sampling-recovery-fit-status.csv).

## Figures and outputs

The current [combined recovery figure](#rebuild-subsampling) compares
all sampled pairs, pooled within-group pairs, and separately fitted groups.
It averages all three beta regimes and all six distances. Per-beta numerical
summaries remain in `beta_summary.csv`; each beta contains 300 independent families.
Use [the catalog](../publication/catalog.json) for current figure numbering.

The grouped fit uses **known simulated family labels** to pool retained pairs.
It does not establish that an analyst can reunite disconnected homolog groups,
and it never restores between-group observations. Pair number and pair identity
change together, so this is not a count-matched test of information content.
The results do not measure false joins, clustering-tool performance, biological
detection power or robustness to misspecified structural relationships.

## Reproduce

Run from the repository root. Restore the saved focal-family grouping and nested
sampling checkpoints first, or run the [complete focal-family workflow](focal-family-grouping.md).
The default is the current focal-family study. The explicit selection below
records that choice; historical runs require an intentional override.

```bash
export TZE_GROUPING_RESULTS=results/focal_family
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/sampling_recovery.py --jobs 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/summarize_sampling_recovery.py
pytest -q tests/test_sampling_recovery.py tests/test_sampling_recovery_summary.py
```

Records include unusable cases and reused identical fits; they are not independent
observations. Full and sampled n=32 fits agree exactly, including continuous
estimates. Checkpoints resume only under matching input/code manifests.

Outputs live under `results/focal_family/sampling_recovery/`: per-family
checkpoints, input manifests and audits, family averages, paired contrasts,
pooled/per-beta/condition summaries and fit-status counts. Versioned numerical
exports are in [publication assets](../reports/publication-assets/).
Use the [combined-figure instructions](#rebuild-subsampling) to regenerate
the current plot after the separate-group summaries are available.

The [current grouping provenance](../publication/grouping-provenance.json) records
fit inputs and summary methods; detailed family audits are in the checkpoint bundle.

## Recovery by structural timing

To summarize the existing all-sampled-pair, sequence-distance fits separately at
each h, without refitting:

```bash
python scripts/summarize_timing_and_ppk1_range.py
```

This requires the 900 per-family sampling checkpoints and their audit, plus the
PPK1 inputs described in [the empirical methods](ppk1-empirical-example.md#distance-range-summary).
The script writes `results/summary_stats/subsampling_recovery_by_h.csv` and
`subsampling_loss_by_h.csv`. It averages draws within families, families within
each beta-by-distance condition, then all 18 conditions equally, keeping h
separate. Failed fits remain in the denominator. Loss is 32-protein recovery
minus 8-protein recovery in percentage points; negative values are retained.
Averaging the three timings must recover the published SUBSAMPLING means.
The output directory also contains the PPK1 range summary and input checksums.

## Rebuild SUBSAMPLING

Once both pooled and separate-group summaries exist:

```sh
export TZE_GROUPING_RESULTS=results/focal_family
MPLCONFIGDIR=/tmp/tze-mpl python scripts/standardize_report_figures.py --only report_combined_sampling_recovery
python scripts/export_analysis_assets.py
```

The four panels compare initial-rate recovery (A/B) and whole-curve recovery (C/D),
using true distances in the left column and sequence-estimated distances in the
right. All-pair and pooled curves report successful family fits. Separate-group
curves report average fractions of successful groups or proteins in successful
groups; these are different denominators. Groups lacking usable fits remain
unsuccessful. Draws and timings are averaged within each family, then families
receive equal weight. Family-bootstrap intervals remain in the numerical summaries.

The figure reads `results/focal_family/sampling_recovery/summary.csv` and
`results/focal_family/separate_group_recovery/summary.csv` and writes
`reports/publication-assets/figures/SUBSAMPLING.{png,svg,pdf}`. No additional fitting
is performed. The exporter expects the other canonical figure files to exist;
use the complete [reproduction workflow](publication-reproduction.md) for a full build.

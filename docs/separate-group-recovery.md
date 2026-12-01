# Recovery from separately fitted sequence groups

The current study uses **900 independent 32-protein families**: six mean
evolutionary distances crossed with beta −1.9, 0 and 10, with 50 families per
combination. Each family is searched against itself. **No background sequences**
are generated, searched or retained during sampling. See the
[current focal-family workflow](focal-family-grouping.md).

## Analysis

The [pooled control](sampling-recovery.md) combines within-group pairs using known
simulated family membership. This analysis instead fits each connected sequence
group independently and evaluates it against the shared generating curve.
The [separate-group summary](../reports/publication-assets/tables/separate-group-recovery-summary.csv)
contains group-average and protein-weighted recovery. These have different
denominators from pooled family-fit recovery.

For example, a successful 24-protein group and an unsuccessful eight-protein
group give 50% recovery under equal group weighting and 75% under protein
weighting. Original families still receive equal weight in the final average.

## Local fit and extrapolation

The results text compares the same 163 eligible families at beta = 0 and h ≈ 3.98,
with all 32 proteins present. RMSE measures the difference between predicted and
noise-free assigned TM-scores. Each group's curve is evaluated without refitting
on its own pairs and on omitted between-group pairs, using sequence-estimated
distances. Only fitted groups with both errors available contribute. Group errors
are averaged within each family, then families receive equal weight.

The [paired family values](../reports/publication-assets/tables/separate-group-paired-family-errors.csv)
are exported. Unsplit families have no between-group comparisons, and families
without usable fits cannot supply predictions; neither is counted as zero error.
Figure 9 retains the trees, distance ranges and fitted curves for two illustrative
families. The matched numerical comparison is reported in the results text.

These are truth-based diagnostics, not independent held-out validation: local
error is in-sample and omitted comparisons share proteins with fitted pairs.
The retained [conditional diagnostics](../reports/publication-assets/tables/separate-group-recovery-conditional-diagnostics.csv)
use the same finite-valued families for each mean and its bootstrap interval.
Those broader summaries have metric-specific eligible cohorts and must not be
read as the matched 163-family comparison above.

Additional exported diagnostics evaluate each group's fitted parameters on all
496 true pairwise distances of its original family (the common-domain RMSE),
regardless of the predictor used to fit it. This measures agreement with the
known generating curve over one shared domain, including extrapolation. Parameter
ratios and within-family SDs of log10 ratios describe fitted-group variation;
spread requires at least two measurable group estimates. Their metric-specific
eligible families are recorded and are not extra independent replicates.

## Design and weighting

The [current protocol](focal-family-grouping.md) specifies the cohort and search
scope. This is an exploratory analysis. The older mixed-family checkpoints are
distinguished in [scientific provenance](scientific-provenance.md).

- Mean distances are approximately 0.468, 1.188, 2.432, 3.206, 6.445 and 25.864
  substitutions/site, corresponding to reference expected identities of 70%,
  50%, 35%, 30%, 20% and 10%. Structural halfway distances are 0.1,
  3.981071705534973 and 100 substitutions/site.
- Reuse the focal-family search links, 20 nested draws, 8/16/24/32-protein samples,
  structural noise, clipping and true/sequence predictors from the pooled analysis.
  The identical n=32 sample is counted once. Connectivity uses only retained
  members of that family; there are no background connecting paths.
- Each connected component gets its own fit, with no shared parameters or
  between-group observations. Grouping uses sequence search links, not structural
  or tree truth. A search contains only known relatives, so this experiment
  cannot measure cross-family false joins or specificity.
- At least three pairs and two distinct positive predictor values are needed to
  fit. Initial-rate success tests Ak; whole-curve success tests both A and k,
  each within 25% of truth. Availability alone does not establish accuracy.
- Singletons, inadequate inputs and failed fits remain unsuccessful in recovery
  denominators. Conditional error/spread diagnostics use the eligibility rule above.
- Average groups within each family/draw, then draws and timings within family,
  then families. Protein weighting changes only the first average. Never treat
  all groups across families as independent replicates.
- Pointwise intervals use 2,000 whole-family bootstrap resamples stratified by
  the 18 evolutionary conditions, seed 20260919. Recovery uses all 900 families;
  conditional diagnostics use their metric-specific eligible families.

## Reproduction

Run from the repository root. Restore the saved focal-family grouping and pooled
sampling-recovery artifacts first, or use the
[complete focal-family workflow](focal-family-grouping.md). The default is the current focal-family study; the explicit environment
variable below records that choice. Historical runs require an intentional override.

```bash
export TZE_GROUPING_RESULTS=results/focal_family
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/separate_group_recovery.py --jobs 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/summarize_separate_group_recovery.py
MPLCONFIGDIR=/tmp/tze-mpl python scripts/standardize_report_figures.py --only report_separate_group_recovery
pytest -q tests/test_separate_group_recovery.py tests/test_separate_group_recovery_summary.py
```

The runner validates source hashes, freezes a source snapshot and supports verified
resume. Records are not independent fits or replicates: recurring memberships reuse fits.
The 900 independent families remain the recovery resampling units.

Outputs in `results/focal_family/separate_group_recovery/` include per-family
records, snapshots, audits, family aggregates, summaries, conditional diagnostics,
paired contrasts, full-sample group records and membership-selected examples.
Versioned figures and CSV tables are in
[publication assets](../reports/publication-assets/).

Current figures show illustrative trees/ranges/curves and the
[combined recovery comparison](sampling-recovery.md#rebuild-subsampling).
Use [the catalog](../publication/catalog.json) for numbering. Illustrative families
are selected by membership alone and are not presented as typical. Tree panels
use root distances; curve/range panels use pairwise sequence-estimated distances.

## Scope

This is a correctly specified exponential-curve recovery experiment with assigned
structural scores, known alignment positions for distance estimation and one
search/grouping rule. It does not infer structures, function, natural family
membership or diversity absent from a larger unsampled tree. Groups may cover
similar early parts of a curve rather than successive segments. Extrapolation
success here does not validate extrapolation for misspecified real relationships.

The [current grouping provenance](../publication/grouping-provenance.json) records
fit inputs and summary methods; detailed family audits are in the checkpoint bundle.

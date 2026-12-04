# Reproduce the PPK1 empirical example

This analysis compares sampled proteins with the observed relationship between tree
distance and structural similarity in a fixed PPK1 cohort. The full-cohort curve
is a benchmark, not biological ground truth or a complete natural protein family.

## Inputs and dependencies

The [original PPK1 study](https://thestacks.org/publications/result-ppk1-homology)
archived sequences, an alignment, a gene tree and predicted structures on
[Zenodo](https://zenodo.org/records/8378182). Five additional files come from
the [pinned public study repository](https://github.com/Arcadia-Science/2023-polyphosphate/tree/48e1d904adb0190b766bc2e7e5f2390143749c38). The
[input manifest](evidence/ppk1/input-manifest.json) records exact download URLs,
filenames, sizes, checksums and the original code revision. Download its `files`
entries into `data/experimental/ppk1/source/`, retaining their filenames. The input
audit requires all listed files, including the original reference-comparison files.
The structure archive is fetched separately by the verified download script below.

The FASTA, alignment and tree contain 1,520 matching proteins. Excluding the single
outgroup Q9KZV6 leaves **1,519 Pseudomonadota proteins**, including the original
reference accession A0A369XMZ4. The new analysis compares every unique nonself pair
(1,152,921 pairs); it is not a reference-protein analysis. Distances sum branch
lengths connecting each pair in the original tree. No new tree is inferred.

Use the recorded Python environment and the
[locked MMseqs2 installation](external-tools.md). If you already have a compatible
MMseqs2 build, pass its path to preflight with `--mmseqs /path/to/mmseqs`. Preflight
records the executable's hash and the command it used.

## Install the structure tools

Use Foldseek 10.941cd33 for the structure pilot and standalone TM-align
20220412 for the pilot cross-check and full scoring. Install them in a separate
Conda prefix from the repository root while keeping your analysis Python
environment active.

```sh
conda create --prefix "$PWD/.tools/ppk1-structure" --override-channels \
  -c conda-forge -c bioconda "foldseek=10.941cd33" "tmalign=20220227"
FOLDSEEK="$PWD/.tools/ppk1-structure/bin/foldseek"
TMALIGN="$PWD/.tools/ppk1-structure/bin/TMalign"
"$FOLDSEEK" version
"$TMALIGN" -h
shasum -a 256 "$FOLDSEEK" "$TMALIGN"
```

The Bioconda package labeled `tmalign=20220227` reports `20220412` in
the executable's help. The recorded Intel macOS package builds are
`foldseek=10.941cd33=h0b28073_1` and `tmalign=20220227=h5fa12a8_0`.
Other platform builds have their own executable hashes. Keep the hash and version
reported by your run, and use the pilot to check scores before full scoring.
Upstream sources are available from the
[Foldseek release](https://github.com/steineggerlab/foldseek/releases/tag/10-941cd33)
and the [TM-align download page](https://zhanggroup.org/TM-align/).

The recorded Intel macOS executable SHA-256 values are below.

| Tool | SHA-256 |
| --- | --- |
| Foldseek 10.941cd33 (structure pilot) | `aadaff4896f11a2db883169fa1a564dbb131f60d1eed1d7e78889d808c1623cd` |
| TM-align 20220412 (pilot and full scoring) | `9bfd4d03df7166d064900659e7fa34f738c5288d7f7adbf290554f41e2842c0b` |

The original structure archive has SHA-256
`3d87b4192efc4d1cb059a800c38c7650b1a5811b47548db0f288f2774ee4f024`;
its download URL, size and upstream MD5 are in the input manifest.

## Rebuild from source data

Follow the [input download instructions](#inputs-and-dependencies) and
[install the structure tools](#install-the-structure-tools) first. Run these
commands from the repository root in the shell where you set `FOLDSEEK` and
`TMALIGN` to the executable paths.

```sh
python scripts/audit_ppk1_inputs.py
python scripts/ppk1_all_pairs_preflight.py
python scripts/fetch_ppk1_structures.py
python scripts/ppk1_structure_pilot.py --foldseek "$FOLDSEEK" --tmalign "$TMALIGN"
python scripts/ppk1_all_pairs_scores.py --tmalign "$TMALIGN" --workers 6
```

Input verification writes its audit under `reports/reproduction-runs/` by default;
use `--output` explicitly to update a retained provenance record. A custom scoring
`--output RUN` keeps downstream sampling in `RUN/sampling` and figures in
`RUN/sampling/figures`. Override those locations with `--sampling-output` and
`--figure-output`. Likewise, a custom empirical-sampling `--output RUN` writes its
figures to `RUN/figures`. The default canonical workflow retains the publication
destinations; alternative runs do not replace them implicitly.
Custom figure directories also contain their own `figure-dimensions.json`.

Preflight computes all tree distances, audits fixed full-cohort sequence groups,
and selects a reproducible 32-protein structure pilot. The structure step extracts
and audits all 1,519 models, then checks fast/slow pilot scores and standalone
TM-align agreement. Full scoring checks structure hashes against that audit.
It uses `TM-align -fast`, runs each pair in both orientations and averages the four
reported scores (two full-chain length normalizations per orientation). No further
normalization is applied. Scores are reported to four decimal places. This score
is not interchangeable with the original study's reference-search `alntmscore`.

The full run has completed. Query rows are validated and saved atomically under
`results/ppk1_all_pairs/`; restarting the same command reuses completed rows when
script, input and binary hashes match. A lock prevents concurrent writes to the
same output. Read `status.json` there for progress. By default the runner performs
sampling after scoring. Use `--skip-sampling` to stop after scoring. To rerun from
a different scoring script revision, use a separate output directory.

## Sampling and smoothing

Settings are in [ppk1_empirical_sampling.json](../config/ppk1_empirical_sampling.json).
Seed 20261013 generates 50 random protein orderings. Each repeat uses nested samples
of 10–150 proteins in increments of 10, uniformly without replacement. For every
sample, fit one curve to all sampled pairs and another pooling only within-group
pairs. These are **not separate fits to individual sequence groups**.

Groups are connected components defined once on the full cohort. Qualifying
sequence matches require 80% coverage of both proteins and E-value ≤0.001.
The displayed identity thresholds are 50% and 70%; a 30% control remains in the
numerical outputs. The 50% threshold was chosen after the sequence audit and before
examining full-cohort structural curves; 70% was added after inspecting the 50%
structural results and is exploratory. Subsampling does not rebuild these groups.
Both fitting conditions and all thresholds use the same sampled protein sets.

Fit the benchmark and subsets by local linear regression at 240 equally spaced
positions spanning the full pair-distance range. Tricube weights decrease to zero
at a radius of 30% of that range, held fixed across subsets. An estimate needs at
least three contributing pairs, distances on both sides of the evaluation position
and a nonsingular local fit; otherwise it is missing. The radius is a descriptive
choice, not an optimized or established bandwidth.

## Metrics and interpretation

- **Early slope:** ordinary least-squares slope of the smoothed curve over every
  evaluation position in the fixed interval from minimum distance + 5% of the range
  to minimum + 25%. All positions in that interval must be supported. Report signed
  slopes, absolute differences from the benchmark, and the fraction of all 50 repeats
  with a measurable slope. This is not the simulations' derivative at zero or Ak.
- **Curve RMSE:** compare each sample with the benchmark only where both curves
  exist. No shared positions means undefined error.
- **Distance coverage:** fraction of benchmark-supported evaluation positions also
  supported by the sample. Gaps count as missing; an unsupported sample has zero
  coverage. This is not the fraction of proteins or pairs retained.
- **Group representation:** fraction of all fixed full-cohort groups represented by
  at least one sampled protein, and fraction contributing at least two sampled
  proteins (hence a pair). Denominators include singletons. Neither measure counts
  successfully fitted individual-group curves.

The early interval was chosen after the initial curve analysis, before comparing
slope estimates, without selecting among alternative slope outcomes. Error summaries
use measurable estimates; availability and coverage include every repeat. Medians
and 5th–95th percentiles describe sampling variation, not biological confidence
intervals. Protein pairs and overlapping subsets are not independent biological
replicates. Low error over a short supported interval does not show full-curve recovery.

The interactive curves are pointwise medians across repeats. Contributors may change
with distance; a median needs at least one estimate, a band at least two. The support
heatmaps count contributing repeats from 0 to 50. Dashed benchmark tails mark the
outer 5% of pair distances, a descriptive warning rather than a validated reliability
threshold. PPK1 remains structurally conserved; the smoothed benchmark is approximately
0.89–0.97. Its sparse, smoothing-sensitive tail upturn is not evidence of a biological
reversal, and curve endpoints are not estimates of where structural decline stops.

## Distance-range summary

Run `python scripts/summarize_timing_and_ppk1_range.py` to summarize all unique
tree-distance/TM-score pairs and the saved benchmark without refitting. Restore
`results/ppk1_all_pairs/scores.parquet`,
`results/ppk1_all_pairs_preflight/tree_distances.parquet`, and
`results/ppk1_empirical_sampling/{benchmark_curve.csv,provenance.json}` first;
the small figure-reproduction supplement alone does not contain all these inputs.
The command also requires the [saved simulation fits](sampling-recovery.md#recovery-by-structural-timing).

`results/summary_stats/ppk1_distance_range.csv` reports the maximum and 95th-percentile
distances, raw TM-score minima, and the benchmark at the 95th-percentile distance
(linear interpolation between saved grid points). The last benchmark grid point
is reported at its actual distance, not extrapolated to the maximum pair distance.
Raw pair minima and a smoothed benchmark are distinct quantities. High similarity
over the observed range alone cannot establish a lower bound on h without
assumptions about total decline and the curve model.

## Reuse completed calculations

For the six sampling checkpoints used by figures and exports, see the
[publication bundle instructions](publication-reproduction.md#ppk1-figure-supplement).
Rerunning sampling requires the structural scores and preflight data from the
[source-data workflow](#rebuild-from-source-data).

With the all-pairs scores and preflight results restored:

```sh
MPLCONFIGDIR=/tmp/tze-mpl python scripts/ppk1_empirical_sampling.py
```

This repeats sampling/fitting without structural rescoring. With saved sampling
curves and summaries, regenerate only the figures:

```sh
MPLCONFIGDIR=/tmp/tze-mpl python scripts/ppk1_empirical_sampling.py --figures-only
python scripts/export_interactive_figures.py --ppk1-only
python scripts/export_analysis_assets.py
```

Sampling outputs, accession orderings, curves and provenance are under
`results/ppk1_empirical_sampling/`. Canonical outputs are
`reports/publication-assets/figures/EMPIRICALCURVES.html` and
`EMPIRICALRECOVERY.{png,svg,pdf}`. Group-representation CSVs are also exported in
`reports/publication-assets/tables/`. The HTML is self-contained and performs no
browser fitting or network requests.

**Data availability:** original inputs can be downloaded from the manifest. The
commands above regenerate the source checks, structure audits and pilot tables
under `reports/reproduction-runs/` and `results/`.
The [PPK1 figure supplement](publication-reproduction.md#ppk1-figure-supplement)
provides the saved sampling outputs needed to rebuild the publication figures.
Run the source-data workflow to regenerate the full all-pairs score matrix
and preflight data.

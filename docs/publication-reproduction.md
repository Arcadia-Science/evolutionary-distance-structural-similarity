# Reproduce the study analyses and figures

The repository reproduces the scientific analyses and plot making, including the
13 current report figures (12 main and 1 supplementary) and standalone interactive
versions of INTERACTIVEHEAT, BETAHEATMAPS and EMPIRICALCURVES. Five authored
table snapshots are included alongside the generated numerical exports.

`publication/catalog.json` defines the retained figures and their order. Figure 6's
three views belong to one figure. The default figure rebuild follows this catalog;
obsolete outputs are not recreated. Validation rejects unlisted or missing files
in the canonical figure folder and rejects duplicate working figures. INTROFIG is
written directly to `reports/publication-assets/figures/INTROFIG.{png,svg,pdf}`.

## Setup and saved data

The original figure build used Python 3.13.2 on Intel macOS 15.5, as recorded in
[`build-environment.json`](../publication/build-environment.json). From the root
of a Git clone, create and activate a fresh Python 3.13 environment. Install the analysis
dependency snapshot and the project with the commands below.

```sh
python -m pip install -r publication/requirements-analysis.txt
python -m pip install -e . --no-deps
python -m pip check
```

The snapshot retains the publication's numerical-library versions and includes
later security updates. For exact historical fit replay use the
[artifact-locked environment and build check](numerical-reproducibility.md).

Restore the saved simulation checkpoints listed in `publication/input-manifest.json`
under `results/`. For the complete build, also restore or generate the completed
PPK1 scoring/sampling outputs following [the PPK1 guide](ppk1-empirical-example.md);
the historical simulation release does not include those empirical inputs. The
current input manifest includes all six required empirical checkpoints and their
config and template inputs. Their sizes and SHA-256 hashes identify the exact data
inputs. The simulation bundle includes saved fits, pair data, search and grouping
outputs, frozen control summaries and three machine-generated audit checkpoints
used by the focal-family analysis. Upstream producers
for the required dataset directories are mapped in `publication/checkpoint-producers.json`.
Use their protocols and original seed/environment provenance for simulation replay.

```bash
python scripts/reproduce_publication.py --check-inputs --verify-input-hashes
python scripts/reproduce_publication.py
```

Stages are `analysis`, `figures`, `interactive`, `export`, and `validate`; select
one with `--stage` when prerequisites already exist. The default runs all stages.
Preflight includes the empirical files used by the selected stage. Analysis alone
does not need PPK1; validation checks exported assets without requiring the raw
checkpoint tree. The legacy simulation inventory is conservatively required for
all data-producing stages. Isolated figure/interactive/export stages also check
their already-generated prerequisites for presence; those generated files are not
mistaken for immutable source checkpoints. The interactive stage requires the
BETAHEATMAPS cell table (`results/topology_target_comparison/cells.csv`); if it is
missing, run `python scripts/reproduce_publication.py --stage analysis` before retrying it.
`--verify-input-hashes` checks the
frozen inputs (and, for validation, published asset hashes).
No new simulations, sequence searches or fits are launched. Outputs are regenerated
in place; use a separate checkout and data copy when comparing revisions.

Reproduction freezes the publication assets from Git `HEAD` before running producers
(use `--reference COMMIT` to select another baseline). Each generating stage must
write its expected outputs; an old figure cannot substitute for a skipped generator.
The final comparison checks table layout, identifiers, counts and flags exactly,
and floating values with `rtol=1e-12`, `atol=1e-12`, preserving missing-value patterns.
PNG pixels must match. SVG/HTML comparisons ignore only Matplotlib's randomized IDs
and dates; PDF comparisons check decoded page content, fonts and resources independently
of compression, object ordering and document timestamps. Interactive numerical
payloads use the same float tolerance. Any remaining difference fails the run.
The per-file results are in `reports/reproduction-runs/comparison.json`.

To generate all requested outputs on another platform and inspect the
differences, pass `--allow-output-differences`. The same comparisons run and
mismatches still appear as `differs` in the report. The option allows a run to
finish after a comparison mismatch. Missing inputs or outputs, failed
generators and failed validation still stop the run.

If a run reports `differs`, check the reported stage, reference commit and
file entries. First confirm your inputs with `--check-inputs --verify-input-hashes`
for the same stage and compare `reports/reproduction-runs/environment.json` with
the recorded build environment. Different library builds or rendering backends
can change numerical values or figure pixels. Inspect the reported CSV fields
and values, and compare a changed figure with its numerical exports when
available. Changed identifiers, counts, missing values or missing outputs
warrant investigation. A strict run exits at the first mismatching stage.

Export writes `reports/reproduction-runs/candidate-manifest.json`; it does not replace
the published reference manifest. After intentionally changing publication outputs
and reviewing the differences, `python scripts/export_analysis_assets.py --update-reference`
refreshes the reference hashes for a new commit. This is an authoring operation,
not a reproduction check.

- Analysis rebuilds paired comparisons, distance-spread summaries, beta
  contrasts, distance distributions and sampling/group recovery summaries.
- Static figure generators are registered in `scripts/standardize_report_figures.py`.
- Standalone interactive figures are built directly from saved data, the
  templates in `scripts/figure_templates/` and the shared fixed-aspect
  stylesheet `fixed-aspect.css`.
- `scripts/export_analysis_assets.py` records candidate figure checksums and exports
  numerical data using `publication/asset-sources.json`. It does not copy figures.
  Five authored publication tables remain tracked snapshots.
- Validation rejects unlisted figure/table files and checks export hashes, resolved data
  placeholders, offline interactive resources and each interactive figure's declared
  fixed aspect ratio. Dimension/layout records are
  in `reports/figure-dimensions.json`.

Numerical results go to `results/`; all publication figures are generated directly
in `reports/publication-assets/figures/`. PNG, SVG and PDF are alternative formats
of each static view. Interactive figures have one standalone HTML file each.
Run logs, commands, source hashes and environment
records go to `reports/reproduction-runs/`. Current publication figures, numerical
CSV exports, authored tables and standalone interactive figures are tracked so
readers can use completed results without rebuilding them. Run logs remain ignored. Export directories are created on demand when rebuilding.
See the [figure catalog](../publication/catalog.json) for every plot generator.

## Data bundle

Download the [simulation checkpoints](https://github.com/Arcadia-Science/evolutionary-distance-structural-similarity/releases/tag/checkpoints-2026-10-15)
from the public GitHub release. Its archives and checksums are available without
signing in. The 229 MB archive contains 2,744 simulation checkpoint files and
their historical input manifest.

Download the archive and its `.sha256` file from the release page to
`reports/reproduction-runs/`. If you're already signed in to the GitHub CLI,
the first two commands below fetch both files. Run the checksum, extraction
and rebuild commands from the repository root after either download method.

```bash
mkdir -p reports/reproduction-runs
gh release download checkpoints-2026-10-15 \
  --repo Arcadia-Science/evolutionary-distance-structural-similarity \
  --pattern 'publication-checkpoints-2026-10-15.tar.gz*' \
  --dir reports/reproduction-runs
(cd reports/reproduction-runs && shasum -a 256 -c publication-checkpoints-2026-10-15.tar.gz.sha256)
tar --exclude=publication/input-manifest.json -xzf reports/reproduction-runs/publication-checkpoints-2026-10-15.tar.gz
python scripts/reproduce_publication.py --stage analysis --check-inputs --verify-input-hashes
python scripts/reproduce_publication.py --stage analysis
```

The data-only release tag points to the initial publication snapshot. Extract
into a clean checkout. The command above restores data while preserving the
checkout's input manifest. The archive includes a historical manifest whose
source-template hashes predate later figure changes. Keep the bundled manifest
separately when auditing the original simulation run.
The download URL, size and checksum are recorded in [`data-bundle.json`](../publication/data-bundle.json).

### PPK1 figure supplement

The full figure and export build also needs six saved PPK1 sampling files.
Download the supplement from the same checkpoint release as the simulation bundle.
Its checksum is recorded in [`ppk1-data-bundle.json`](../publication/ppk1-data-bundle.json).
The [PPK1 source-data workflow](ppk1-empirical-example.md#rebuild-from-source-data)
documents scoring and empirical fitting.

Download the supplement and its `.sha256` file from the release page to
`reports/reproduction-runs/`, or use the first two commands below with an
authenticated GitHub CLI. From the repository root, verify the supplement,
restore its files, and run the full build.

```sh
mkdir -p reports/reproduction-runs
gh release download checkpoints-2026-10-15 \
  --repo Arcadia-Science/evolutionary-distance-structural-similarity \
  --pattern 'ppk1-publication-checkpoints-2026-11-12.tar.gz*' \
  --dir reports/reproduction-runs
(cd reports/reproduction-runs && shasum -a 256 -c ppk1-publication-checkpoints-2026-11-12.tar.gz.sha256)
tar --exclude=publication/input-manifest.json -xzf reports/reproduction-runs/ppk1-publication-checkpoints-2026-11-12.tar.gz
python scripts/reproduce_publication.py --check-inputs --verify-input-hashes
python scripts/reproduce_publication.py
```

To package the verified checkpoints yourself:

```bash
python scripts/package_publication_data.py /path/to/publication-checkpoints.tar.gz
# Or just the six empirical files missing from the historical simulation release:
python scripts/package_publication_data.py /path/to/ppk1-checkpoints.tar.gz --component ppk1
```

This verifies saved-result hashes before creating an archive and refuses to
replace an existing file. Archives in `reports/reproduction-runs/` are Git-ignored.
Both modes emit a SHA-256 sidecar. Member order, timestamps, ownership and gzip
headers are fixed, so unchanged inputs produce byte-identical archives. The default
now includes the empirical checkpoints; the historical release is not overwritten.
Use `--record-inputs` only when intentionally updating the verified input inventory.

## Verification and limits

The current asset inventory contains 13 figures, five authored tables and 45
computed CSV exports. Verify the inputs with `--check-inputs --verify-input-hashes`,
then use the stage commands above to regenerate outputs and compare them against
the immutable Git reference. Run-specific results are written under
`reports/reproduction-runs/`.
Workflow tests cover missing/changed inputs, catalog coverage, archive round-trip,
overwrite protection and exclusion of report generation. Rebuilding from checkpoints
does not rerun original simulations or sequence searches. Byte-identical
vector/interactive files are not promised:
PDF metadata/object ordering and SVG/embedded-SVG dates and generated IDs may vary.
Historical simulation replay must follow the original seed
policy, external-tool lock and correction records, not merely the plotting environment.

## Within-family grouping experiment

`publication/grouping-dataset.json` selects the current focal-only dataset. Each
of 900 independent 32-protein families is searched against itself; no unrelated
sequences are generated or searched. Six mean distances are crossed with three
beta values and 50 replicates. Three structural relationships reuse each family.

Standalone grouping scripts default to `results/focal_family`. Their run instructions
also set `TZE_GROUPING_RESULTS=results/focal_family` explicitly to record the choice.
Historical analyses require an explicit override, such as
`TZE_GROUPING_RESULTS=results` or `TZE_GROUPING_RESULTS=results/identity_expansion`.
The publication workflow always uses `publication/grouping-dataset.json`, overriding
any inherited `TZE_GROUPING_RESULTS` value. The compact
[grouping provenance](../publication/grouping-provenance.json) records current fit
and summary methods; detailed audits are restored with the checkpoints. Earlier
mixed-family protocols are described in [checkpoint protocols](checkpoint-protocols.md).

`python scripts/run_focal_family_study.py --jobs 6` reproduces simulation, searches,
independent audits, nested sampling, recovery fits, summaries and plot previews.
See [focal-family-grouping.md](focal-family-grouping.md). The runner needs the
Python environment and locked MMseqs2 binary, but no historical mixed-family
results. Historical workflows remain archived provenance, not the current design.
Group membership is exported as `tables/focal-family-groups.csv`.

### Matched structural-noise controls

`python scripts/report_noise_sensitivity.py` regenerates `reports/publication-assets/figures/NOISE.{svg,pdf,png}` and `results/noise_sensitivity/{recovery,paired_changes}.csv` from `results/matched_controls/fits.parquet`. This step is included in the figures stage. It uses all six saved conditions, preserves family pairing and performs no simulations or refitting. Recovery intervals are pointwise Wilson intervals. Paired-change intervals resample whole families within each condition with a fixed seed and 10,000 draws.

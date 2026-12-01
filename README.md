# Evolutionary distance and structural similarity

Code for studying how evolutionary sampling, sequence grouping and distance
estimation affect recovery of protein sequence–structure relationships.
The simulations evolve sequences on trees and assign structural scores from known
curves. The PPK1 analysis compares sampled proteins with a fitted full-cohort curve.
Both are conditional benchmarks. The empirical curve is an observed reference, and
the simulated individual-family parameter intervals under-cover the known values.

## Install and test

Use Python 3.12 or later.

```sh
python -m pip install -e ".[dev]" "ruff==0.4.8"
python -m pytest -q -m "not slow and not reproducibility"
ruff check .
ruff format --check .
```

## Reproduce the study

| Goal | Inputs and instructions |
| --- | --- |
| Rebuild the simulation analysis | Restore the [simulation checkpoints](docs/publication-reproduction.md#data-bundle), then run `python scripts/reproduce_publication.py --stage analysis`. |
| Rebuild all figures and numerical exports | Restore the simulation checkpoints and the [PPK1 figure supplement](docs/publication-reproduction.md#ppk1-figure-supplement), then follow the [full rebuild instructions](docs/publication-reproduction.md). |
| Run the full PPK1 analysis from source | The [input manifest](docs/evidence/ppk1/input-manifest.json) lists files and checksums from [Zenodo record 8378182](https://zenodo.org/records/8378182) and the [pinned public Arcadia-Science/2023-polyphosphate revision](https://github.com/Arcadia-Science/2023-polyphosphate/tree/48e1d904adb0190b766bc2e7e5f2390143749c38). Follow the [PPK1 scoring workflow](docs/ppk1-empirical-example.md#rebuild-from-source-data). |

Browse the [publication figures and tables](reports/publication-assets/) directly in
the checkout. The [checkpoint release](https://github.com/Arcadia-Science/evolutionary-distance-structural-similarity/releases/tag/checkpoints-2026-10-15)
provides both bundles and their checksums.

The [simulation methods](docs/simulation-methods.md) explain the tree and sequence
models, structural curves, estimators and recovery criteria. For new focal-family
simulations and searches, follow the [focal-family protocol](docs/focal-family-grouping.md)
and [MMseqs2 setup](docs/external-tools.md). Exact historical fit replay also requires
the [numerical-build lock](docs/numerical-reproducibility.md). See the
[documentation index](docs/README.md) for the remaining protocols and provenance.

The code is available under the [MIT License](LICENSE). The vendored fonts include
their [SIL Open Font Licenses](reports/assets/fonts/).

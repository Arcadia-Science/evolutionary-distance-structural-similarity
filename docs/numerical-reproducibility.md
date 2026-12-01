# Numerical builds and exact replay

Exact replay of historical simulations and fits requires the original numerical
build, including its BLAS backend. The README and `environment.yml` installations
are development environments. To rebuild figures and analyses from saved checkpoints
without refitting, use [publication reproduction](publication-reproduction.md).

## Historical fit replay on macOS x86_64

`publication/conda-replay-osx-64.lock` pins the original Python 3.13.2 / NumPy 2.3.5
dependencies by artifact hash, retaining the OpenBLAS 0.3.30 NumPy build. Install
the analysis packages afterward, then verify the loaded numerical build:

```sh
conda create --prefix .venv/replay --file publication/conda-replay-osx-64.lock --yes
conda activate .venv/replay
python -m pip install -r publication/requirements-analysis.txt
python -m pip install -e . --no-deps
python -m pip check
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/check_numerical_environment.py --require-reference
python -m pip install pytest pytest-xdist
pytest -q tests/test_numerical_environment.py -m reproducibility
```

Use this environment for the from-source commands in the
[simulation protocol](simulation-methods.md) and
[focal-family protocol](focal-family-grouping.md). The lock is for macOS x86_64
(Intel, or an x86_64 Python under Rosetta). It is not a Linux or native arm64 lock.
Use this historical environment for isolated replay.

The verifier compares the loaded build signature with the original signature in
`publication/numerical-build-osx-64.json`. The published record masks build-time
filesystem paths and preserves that signature. Installation prefixes and runtime
thread counts are excluded from the signature. Apply the thread settings above.
A different CPU, operating system or numerical build needs separate replay validation.

## Why versions alone are insufficient

The macOS x86_64 pip NumPy 2.3.5 wheel uses Apple Accelerate instead of the historical
OpenBLAS build. Weakly identified parameter estimates and boundary flags can differ
between these builds even when reported SSE and recovery verdicts agree.

`tests/data/ou_profile_flat_minimum.json` preserves a ten-observation regression case.
The historical regression checks every fit field exactly in the reference build
and skips other builds. Same-session determinism or matching aggregate recovery
rates does not establish historical parameter-level reproduction.

## Provenance and resuming

New checkpoint and fitting manifests record numerical build identity. Changed or
missing identities prevent reuse; use fresh outputs for another build or old
manifests. Published checkpoints remain valid inputs for analysis/figure reproduction.
Run `python scripts/check_numerical_environment.py` without `--require-reference`
to inspect another environment.

# Analysis and figure reproducibility

This directory contains the figure catalog, input checksums, numerical-build
records and checkpoint bundle metadata. See the
[reproduction guide](../docs/publication-reproduction.md) for setup and commands.

The simulation bundle includes three machine-generated audit JSON checkpoints
under `results/focal_family/`. They record automated checks for grouping,
pooled sampling recovery and separate-group recovery, and the analysis uses them
as inputs. New rebuilds write their verification results to the ignored
`reports/reproduction-runs/` directory.

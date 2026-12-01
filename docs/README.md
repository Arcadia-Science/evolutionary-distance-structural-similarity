# Reproduction documentation

Start with [publication reproduction](publication-reproduction.md) to restore
checkpoints and regenerate the figures and numerical outputs.

| Document | Purpose |
| --- | --- |
| [Numerical replay setup](numerical-reproducibility.md) | Exact historical environment, build checks and checkpoint reuse |
| [Simulation methods](simulation-methods.md) | Dense-grid design, recovery statistics, seeds and saved controls |
| [Focal-family grouping](focal-family-grouping.md) | Current 900-family simulation/search pipeline |
| [Sampling recovery](sampling-recovery.md) | Pooled fits, paired losses and SUBSAMPLING generation |
| [Separate-group recovery](separate-group-recovery.md) | Group denominators, fitting availability and prediction errors |
| [PPK1 empirical example](ppk1-empirical-example.md) | Input retrieval, structural scoring, sampling, metrics and availability limits |
| [External tools](external-tools.md) | Verified MMseqs2 installation and execution requirements |
| [Figure generation](publication-dimensions.md) | Palette, fonts, dimensions, exports and validation |
| [Scientific provenance](scientific-provenance.md) | Corrections, seed compatibility and replay limitations |
| [Checkpoint protocols](checkpoint-protocols.md) | Completed historical experiments and locations of exact replay records |

[The machine-readable figure catalog](../publication/catalog.json) maps publication
labels to generators. [Publication assets](../reports/publication-assets/)
contain the canonical figures and reusable numerical tables. The
[PPK1 input manifest](evidence/ppk1/input-manifest.json) supplies download URLs and
checksums used by the source-data workflow. Run-specific audits and diagnostics
are generated under `results/` or `reports/reproduction-runs/` and are not documentation.

This repository starts with the publication snapshot. Historical source paths
in immutable manifests refer to earlier revisions retained in the development
archive. The guides here describe the current methods and checkpoint workflows.
When resuming a historical run, use the original version of its protocol from
the development archive. Producers fingerprint these specifications as inputs.

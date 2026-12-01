# Completed historical checkpoint experiments

These experiments provide context for the saved results. The publication
[rebuild](publication-reproduction.md) consumes verified checkpoints. The current
[focal-family study](focal-family-grouping.md) uses a separate 900-family dataset.

## Mixed-family pilot

The feasibility pilot used 45 collections across three evolutionary distances
and three beta values. Each collection contained one target and nine independently
simulated background families. The pilot checked sequence-search output and
connected-component grouping before the larger confirmation study.

## Mixed-family confirmation

The confirmation study used 450 independent collections at the same nine conditions.
It measured recovery of target-family pairs, false joins with background families
and retained structural-score variance. Pilot and confirmation used separate seeds.

## Six-distance mixed-family expansion

The expansion crossed the [six identity anchors](focal-family-grouping.md#distance-anchors-and-seeds)
with three beta values and used 50 collections per condition. Each collection
still included nine background families. The current focal-only study retained
the focal seed streams and searched each family independently.

## Boundary extension

The boundary study refit the dense observations with wider rate bounds and
extended both the mean-distance and structural-timing axes. It used shared
families and noise where appropriate and measured recovery at the evaluated edges.

## Boundary follow-up

The follow-up evaluated one additional early structural-timing level and
examined sequence saturation and the weak structural signal at deep distances.
These checks describe the evaluated settings of the simulation model.

## Interval diagnosis

The interval study used the saved precision-probe families to test whether
a held-out mean bias correction could explain slope-interval undercoverage.
Coverage remained below nominal in the diagnostic settings.

## Replay records

The [checkpoint producer map](../publication/checkpoint-producers.json) lists
the recorded scripts and inputs. The full historical protocol and original
source revisions are retained in the private development repository,
`Arcadia-Science/2026-twilight-zone-explorer`. At its revision `dbbc799`, the
full `docs/checkpoint-protocols.md` has SHA-256
`93dec2f0b8e438513f0ec494993ebbbada90f57d84a29f143eb2e10dff9b4553`.
Some older checkpoints fingerprint protocol files. For exact replay or resuming
those runs, use their original source and protocol from that archive. Use a fresh
output directory for runs from the publication snapshot.

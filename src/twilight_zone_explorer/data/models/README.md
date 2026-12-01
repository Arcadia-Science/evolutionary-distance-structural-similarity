# Vendored substitution models

Empirical amino-acid exchangeability matrices in PAML format, used by
`substitution.build_Q`. Each file holds 190 lower-triangular exchangeabilities followed
by 20 stationary frequencies, in PAML amino-acid order `A R N D C Q E G H I L K M F P S T W Y V`.

`biopython` ships scoring matrices (BLOSUM, PAM, JONES) but **no instantaneous rate
matrices**, so these must be vendored rather than imported.

| file | model | source |
|---|---|---|
| `wag.paml` | WAG | Whelan & Goldman (2001) *MBE* 18:691-699 |

## Adding LG or JTT

Drop `lg.paml` / `jtt.paml` in this directory in the same format and they load with no
code change -- `build_Q` resolves `matrix` to `<name>.paml` case-insensitively.

LG is the spec's nominal default (Le & Gascuel 2008, *MBE* 25:1307-1320); the file is
distributed with IQ-TREE, PAML and RAxML. Until it is added here, `WAG` is the working
default. WAG and LG differ modestly for this study's purposes -- both give an identity
floor `sum(pi^2)` near 0.06 and near-identical reliability crossings -- but the
substituted default is recorded in every run's provenance, so it is never silent.

# External tools and reproducibility

MMseqs2 is required for the current within-family sequence searches and PPK1 grouping. Native
sequence simulation and reanalysis of existing results do not require it.

## Exact installation

The tracked [external-tools.lock.json](../external-tools.lock.json) pins:

- MMseqs2 version/commit: `d401e78c2d18a822cdb1527d7464a043f6035a15`.
- Version-specific upstream archives for macOS (Intel and Apple Silicon) and
  x86-64 Linux with SSE4.1.
- SHA-256 checksums of each archive and executable.

After creating and activating the Python environment in
[environment.yml](../environment.yml), run from the repository root:

```sh
python scripts/install_external_tools.py
python scripts/install_external_tools.py --check
python scripts/check_mmseqs.py
export PATH="$PWD/.tools/mmseqs/bin:$PATH"
mmseqs version
```

The installer selects the archive for the current platform. It downloads only
when the binary and cached archive are absent, rejects
checksum/version mismatches, and extracts with Python's safe data filter. It writes
`.tools/installed.json`. Binaries and archives are ignored by Git; the lock and
installer are tracked. Supplying the matching cached archive permits offline
installation. No system packages or shell startup files are modified.

The Conda YAML references this extra setup step. Use a separate checkout or
`.tools/` directory when switching platforms, since the executable path is
shared. Exact historical fits require the
[Intel macOS numerical lock](numerical-reproducibility.md).

## Verify the installation

`install_external_tools.py --check` verifies the locked executable. The search smoke test
uses two identical 300-residue sequences and one independent random sequence;
it checks recovery of the identical pair, numeric identity/coverage of 1, and no
cross-hit to that negative fixture at the declared settings.

The smoke test stores its input, output, log and `verification.json` under
`results/mmseqs_install_check/`. The JSON records the exact command, selected
artifact, lock and input/output hashes, platform, Python version and relevant
package versions.
This is an installation/output-format check, not evidence of biological specificity.

## Benchmark contract

Use the pinned binary path explicitly in benchmark subprocesses and run the
installer's `--check` before execution. Every new benchmark manifest must include:

- External-tool lock hash, version and binary hash.
- Full command, relevant settings, input FASTA hash and output hashes.
- Source/config fingerprints, scientific seed policy and actual package versions.
- Exit status, runtime and failed or missing outputs.

Do not reuse results after changing the tool, input or settings unless all recorded
execution signatures match. New native simulations use `scientific_v1`; old saved
families retain their recorded legacy replay configuration.

The current simulation searches each 32-protein family against itself, using
`--alignment-mode 3 --cov-mode 0 --threads 1 --max-seqs 1000`, 30% identity,
80% coverage of both proteins, E-value 0.001 and sensitivity 7.5. Saved fields are
`query,target,fident,qcov,tcov`; non-hit proteins remain singletons. These are
benchmark choices, not universal family boundaries. See
[focal-family grouping](focal-family-grouping.md) for the experiment and
[PPK1](ppk1-empirical-example.md) for its different identity thresholds and additional
Foldseek/TM-align dependencies. Historical mixed-family search specifications are
in [checkpoint protocols](checkpoint-protocols.md).

The matched subset-search check uses the same pinned binary and flags in fresh
scratch directories. Run `TZE_GROUPING_RESULTS=results/focal_family python scripts/sampling_search_rerun.py`
without an existing output directory, or use the complete focal-family runner.
Per-search statuses preserve commands, input/output hashes, exit codes and runtime.

Upstream reference: [MMseqs2 installation and search documentation](https://github.com/soedinglab/MMseqs2).
The installed executable's help is the version-specific reference for its flags.

For an independent IQ-TREE comparison, install `iqtree=2.3.*` separately from
Bioconda. The workflows here use the native simulator.

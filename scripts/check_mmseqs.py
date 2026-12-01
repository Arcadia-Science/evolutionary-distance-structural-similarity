"""Installation smoke check, not a scientific benchmark of discovery performance."""

import hashlib
import json
import platform
import random
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/install_external_tools.py"), "--check"],
        check=True,
        capture_output=True,
    )
    dest = ROOT / "results/mmseqs_install_check"
    dest.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260914)
    first, other = ("".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=300)) for _ in range(2))
    fasta = dest / "input.fasta"
    fasta.write_text(f">p0\n{first}\n>p1\n{first}\n>p2\n{other}\n")
    output = dest / "hits.tsv"
    with tempfile.TemporaryDirectory(prefix="search-", dir=dest) as scratch:
        command = [
            str(ROOT / ".tools/mmseqs/bin/mmseqs"),
            "easy-search",
            str(fasta),
            str(fasta),
            str(output),
            scratch,
            "--threads",
            "1",
            "-s",
            "7.5",
            "--max-seqs",
            "1000",
            "-e",
            "0.001",
            "--min-seq-id",
            "0.3",
            "-c",
            "0.8",
            "--cov-mode",
            "0",
            "--alignment-mode",
            "3",
            "--format-output",
            "query,target,fident,qcov,tcov",
        ]
        with (dest / "run.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    hits = [line.split("\t") for line in output.read_text().splitlines()]
    positive = [r for r in hits if {r[0], r[1]} == {"p0", "p1"}]
    assert positive and all(all(float(v) == 1 for v in r[2:]) for r in positive)
    assert not any(r[0] != r[1] and "p2" in r[:2] for r in hits)
    checks = dict(
        status="passed",
        purpose="binary execution and output semantics only",
        command=command,
        tool=json.loads((ROOT / "external-tools.lock.json").read_text())["mmseqs2"],
        input_sha256=hashlib.sha256(fasta.read_bytes()).hexdigest(),
        output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        python=sys.version,
        platform=platform.platform(),
        packages={p: version(p) for p in ["numpy", "scipy", "pandas", "pyarrow", "biopython"]},
        identical_pair_found=True,
        unrelated_fixture_hit=False,
    )
    (dest / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(
        "MMseqs2 smoke check passed: identical pair recovered; identity/coverage fields verified."
    )


if __name__ == "__main__":
    main()

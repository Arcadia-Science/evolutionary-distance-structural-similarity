"""Install or verify the exact external binary declared in external-tools.lock.json."""

import argparse
import hashlib
import json
import platform
import subprocess
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path.name}: expected {expected}, got {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify without downloading or extracting"
    )
    args = parser.parse_args()
    lock_path = ROOT / "external-tools.lock.json"
    spec = json.loads(lock_path.read_text())["mmseqs2"]
    if platform.system() != spec["platform"] or platform.machine() not in spec["architectures"]:
        raise SystemExit(
            "This lock pins the macOS universal build. Add a separately verified platform "
            "artifact to the lock before running this benchmark elsewhere."
        )
    binary = ROOT / spec["binary_path"]
    if not binary.exists():
        if args.check:
            raise SystemExit(
                "MMseqs2 is absent. Run python scripts/install_external_tools.py first."
            )
        folder = ROOT / ".tools"
        folder.mkdir(exist_ok=True)
        archive = folder / spec["archive_filename"]
        if not archive.exists():
            temporary = archive.with_suffix(".download")
            urllib.request.urlretrieve(spec["archive_url"], temporary)
            verify(temporary, spec["archive_sha256"])
            temporary.replace(archive)
        verify(archive, spec["archive_sha256"])
        with tarfile.open(archive) as bundle:
            bundle.extractall(folder, filter="data")
    verify(binary, spec["binary_sha256"])
    version = subprocess.check_output([str(binary), "version"], text=True).strip()
    if version != spec["version"]:
        raise ValueError(f"MMseqs2 version mismatch: {version}")
    record = dict(
        tool="MMseqs2",
        version=version,
        binary_path=spec["binary_path"],
        binary_sha256=spec["binary_sha256"],
        archive_url=spec["archive_url"],
        archive_sha256=spec["archive_sha256"],
        system=platform.system(),
        architecture=platform.machine(),
        lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
    )
    if not args.check:
        (ROOT / ".tools/installed.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

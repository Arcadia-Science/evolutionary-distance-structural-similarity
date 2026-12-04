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


def select_artifact(artifacts, system, architecture):
    for artifact in artifacts:
        if system == artifact["platform"] and architecture in artifact["architectures"]:
            return artifact
    supported = ", ".join(
        f"{artifact['platform']} ({', '.join(artifact['architectures'])})" for artifact in artifacts
    )
    raise SystemExit(
        f"No locked MMseqs2 build for {system} {architecture}. Supported: {supported}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify without downloading or extracting"
    )
    args = parser.parse_args()
    lock_path = ROOT / "external-tools.lock.json"
    lock_bytes = lock_path.read_bytes()
    spec = json.loads(lock_bytes)["mmseqs2"]
    system = platform.system()
    architecture = platform.machine()
    artifact = select_artifact(spec["artifacts"], system, architecture)
    binary = ROOT / spec["binary_path"]
    if not binary.exists():
        if args.check:
            raise SystemExit(
                "MMseqs2 is absent. Run python scripts/install_external_tools.py first."
            )
        folder = ROOT / ".tools"
        folder.mkdir(exist_ok=True)
        archive = folder / artifact["archive_filename"]
        if not archive.exists():
            temporary = archive.with_suffix(".download")
            urllib.request.urlretrieve(artifact["archive_url"], temporary)
            verify(temporary, artifact["archive_sha256"])
            temporary.replace(archive)
        verify(archive, artifact["archive_sha256"])
        with tarfile.open(archive) as bundle:
            bundle.extractall(folder, filter="data")
    verify(binary, artifact["binary_sha256"])
    version = subprocess.check_output([str(binary), "version"], text=True).strip()
    if version != spec["version"]:
        raise ValueError(f"MMseqs2 version mismatch: {version}")
    record = dict(
        tool="MMseqs2",
        version=version,
        binary_path=spec["binary_path"],
        binary_sha256=artifact["binary_sha256"],
        archive_url=artifact["archive_url"],
        archive_sha256=artifact["archive_sha256"],
        system=system,
        architecture=architecture,
        lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
    )
    if not args.check:
        (ROOT / ".tools/installed.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

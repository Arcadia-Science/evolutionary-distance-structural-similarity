"""Package the exact saved-result checkpoint files listed by the publication build."""

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "destination", type=Path, help="New .tar.gz file; existing files are never overwritten"
    )
    p.add_argument(
        "--component",
        choices=["all", "ppk1"],
        default="all",
        help="All verified checkpoints, or the empirical supplement to the historical release",
    )
    args = p.parse_args()
    rows = [
        r
        for r in json.loads((ROOT / "publication/input-manifest.json").read_text())["files"]
        if r["path"].startswith("results/")
        and (args.component == "all" or r["path"].startswith("results/ppk1_"))
    ]
    if not rows:
        p.error("No checkpoint files selected")
    checksum_path = args.destination.with_suffix(args.destination.suffix + ".sha256")
    if checksum_path.exists() and not args.destination.exists():
        p.error(f"Checksum sidecar already exists: {checksum_path}")
    for row in rows:
        source = ROOT / row["path"]
        h = hashlib.sha256()
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != row["sha256"]:
            p.error(f"Input changed since verified build: {source}")

    def reproducible_metadata(info):
        info.mtime = 0
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mode = 0o644
        return info

    with args.destination.open("xb") as output:
        with gzip.GzipFile(fileobj=output, mode="wb", filename="", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for row in sorted(rows, key=lambda r: r["path"]):
                    archive.add(
                        ROOT / row["path"],
                        arcname=row["path"],
                        recursive=False,
                        filter=reproducible_metadata,
                    )
                archive.add(
                    ROOT / "publication/input-manifest.json",
                    arcname="publication/input-manifest.json",
                    filter=reproducible_metadata,
                )
    with args.destination.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    checksum_path.write_text(f"{checksum}  {args.destination.name}\n")
    print(f"Packaged {len(rows)} checked checkpoint files in {args.destination}")


if __name__ == "__main__":
    main()

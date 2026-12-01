"""Retrieve the pinned PPK1 archive in resumable, verified byte ranges."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/api/files/0313ae5f-9876-4683-bace-1e419e2cb91d/ppk1_structures.tar.gz"


def digest(path, algorithm="md5"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "docs/evidence/ppk1/input-manifest.json").read_text())
    entry = next(
        x for x in manifest["deferred_inputs"] if x["filename"] == "ppk1_structures.tar.gz"
    )
    total = entry["size"]
    expected = entry["checksum"].removeprefix("md5:")
    directory = ROOT / "data/experimental/ppk1/source"
    final = directory / entry["filename"]
    if final.exists():
        if final.stat().st_size != total or digest(final) != expected:
            raise ValueError("Existing archive does not match the pinned checksum")
        print("Archive already verified", flush=True)
        return
    chunks = directory / "structure-download-chunks"
    chunks.mkdir(exist_ok=True)
    plan_path = chunks / "plan.json"
    prefix = directory / (entry["filename"] + ".part")
    if not plan_path.exists():
        start = prefix.stat().st_size if prefix.exists() else 0
        if start > total:
            raise ValueError("Partial archive is larger than the expected archive")
        plan_path.write_text(json.dumps(dict(prefix_bytes=start, total_bytes=total)) + "\n")
    plan = json.loads(plan_path.read_text())
    start = plan["prefix_bytes"]
    if plan["total_bytes"] != total or (start and prefix.stat().st_size != start):
        raise ValueError("Partial archive changed after the download plan was created")

    def fetch(bounds):
        lo, hi = bounds
        dest = chunks / f"{lo}-{hi}.bin"
        header = dest.with_suffix(".headers")

        def complete():
            if not dest.exists() or dest.stat().st_size != hi - lo + 1 or not header.exists():
                return False
            ranges = re.findall(
                r"content-range:\s*bytes (\d+)-(\d+)/(\d+)", header.read_text().lower()
            )
            return bool(ranges) and tuple(map(int, ranges[-1])) == (lo, hi, total)

        if not complete():
            subprocess.run(
                [
                    "curl",
                    "-L",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "3",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "300",
                    "--range",
                    f"{lo}-{hi}",
                    "--dump-header",
                    str(header),
                    URL,
                    "-o",
                    str(dest),
                ],
                check=True,
            )
            if not complete():
                raise ValueError(f"Incorrect range response for {lo}-{hi}")
        return dest

    block = 16 * 1024**2
    ranges = [(lo, min(lo + block, total) - 1) for lo in range(start, total, block)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, bounds) for bounds in ranges]
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f"Verified range {n}/{len(ranges)}", flush=True)
    assembled = final.with_suffix(".assembling")
    with assembled.open("wb") as output:
        if start:
            with prefix.open("rb") as source:
                shutil.copyfileobj(source, output)
        for lo, hi in ranges:
            with (chunks / f"{lo}-{hi}.bin").open("rb") as source:
                shutil.copyfileobj(source, output)
    if assembled.stat().st_size != total or digest(assembled) != expected:
        raise ValueError("Completed archive fails pinned size or MD5 verification")
    assembled.replace(final)
    print(f"Verified original archive: {final}", flush=True)


if __name__ == "__main__":
    main()

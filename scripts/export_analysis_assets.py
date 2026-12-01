"""Refresh canonical figure checksums and export numerical datasets."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "reports/publication-assets"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(*, update_reference=False):
    manifest = json.loads((DEST / "manifest.json").read_text())
    for figure in manifest["figures"]:
        for row in figure["files"]:
            target = DEST / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            assert target.is_file(), target
            if target.suffix == ".svg":
                target.write_text(
                    "\n".join(line.rstrip() for line in target.read_text().splitlines()) + "\n"
                )
            row["sha256"] = digest(target)
    sources = json.loads((ROOT / "publication/asset-sources.json").read_text())["additional_data"]
    for row in manifest["additional_data"]:
        target = DEST / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / sources[row["path"]], target)
        row["sha256"] = digest(target)
    # Authored publication tables are existing snapshots, not regenerated report text.
    # This is a run manifest, never the expected publication reference.
    output = Path(
        os.environ.get(
            "TZE_PUBLICATION_MANIFEST", ROOT / "reports/reproduction-runs/candidate-manifest.json"
        )
    )
    if update_reference:
        output = DEST / "manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Exported {len(manifest['figures'])} figures and {len(sources)} numerical datasets; "
        "no report generated."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update-reference",
        action="store_true",
        help="Intentionally accept current assets as a new publication reference",
    )
    main(update_reference=parser.parse_args().update_reference)

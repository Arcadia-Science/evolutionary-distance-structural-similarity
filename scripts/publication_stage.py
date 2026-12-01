"""Run one publication stage and record repository file reads/writes."""

import json
import os
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
log = Path(sys.argv[1])
script = sys.argv[2]
arguments = sys.argv[3:]
events = []


def audit(event, args):
    if event != "open" or not isinstance(args[0], str | bytes):
        return
    path = Path(os.fsdecode(args[0])).absolute()
    try:
        name = str(path.relative_to(root))
    except ValueError:
        return
    if name.startswith(".local-report-archive/") and not (
        args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
    ):
        raise RuntimeError("Scientific reproduction must not read the private report")
    if not name.startswith(
        (
            "results/",
            "config/",
            "reports/assets/",
            "reports/publication-assets/figures/",
            "reports/publication-assets/tables/",
            "publication/reports/",
            "scripts/figure_templates/",
        )
    ):
        return
    flags = args[2]
    writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
    events.append(["write" if writing else "read", name])


sys.addaudithook(audit)
sys.path.insert(0, str(root / "scripts"))
sys.path.insert(0, str((root / script).parent))
sys.argv = [script, *arguments]
try:
    runpy.run_path(str(root / script), run_name="__main__")
finally:
    log.write_text(json.dumps(events))

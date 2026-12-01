"""Select a grouping experiment without overwriting historical checkpoints.

The default is the current focal-family study. Set TZE_GROUPING_RESULTS explicitly
to replay a historical experiment (for example, results or results/identity_expansion).
"""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("TZE_GROUPING_RESULTS", str(ROOT / "results/focal_family"))).resolve()
SOURCE = BASE / (
    "focal_family_grouping" if BASE.name.startswith("focal_family") else "mixed_family_confirmation"
)
NESTED = BASE / "nested_sampling"
POOLED = BASE / "sampling_recovery"
SEPARATE = BASE / "separate_group_recovery"


def design_counts():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    cfg = manifest["config"]
    cells = len(cfg["tree_axes"]["beta"]) * len(cfg["tree_axes"]["mean_pw_distance"])
    replicates = cfg["runtime"]["replicates"]
    assert manifest["planned_collections"] == cells * replicates
    return cells, replicates, cells * replicates

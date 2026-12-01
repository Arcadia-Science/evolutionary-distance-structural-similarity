"""The documented dense-design prerequisites work without historical pilot data."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_documented_dense_prerequisites_work_without_pilot(tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OPENBLAS_NUM_THREADS="1")
    for name, arguments in [
        ("study_design", []),
        ("dense_core", ["--check-design"]),
        ("dense_topology", ["--check-design"]),
    ]:
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / f"{name}.py"), *arguments],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    grid = pd.read_csv(tmp_path / "results/study_design/proposed_core_grid.csv")
    assert len(grid) == 256
    assert not grid.duplicated(["depth_index", "half_index"]).any()
    np.testing.assert_allclose(grid.mean_pw_distance.unique(), np.geomspace(0.03, 120, 16))
    assert sorted(p.name for p in (tmp_path / "results").iterdir()) == ["study_design"]

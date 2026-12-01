"""Describe loaded numerical builds, or require the recorded historical replay build."""

import argparse
import json
from pathlib import Path

from twilight_zone_explorer.numerical_environment import (
    numerical_environment,
    require_numerical_environment,
)

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-reference", action="store_true")
    args = parser.parse_args()
    if args.require_reference:
        expected = json.loads((ROOT / "publication/numerical-build-osx-64.json").read_text())
        require_numerical_environment(expected)
    print(json.dumps(numerical_environment(), indent=2))


if __name__ == "__main__":
    main()

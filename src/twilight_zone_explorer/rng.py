"""Deterministic seed derivation (spec §7).

Every stochastic step gets its own stream, keyed by ``(config_hash, cell_id, replicate,
stage)``. Per-stage streams are not a nicety: the number of RNG draws in
``trees.build_topology`` depends on the topology that gets drawn, so a single shared
stream would make any change to the recursion perturb every downstream draw. Never share
a Generator across parallel jobs -- construct it inside the worker from a derived seed.
"""

from hashlib import blake2b
from typing import Literal

import numpy as np

Stage = Literal["topology", "ages", "clock", "sequences", "structure_noise", "bootstrap"]

STAGES: tuple[str, ...] = (
    "topology",
    "ages",
    "clock",
    "sequences",
    "structure_noise",
    "bootstrap",
)

# numpy's SeedSequence takes uint32-ish entropy; AliSim (optional path) needs < 2**31.
_SEED_MODULUS = 2**31 - 1


def derive_seed(config_hash: str, cell_id: int, replicate: int, stage: str) -> int:
    """Derive a reproducible non-negative seed < 2**31 - 1 for one stochastic step.

    ``stage`` is required, and must be one of :data:`STAGES` -- a typo would silently
    create a *different* stream rather than reusing the intended one, which is exactly
    the class of bug that makes a run irreproducible in a way nobody notices.
    """
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    payload = f"{config_hash}|{cell_id}|{replicate}|{stage}".encode()
    digest = blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") % _SEED_MODULUS


def spawn(config_hash: str, cell_id: int, replicate: int, stage: str) -> np.random.Generator:
    """Return a fresh Generator for one stochastic step. Call this inside the worker."""
    return np.random.default_rng(derive_seed(config_hash, cell_id, replicate, stage))

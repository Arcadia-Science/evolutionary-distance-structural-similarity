"""Locate a real family on the surface and return a go/no-go (spec §6.9, Phase 4)."""


def tree_characteristics(msa_path, tree_path=None) -> dict:  # pragma: no cover
    """Observable axes for a real family, matching the surface's own axes.

    Critically, axis A here must be **mean pairwise patristic distance**, the same
    quantity the surface is built on -- using root-to-tip would misplace real families.
    """
    raise NotImplementedError("Phase 4")


def locate_on_surface(characteristics, surface) -> dict:  # pragma: no cover
    raise NotImplementedError("Phase 4")


def diagnose(msa_path, tree_path, surface, cfg) -> dict:  # pragma: no cover
    raise NotImplementedError("Phase 4")

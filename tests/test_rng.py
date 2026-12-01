import pytest

from twilight_zone_explorer.rng import STAGES, derive_seed, spawn


def test_deterministic():
    assert derive_seed("abc", 1, 2, "topology") == derive_seed("abc", 1, 2, "topology")


def test_distinct_across_every_coordinate():
    base = derive_seed("abc", 1, 2, "topology")
    assert derive_seed("abd", 1, 2, "topology") != base
    assert derive_seed("abc", 2, 2, "topology") != base
    assert derive_seed("abc", 1, 3, "topology") != base
    assert derive_seed("abc", 1, 2, "sequences") != base


def test_all_stages_give_distinct_streams():
    """Per-stage streams keep a change in one stage from perturbing every other."""
    seeds = {derive_seed("h", 0, 0, s) for s in STAGES}
    assert len(seeds) == len(STAGES)


def test_unknown_stage_raises():
    """A typo must fail loudly, not silently open a different stream."""
    with pytest.raises(ValueError, match="unknown stage"):
        derive_seed("abc", 1, 2, "topolgy")


def test_seed_in_range():
    for c in range(5):
        for r in range(5):
            s = derive_seed("hash", c, r, "clock")
            assert 0 <= s < 2**31 - 1


def test_spawn_reproduces():
    assert spawn("h", 0, 0, "ages").random() == spawn("h", 0, 0, "ages").random()

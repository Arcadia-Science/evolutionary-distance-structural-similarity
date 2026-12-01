import numpy as np
import pytest

from twilight_zone_explorer.sequence_grouping import search_components


def test_direction_duplicates_transitivity_and_missing_hits():
    groups, edges = search_components(
        ["a", "b", "c", "d"],
        "b\ta\t0.3\t0.8\t0.8\na\tb\t0.3\t0.8\t0.8\n" "b\tc\t0.5\t1\t1\nc\td\t0.9\t1\t0.799\n",
    )
    assert edges == [(0, 1), (1, 2)]
    assert groups[0] == groups[2] != groups[3]
    singleton, edges = search_components(["a", "b"], "")
    assert len(set(singleton)) == 2 and not edges


@pytest.mark.parametrize("line", ["x\ta\t1\t1\t1", "a\tb\tnan\t1\t1", "a\tb\t40\t1\t1"])
def test_invalid_results_fail_closed(line):
    with pytest.raises(ValueError):
        search_components(["a", "b"], line)


def test_input_order_cannot_change_membership():
    text = "a\tb\t0.4\t1\t1\nb\tc\t0.5\t1\t1"
    first, _ = search_components(["a", "b", "c", "d"], text)
    second, _ = search_components(["d", "c", "b", "a"], text)
    assert np.array_equal(first[:, None] == first, second[::-1, None] == second[::-1])

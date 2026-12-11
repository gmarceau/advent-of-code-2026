import sys

import pytest
from immutables import Map
from plumbum import local

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402
from day07_forward import generations, newly_located, part1_worklist_cost, waiting_on  # noqa: E402
from day07_rules import parse  # noqa: E402

EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def test_newly_located() -> None:
    assert dict(newly_located(EXAMPLE, Map())) == {
        "A": Point(10606, 13707),
        "E": Point(10379, 13888),
        "F": Point(9960, 13817),
    }
    # A name already known is not located again.
    assert "A" not in dict(newly_located(EXAMPLE, Map({"A": Point(0, 0)})))



def test_waiting_on() -> None:
    data = parse("""Z is between X and Y
X is +1,+1 from X
Y is at 1,2""")
    waiting = waiting_on(data)
    assert dict(waiting) == {"X": (data[0], data[1]), "Y": (data[0],)}  # X waits on itself once


def test_waiting_on_hub() -> None:
    # One hub name, with a few thousand dependents.
    data = parse("\n".join(["HUB is at 0,0", *(f"N{i} is +1,+0 from HUB" for i in range(3000))]))
    waiting = waiting_on(data)
    # Every dependent waits on the hub, in the input's order.
    assert waiting["HUB"] == data[1:]


def test_generations() -> None:
    first, second, *rest = generations(EXAMPLE)
    # The first generation checks only the three `at`s.
    assert first.known == first.fresh == Map(
        {"A": Point(10606, 13707), "E": Point(10379, 13888), "F": Point(9960, 13817)}
    )
    assert first.cost == 3
    # It queues what waits on A, E or F: B, D and SHOVEL.
    assert set(first.pending) == {EXAMPLE[1], EXAMPLE[7], EXAMPLE[5]}
    # Checking those three locates only B: D still lacks B, and SHOVEL lacks C.
    assert dict(second.fresh) == {"B": Point(10623, 13546)}
    assert second.cost == 3 + 3
    # D, then C, then SHOVEL; G is never located, and the stream ends.
    assert [list(generation.fresh) for generation in rest] == [["D"], ["C"], ["SHOVEL"]]


def test_part1_worklist_cost_example() -> None:
    assert part1_worklist_cost(EXAMPLE) == ("10185,13797", 3 + 3 + 1 + 1 + 1)


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_worklist_cost_input() -> None:
    data = parse(INPUT_FILE.read())
    answer, cost = part1_worklist_cost(data)
    assert answer == "18916,12073"
    # It stops at the target, before checking every instruction.
    assert cost < len(data)

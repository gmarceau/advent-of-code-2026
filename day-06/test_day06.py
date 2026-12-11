import sys

import pytest
from immutables import Map
from plumbum import local

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402
from day06 import (  # noqa: E402
    build_graph,
    distances,
    lay_out,
    layers,
    numbered_layers,
    parse,
    part1,
    part2,
    wires,
)

EXAMPLE = parse((HERE / "example.txt").read())
GRAPH = build_graph(EXAMPLE)
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def test_parse() -> None:
    assert EXAMPLE == (
        (7, (8,)),
        (6, (9, 8)),
        (1, (4, 6)),
        (5, (7, 6, 2)),
        (9, (2, 4)),
        (3, (1,)),
        (8, (3,)),
    )


def test_build_graph() -> None:
    # 4--9--2
    # |  |  |
    # 1--6--5
    # |  |  |
    # 3--8--7
    assert GRAPH == Map(
        {
            1: frozenset({3, 4, 6}),
            2: frozenset({5, 9}),
            3: frozenset({1, 8}),
            4: frozenset({1, 9}),
            5: frozenset({2, 6, 7}),
            6: frozenset({1, 5, 8, 9}),
            7: frozenset({5, 8}),
            8: frozenset({3, 6, 7}),
            9: frozenset({2, 4, 6}),
        }
    )


def test_layers() -> None:
    assert list(layers(GRAPH, 7)) == [{7}, {5, 8}, {2, 3, 6}, {1, 9}, {4}]


def test_numbered_layers() -> None:
    assert list(numbered_layers(GRAPH, 3))[:3] == [
        (0, frozenset({3})),
        (1, frozenset({1, 8})),
        (2, frozenset({4, 6, 7})),
    ]


def test_part1_example() -> None:
    assert part1(EXAMPLE) == 6


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_input() -> None:
    assert part1(parse(INPUT_FILE.read())) == 930  # accepted


def test_distances() -> None:
    assert distances(GRAPH, 7) == Map({7: 0, 5: 1, 8: 1, 2: 2, 3: 2, 6: 2, 1: 3, 9: 3, 4: 4})


def test_lay_out() -> None:
    layout = lay_out(GRAPH)
    assert set(layout.values()) == {Point(x, y) for x in range(3) for y in range(3)}
    for light, other in wires(EXAMPLE):
        step = layout[light] - layout[other]
        assert abs(step.x) + abs(step.y) == 1


def test_part2_example() -> None:
    anchors = Map({1: Point(11, 20), 2: Point(10, 22), 3: Point(12, 20)})
    assert part2(EXAMPLE, anchors, light=7) == "12,22"


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part2_input() -> None:
    assert part2(parse(INPUT_FILE.read())) == "32,44"  # accepted

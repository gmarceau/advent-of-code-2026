import pytest
from immutables import Map
from plumbum import local

from day06 import build_graph, layers, numbered_layers, parse, part1, part2

HERE = local.path(__file__).dirname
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
    assert part1(parse(INPUT_FILE.read())) == 930  # not yet submitted


@pytest.mark.skip(reason="part 2 not revealed yet")
def test_part2_example() -> None:
    assert part2(EXAMPLE) == 0

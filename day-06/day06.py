"""Advent of Code 2026, Day 6: Obscured Airfield. See problem.md."""

from collections.abc import Iterable, Iterator
from functools import reduce

import pydash as _
from immutables import Map
from plumbum import LocalPath, cli, local
from triefocals import at, merge

HERE = local.path(__file__).dirname

Line = tuple[int, tuple[int, ...]]  # a light, and the lights listed after its dash
Manual = tuple[Line, ...]
Graph = Map[int, frozenset[int]]
Set = Map[int, bool]  # a persistent set


def parse_line(line: str) -> Line:
    light, others = line.split("-")
    return int(light), tuple(int(other) for other in others.split(","))


def parse(text: str | bytes) -> Manual:
    """The manual, line by line: `5-7,6,2` becomes `(5, (7, 6, 2))`."""
    return tuple(parse_line(line) for line in str(text).splitlines())


def wires(manual: Manual) -> Iterator[tuple[int, int]]:
    """Every wire the manual lists, once in each direction."""
    for light, others in manual:
        for other in others:
            yield light, other
            yield other, light


def connect(graph: Graph, wire: tuple[int, int]) -> Graph:
    light, other = wire
    return (at(graph) / light).update(lambda wired: wired | {other}, default=frozenset())


def build_graph(manual: Manual) -> Graph:
    """Undirected adjacency: light ID -> IDs of the lights wired to it."""
    empty: Graph = Map()
    return reduce(connect, wires(manual), empty)


def layers(graph: Graph, start: int) -> Iterator[frozenset[int]]:
    """Breadth-first layers: the lights 0, 1, 2, ... wires away from `start`."""
    seen: Set = Map()
    frontier = frozenset({start})
    while frontier:
        yield frontier
        seen = merge(seen, Map((light, True) for light in frontier))
        frontier = frozenset(n for light in frontier for n in graph[light] if n not in seen)


def numbered_layers(graph: Graph, start: int) -> Iterator[tuple[int, frozenset[int]]]:
    """The layers around `start`, each paired with its depth.

    The depth is the number of wires between `start` and every light of the
    layer: `(0, {start})`, then `(1, the lights wired to start)`, and so on.
    The stream is lazy, so a search stops at the first layer it needs.
    """
    return enumerate(layers(graph, start))


def is_corner(graph: Graph, light: int) -> bool:
    return len(graph[light]) == 2


def corners_among(graph: Graph, lights: Iterable[int]) -> Iterator[int]:
    """The corners among `lights`, found lazily."""
    return (light for light in lights if is_corner(graph, light))


def middle(graph: Graph) -> int:
    # Start from any corner of the grid.
    first_corner = next(corners_among(graph, graph))
    # Walk out from it until a ring reaches another corner. In a grid, wires
    # count the Manhattan distance, so that ring is the diagonal joining the
    # two neighbouring corners, and the center lies on it.
    diagonal_depth, diagonal, next_corner = next(
        (depth, ring, corner)
        for depth, ring in numbered_layers(graph, first_corner)
        for corner in corners_among(graph, ring - {first_corner})
    )
    # The ring at the same depth around that neighbouring corner is the other diagonal.
    other_diagonal = _.nth(layers(graph, next_corner), diagonal_depth)
    assert other_diagonal is not None
    # The two diagonals cross at exactly one light: the center.
    (center,) = diagonal & other_diagonal
    return center


def part1(data: Manual) -> int:
    return middle(build_graph(data))


def part2(data: Manual) -> int:
    raise NotImplementedError


class Day06(cli.Application):
    """Solve Day 6 for INPUT_FILE (default: input.txt next to this script)."""

    @cli.positional(cli.ExistingFile)
    def main(self, input_file: LocalPath = HERE / "input.txt") -> None:
        data = parse(input_file.read())
        print("Part 1:", part1(data))
        try:
            print("Part 2:", part2(data))
        except NotImplementedError:
            print("Part 2: not implemented")


if __name__ == "__main__":
    Day06.run()

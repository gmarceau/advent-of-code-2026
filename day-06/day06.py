"""Advent of Code 2026, Day 6: Obscured Airfield. See problem.md."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Point:
    x: int
    y: int

    def __add__(self, other: Point) -> Point:
        return Point(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Point) -> Point:
        return Point(self.x - other.x, self.y - other.y)


Layout = Map[int, Point]  # light -> its coordinates

# Where the lighting system's method puts lights 1, 2 and 3.
ANCHORS: Layout = Map({1: Point(47, 30), 2: Point(29, 59), 3: Point(56, 35)})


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


def distances(graph: Graph, start: int) -> Map[int, int]:
    """The number of wires from `start` to every light."""
    return Map((light, depth) for depth, ring in numbered_layers(graph, start) for light in ring)


def neighbouring_corner(graph: Graph, corner: int) -> tuple[int, int]:
    """The nearest other corner, with the number of wires to it: one side of the grid."""
    return next(
        (depth, other)
        for depth, ring in numbered_layers(graph, corner)
        for other in corners_among(graph, ring - {corner})
    )


def middle(graph: Graph) -> int:
    # Start from any corner of the grid, and find a neighbouring corner one side away.
    first_corner = next(corners_among(graph, graph))
    side, next_corner = neighbouring_corner(graph, first_corner)
    # In a grid, wires count the Manhattan distance, so the lights one side
    # away from a corner form the diagonal joining its two neighbouring
    # corners. The center lies on the diagonals of both corners.
    diagonal = _.nth(layers(graph, first_corner), side)
    other_diagonal = _.nth(layers(graph, next_corner), side)
    assert diagonal is not None and other_diagonal is not None
    # The two diagonals cross at exactly one light: the center.
    (center,) = diagonal & other_diagonal
    return center


def lay_out(graph: Graph) -> Layout:
    """Coordinates for every light, in some orientation of the grid."""
    # Put a corner at the origin, and its neighbouring corner up the y axis.
    origin = next(corners_among(graph, graph))
    side, corner = neighbouring_corner(graph, origin)
    # A light at (x, y) is x + y wires from the origin, and x + (side - y)
    # wires from the other corner. Solve those two for x and y.
    from_origin = distances(graph, origin)
    from_corner = distances(graph, corner)

    def position(light: int) -> Point:
        here, there = from_origin[light], from_corner[light]
        return Point((here + there - side) // 2, (here - there + side) // 2)

    return Map((light, position(light)) for light in graph)


# The eight ways to flip and turn a square.
Symmetry = Callable[[Point], Point]
SYMMETRIES: tuple[Symmetry, ...] = (
    lambda p: Point(p.x, p.y),  # as it is
    lambda p: Point(-p.y, p.x),  # a quarter turn
    lambda p: Point(-p.x, -p.y),  # a half turn
    lambda p: Point(p.y, -p.x),  # three quarter turns
    lambda p: Point(p.x, -p.y),  # flipped, then each of the turns
    lambda p: Point(p.y, p.x),
    lambda p: Point(-p.x, p.y),
    lambda p: Point(-p.y, -p.x),
)


def turn_and_shift(layout: Layout, symmetry: Symmetry, anchors: Layout) -> Layout:
    """The layout flipped and turned by `symmetry`, then shifted so one anchor lands."""
    # Flip and turn every light about the origin. The shape of the grid is
    # unchanged; only its orientation is.
    turned = Map((light, symmetry(point)) for light, point in layout.items())
    # Any one anchor will do to pin the position: take the first.
    anchor, target = next(iter(anchors.items()))
    # The shift is how far that anchor still is from where it must go.
    shift = target - turned[anchor]
    # Slide the whole grid by that shift, which puts that anchor on its target.
    return Map((light, point + shift) for light, point in turned.items())


def orient(layout: Layout, anchors: Layout) -> Layout:
    """The one placement of the layout that puts every anchor light on its coordinates."""
    # Each of the eight symmetries gives a placement where one anchor lands.
    placements = (turn_and_shift(layout, symmetry, anchors) for symmetry in SYMMETRIES)
    # The other anchors land only when the orientation is the right one. The
    # placements are built lazily, so the search stops at the first that fits.
    return next(
        placement
        for placement in placements
        if all(placement[light] == point for light, point in anchors.items())
    )


def part1(data: Manual) -> int:
    return middle(build_graph(data))


def part2(data: Manual, anchors: Layout = ANCHORS, light: int = 2026) -> str:
    # Give every light coordinates from the wiring alone, in some orientation.
    layout = lay_out(build_graph(data))
    # Flip, turn and shift that layout onto the anchors, then find the light.
    point = orient(layout, anchors)[light]
    return f"{point.x},{point.y}"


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

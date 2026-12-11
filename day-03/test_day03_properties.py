"""Property tests for Day 3: both part 2 algorithms against a brute-force
oracle, and the symmetries that any square count must respect."""

from itertools import combinations, permutations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from unittest.mock import patch

from day03 import SOLVERS, Plan, Trees, part1, part2, part2_planned, transpose
from day03_dense import part2_dense
from day03_sparse import part2_sparse

MAX_SIDE = 10
MAX_LONG_SIDE = 24


@st.composite
def maps(draw: st.DrawFn, max_side: int = MAX_SIDE) -> tuple[int, Trees]:
    """An n x n map and its trees, from empty to full."""
    n = draw(st.integers(1, max_side))
    cells = st.tuples(st.integers(0, n - 1), st.integers(0, n - 1))
    return n, draw(st.sets(cells, max_size=n * n))


@st.composite
def dense_maps(draw: st.DrawFn) -> tuple[int, Trees]:
    """An n x n map where each cell is a tree with a drawn probability, so
    that crowded maps, where squares are plentiful, come up often."""
    n = draw(st.integers(1, MAX_SIDE))
    density = draw(st.floats(0.5, 1.0))
    flips = draw(st.lists(st.floats(0, 1), min_size=n * n, max_size=n * n))
    return n, {(i // n, i % n) for i, f in enumerate(flips) if f < density}


any_map = st.one_of(maps(), dense_maps())


@st.composite
def maps_of_any_density(draw: st.DrawFn) -> Trees:
    """A map of up to 12 x 12 with each cell a tree at a drawn density from
    1% to 100%, so that each of the three algorithms has maps it suits."""
    height, width = draw(st.integers(1, 12)), draw(st.integers(1, 12))
    density = draw(st.floats(0.01, 1.0))
    cells = height * width
    flips = draw(st.lists(st.floats(0, 1), min_size=cells, max_size=cells))
    return {divmod(i, width) for i, f in enumerate(flips) if f < density}


@st.composite
def small_maps(draw: st.DrawFn) -> Trees:
    """At most 14 trees (1001 sets of four), crowded enough for squares."""
    n = draw(st.integers(1, 6))
    cells = st.tuples(st.integers(0, n - 1), st.integers(0, n - 1))
    return draw(st.sets(cells, max_size=14))


@st.composite
def long_maps(draw: st.DrawFn) -> Trees:
    """A map at least twice as long one way as the other, wide or tall, with
    about half of its cells planted."""
    short = draw(st.integers(1, 5))
    long = draw(st.integers(2 * short, MAX_LONG_SIDE))
    height, width = draw(st.sampled_from([(short, long), (long, short)]))
    cells = height * width
    planted = draw(st.lists(st.booleans(), min_size=cells, max_size=cells))
    return {divmod(i, width) for i, tree in enumerate(planted) if tree}


type Point = tuple[int, int]


def has_clockwise_square_on(trees: Trees, p: Point, q: Point) -> bool:
    """Whether the square on the clockwise side of the edge p -> q has trees
    at its other two corners."""
    (r1, c1), (r2, c2) = p, q
    dr, dc = r2 - r1, c2 - c1
    return {(r1 + dc, c1 - dr), (r2 + dc, c2 - dr)} <= trees


def brute_force_squares(trees: Trees) -> int:
    """Every ordered pair of trees as an edge, with the square on its
    clockwise side. Each square has four edges, so it is counted four times.
    Shares no code with day03."""
    edges = sum(has_clockwise_square_on(trees, p, q) for p, q in permutations(trees, 2))
    assert edges % 4 == 0
    return edges // 4


def is_square(four: tuple[Point, ...]) -> bool:
    """Whether four points are the corners of a square: of their six squared
    distances, the four smallest are equal sides and the other two are equal
    diagonals twice as long."""
    d = sorted(
        (r1 - r2) ** 2 + (c1 - c2) ** 2
        for (r1, c1), (r2, c2) in combinations(four, 2)
    )
    return 0 < d[0] == d[1] == d[2] == d[3] and d[4] == d[5] == 2 * d[0]


def four_tree_squares(trees: Trees) -> int:
    """Every set of four trees, kept when it is a square. Uses no vectors or
    turns at all, so it checks the quarter-turn idea that the other counts
    share."""
    return sum(is_square(four) for four in combinations(trees, 4))


def brute_force_aligned(trees: Trees) -> int:
    """Every tree as the top-left corner of a grid-aligned square, with every
    side that fits between the top and bottom trees. Shares no code with
    day03."""
    rows = {r for r, _ in trees}
    tallest = max(rows, default=0) - min(rows, default=0)
    return sum(
        {(r, c + k), (r + k, c), (r + k, c + k)} <= trees
        for r, c in trees
        for k in range(1, tallest + 1)
    )


def rotated(n: int, trees: Trees) -> Trees:
    """The map turned a quarter turn, still inside the n x n square."""
    return {(c, n - 1 - r) for r, c in trees}


def mirrored(n: int, trees: Trees) -> Trees:
    return {(r, n - 1 - c) for r, c in trees}


@given(any_map)
def test_sparse_matches_brute_force(m: tuple[int, Trees]) -> None:
    _, trees = m
    assert part2_sparse(trees) == brute_force_squares(trees)


@given(small_maps())
def test_all_versions_match_four_tree_check(trees: Trees) -> None:
    squares = four_tree_squares(trees)
    assert part2_sparse(trees) == squares
    assert part2_dense(trees) == squares
    assert brute_force_squares(trees) == squares


@given(long_maps())
def test_wide_and_tall_maps_match_brute_force(trees: Trees) -> None:
    squares = brute_force_squares(trees)
    assert part2_sparse(trees) == squares
    assert part2_dense(trees) == squares
    assert part1(trees) == brute_force_aligned(trees)


@given(any_map)
def test_dense_matches_sparse(m: tuple[int, Trees]) -> None:
    _, trees = m
    assert part2_dense(trees) == part2_sparse(trees)


@given(any_map)
def test_part2_matches_sparse(m: tuple[int, Trees]) -> None:
    _, trees = m
    assert part2(trees) == part2_sparse(trees)


@given(maps_of_any_density())
def test_part2_matches_sparse_at_any_density(trees: Trees) -> None:
    assert part2(trees) == part2_sparse(trees)


@given(maps_of_any_density(), st.sampled_from(sorted(SOLVERS)), st.booleans())
def test_part2_matches_sparse_whichever_plan(
    trees: Trees, algorithm: str, transposed: bool
) -> None:
    # The plan forced, so every algorithm and orientation runs through
    # part2_planned.
    plan = Plan(algorithm, 1, 0.0, transposed)
    with patch("day03.plan_part2", return_value=plan):
        assert part2_planned(trees) == part2_sparse(trees)


@given(st.one_of(any_map.map(lambda m: m[1]), long_maps()))
def test_transposing_keeps_the_part2_count(trees: Trees) -> None:
    assert part2(trees) == part2(transpose(trees)) == part2_sparse(trees)


@given(any_map)
def test_part1_matches_brute_force(m: tuple[int, Trees]) -> None:
    _, trees = m
    assert part1(trees) == brute_force_aligned(trees)


@given(any_map)
def test_aligned_squares_are_among_all_squares(m: tuple[int, Trees]) -> None:
    _, trees = m
    assert part1(trees) <= part2(trees)


@given(any_map)
def test_rotating_the_map_keeps_the_counts(m: tuple[int, Trees]) -> None:
    n, trees = m
    turned = rotated(n, trees)
    assert part1(turned) == part1(trees)
    assert part2_sparse(turned) == part2_sparse(trees)
    assert part2_dense(turned) == part2_dense(trees)


@given(any_map)
def test_mirroring_the_map_keeps_the_counts(m: tuple[int, Trees]) -> None:
    n, trees = m
    flipped = mirrored(n, trees)
    assert part1(flipped) == part1(trees)
    assert part2_sparse(flipped) == part2_sparse(trees)
    assert part2_dense(flipped) == part2_dense(trees)


offsets = st.integers(0, 2 * MAX_SIDE)  # Trees are never negative


@given(any_map, offsets, offsets)
def test_moving_the_trees_keeps_the_counts(
    m: tuple[int, Trees], down: int, right: int
) -> None:
    _, trees = m
    moved = {(r + down, c + right) for r, c in trees}
    assert part1(moved) == part1(trees)
    assert part2_sparse(moved) == part2_sparse(trees)
    assert part2_dense(moved) == part2_dense(trees)
    assert part2(moved) == part2(trees)
    assert brute_force_aligned(moved) == brute_force_aligned(trees)


@given(maps(), st.data())
def test_planting_a_tree_never_removes_a_square(
    m: tuple[int, Trees], data: st.DataObject
) -> None:
    n, trees = m
    tree = data.draw(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)))
    assert part2_sparse(trees | {tree}) >= part2_sparse(trees)
    assert part2_dense(trees | {tree}) >= part2_dense(trees)


@given(st.integers(1, 12))
def test_full_map(n: int) -> None:
    # A square spanning s rows and columns fits in (n - s)^2 places, and s
    # distinct squares (one per edge vector with dr + dc = s) span s.
    full = {(r, c) for r in range(n) for c in range(n)}
    assert part2_sparse(full) == part2_dense(full)
    assert part2_dense(full) == sum(s * (n - s) ** 2 for s in range(1, n))
    assert part1(full) == sum((n - k) ** 2 for k in range(1, n))


@pytest.mark.parametrize(
    "height, width", [(1, 30), (30, 1), (2, 30), (30, 2), (5, 17), (17, 5)]
)
def test_full_wide_or_tall_map(height: int, width: int) -> None:
    # As test_full_map, but only squares spanning less than the short side fit.
    full = {(r, c) for r in range(height) for c in range(width)}
    spans = range(1, min(height, width))
    squares = sum(s * (height - s) * (width - s) for s in spans)
    assert part2_sparse(full) == squares
    assert part2_dense(full) == squares
    assert part1(full) == sum((height - k) * (width - k) for k in spans)

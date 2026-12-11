"""The pair engine and the complement solver against brute force: every square
anchored at a row, enumerated by its (c, a, b) with no pairs at all."""

from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from day03 import Trees
from day03_complement import part2_complement
from day03_pairs import (
    corner_count,
    fitting_squares,
    full_squares,
    marked,
    squares_by_marked_corners,
)
from day03_sparse import part2_sparse
from test_day03_properties import (
    any_map,
    brute_force_squares,
    long_maps,
    mirrored,
    rotated,
    small_maps,
)

type Corners = list[tuple[int, int]]


def anchored_squares(height: int, width: int, r: int) -> list[Corners]:
    """The corners T, R, B, L of every square anchored at row r that fits the
    map, from every (c, a, b), checked corner by corner."""
    squares = (
        [(r, c), (r + a, c + b), (r + a + b, c + b - a), (r + b, c - a)]
        for c in range(width)
        for a in range(height)
        for b in range(1, width)
    )
    return [
        sq for sq in squares if all(0 <= y < height and 0 <= x < width for y, x in sq)
    ]


@st.composite
def marked_maps(draw: st.DrawFn) -> tuple[int, int, Trees]:
    """An h x w map, up to 8 x 8, and its marked cells, at any density."""
    height, width = draw(st.integers(1, 8)), draw(st.integers(1, 8))
    density = draw(st.floats(0, 1))
    flips = draw(st.lists(st.floats(0, 1), min_size=height * width, max_size=height * width))
    cells = {divmod(i, width) for i, f in enumerate(flips) if f < density}
    return height, width, cells


@st.composite
def nearly_full_maps(draw: st.DrawFn) -> Trees:
    """An h x w map, up to 10 x 10, with at least 80% trees, its extent pinned
    to h x w by trees at (h - 1, 0) and (0, w - 1)."""
    height, width = draw(st.integers(1, 10)), draw(st.integers(1, 10))
    density = draw(st.floats(0.8, 1))
    flips = draw(st.lists(st.floats(0, 1), min_size=height * width, max_size=height * width))
    trees = {divmod(i, width) for i, f in enumerate(flips) if f < density}
    return trees | {(height - 1, 0), (0, width - 1)}


@pytest.mark.parametrize("height", range(1, 13))
@pytest.mark.parametrize("width", range(1, 13))
def test_fitting_squares_on_full_maps(height: int, width: int) -> None:
    full = {(r, c) for r in range(height) for c in range(width)}
    total = sum(fitting_squares(height, width, r) for r in range(height))
    assert total == sum(s * (height - s) * (width - s) for s in range(1, min(height, width)))
    assert total == part2_sparse(full)


@given(marked_maps())
def test_each_row_matches_brute_force(m: tuple[int, int, Trees]) -> None:
    height, width, cells = m
    engine = marked(cells, height, width)
    for r in range(height):
        squares = anchored_squares(height, width, r)
        corners = [sum(p in cells for p in sq) for sq in squares]
        assert fitting_squares(height, width, r) == len(squares)
        assert corner_count(engine, r) == sum(corners)
        two_or_more = Counter(k for k in corners if k >= 2)
        assert dict(squares_by_marked_corners(engine, r)) == two_or_more
        assert full_squares(engine, r) == two_or_more[4]


@given(marked_maps())
def test_corner_count_matches_brute_force_by_cell(m: tuple[int, int, Trees]) -> None:
    """Each cell's own corner count, summed over the rows: the squares that fit
    with that cell as a corner."""
    height, width, _ = m
    for cell in {(r, c) for r in range(height) for c in range(width)}:
        engine = marked({cell}, height, width)
        expected = sum(
            cell in sq for r in range(height) for sq in anchored_squares(height, width, r)
        )
        assert sum(corner_count(engine, r) for r in range(height)) == expected


@given(any_map)
def test_full_squares_by_row_sum_to_sparse(m: tuple[int, Trees]) -> None:
    _, trees = m
    height = max((r for r, _ in trees), default=-1) + 1
    width = max((c for _, c in trees), default=-1) + 1
    engine = marked(trees, height, width)
    assert sum(full_squares(engine, r) for r in range(height)) == part2_sparse(trees)


@given(nearly_full_maps())
def test_complement_matches_sparse_and_brute_force(trees: Trees) -> None:
    squares = brute_force_squares(trees)
    assert part2_complement(trees) == squares
    assert part2_sparse(trees) == squares


@given(st.one_of(any_map.map(lambda m: m[1]), small_maps(), long_maps()))
def test_complement_matches_sparse_at_any_density(trees: Trees) -> None:
    assert part2_complement(trees) == part2_sparse(trees)


@pytest.mark.parametrize("height", range(1, 9))
@pytest.mark.parametrize("width", range(1, 9))
def test_complement_on_full_and_empty_maps(height: int, width: int) -> None:
    full = {(r, c) for r in range(height) for c in range(width)}
    assert part2_complement(full) == part2_sparse(full)
    pins = {(height - 1, 0), (0, width - 1)}  # all holes but the extent's pins
    assert part2_complement(pins) == part2_sparse(pins)


@given(any_map)
def test_complement_keeps_the_count_rotated_and_mirrored(m: tuple[int, Trees]) -> None:
    n, trees = m
    count = part2_complement(trees)
    assert part2_complement(rotated(n, trees)) == count
    assert part2_complement(mirrored(n, trees)) == count

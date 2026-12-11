"""Day 3 part 2, sparse: try every pair of trees as a square's edge."""

from __future__ import annotations

from typing import TYPE_CHECKING

from day03_grid import columns_by_row, extent
from day03_pairs import full_squares, marked
from day03_parallel import Tasks

if TYPE_CHECKING:
    from day03 import Trees


def part2_sparse(trees: Trees) -> int:
    """Try every pair of trees as the square's right-and-down edge, with
    day03_pairs' engine, the trees marked.

    O(T^2) in the number of trees T, whatever the size of the map. The rows
    that hold trees run as tasks on day03_parallel's default worker count.
    """
    m = marked(trees, *extent(columns_by_row(trees)))
    return Tasks(m.rows).par.map(lambda row: full_squares(m, row)).sum()


def sparse_pairs(tree_count: int) -> float:
    """About how many pairs part2_sparse keeps and tests for far corners: a
    quarter of the ordered pairs point right and level or below.

    It looks at about twice that many to find them; the fitted cost per pair
    absorbs that.
    """
    return tree_count**2 / 4

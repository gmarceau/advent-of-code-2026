"""Day 3's shared model of the trees: the tree columns of each row.

It is here rather than in day03.py because day03.py imports both part 2
modules, and they need it too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from triefocals import group_by, map_values

if TYPE_CHECKING:
    from immutables import Map

    from day03 import Trees

type Columns = Map[int, frozenset[int]]  # row -> the columns of its trees


def columns_by_row(trees: Trees) -> Columns:
    """The tree columns of each row that holds trees."""
    rows = group_by(trees, lambda tree: tree[0])
    return map_values(rows, lambda row: frozenset(c for _, c in row))


def extent(columns: Columns) -> tuple[int, int]:
    """(height, width) of the smallest map that holds the trees of `columns`,
    counting from row 0 and column 0; (0, 0) if there are none."""
    height = max(columns, default=-1) + 1
    width = max((max(row) for row in columns.values()), default=-1) + 1
    return height, width

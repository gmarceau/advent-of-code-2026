"""Day 3: cutting work into tasks of nearly equal cost, for day03_dense and
day03_rows.

The work is a list of segments, each some indivisible units of the same
cost: (units, cost of them all). Lay the segments end to end and cut at the
unit boundary nearest to every multiple of total / tasks. A task is sent to
its worker as its two cuts, a (lo, hi) pair of positions, and the worker
turns it into pieces: a cut can fall inside a segment, so a task is a few
pieces, each a segment's index and a range of its units. The caller maps the
index back to what the segment stands for.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from itertools import accumulate, pairwise
from math import floor

from day03_parallel import Tasks

type Segment = tuple[int, float]  # units, at least 1, and the cost of them all
type Position = tuple[int, int]  # (segment, unit within it), unit < its units
type Cut = tuple[Position, Position]  # the units from lo up to hi
type Piece = tuple[int, range]  # a segment's index, and some of its units


def plan_cuts(segments: Sequence[Segment], tasks_wanted: int) -> Tasks[Cut]:
    """The segments cut into at most `tasks_wanted` tasks of nearly equal
    cost, each as its (lo, hi) positions.

    Each cut is the unit boundary nearest to a multiple of total / n, not to
    a target past the previous cut, so rounding never adds up: no task is
    more than one unit off its share. n is the smaller of tasks_wanted and
    the number of units. Cuts that land on the same boundary would make
    empty tasks, which are left out; when all units cost the same, the
    targets are at least a unit apart and that never happens.
    """
    n = min(tasks_wanted, sum(units for units, _ in segments))
    if n <= 0:
        return Tasks()
    starts = list(accumulate((cost for _, cost in segments), initial=0.0))
    total = starts[-1]
    inner = [nearest_boundary(segments, starts, k * total / n) for k in range(1, n)]
    cuts = [(0, 0), *inner, (len(segments), 0)]
    return Tasks((lo, hi) for lo, hi in pairwise(cuts) if lo != hi)


def nearest_boundary(
    segments: Sequence[Segment], starts: list[float], x: float
) -> Position:
    """The unit boundary nearest to x on the number line where segment i
    spans starts[i] .. starts[i + 1], as a position with the unit below the
    segment's count, so that equal positions are equal. Halfway rounds up,
    the same way at every cut."""
    i = min(bisect_right(starts, x) - 1, len(segments) - 1)
    units, cost = segments[i]
    j = floor((x - starts[i]) * units / cost + 0.5) if cost > 0 else 0
    j = max(0, min(units, j))
    return (i + 1, 0) if j == units else (i, j)


def pieces_between(
    segments: Sequence[Segment], lo: Position, hi: Position
) -> list[Piece]:
    """The units from position lo up to hi, as pieces."""
    (i0, j0), (i1, j1) = lo, hi
    spans = (
        (i, range(j0 if i == i0 else 0, j1 if i == i1 else segments[i][0]))
        for i in range(i0, min(i1 + 1, len(segments)))
    )
    return [(i, units) for i, units in spans if units]

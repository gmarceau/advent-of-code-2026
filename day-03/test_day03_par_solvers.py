"""All three part 2 solvers give the same count on worker processes as serially,
and on forked workers none sends the map with each partition, and their
partitions stay small.

test_day03_parallel checks .par itself on plain lambdas; this checks the
solvers' own call sites: part2_dense's closure over the row bitmasks and
part2_sparse's over its SparseData.
"""

import multiprocessing
import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import functional.util
import pytest

import day03_parallel
from day03 import Trees, part2_by_rows
from day03_complement import part2_complement
from day03_dense import part2_dense
from day03_rows import Solver, part2_rows
from day03_sparse import part2_sparse

SOLVERS = [part2_dense, part2_sparse, part2_complement]
SOLVER_IDS = ["dense", "sparse", "complement"]


def random_map(seed: int, height: int, width: int, density: float) -> Trees:
    rng = random.Random(seed)
    return {
        (r, c) for r in range(height) for c in range(width) if rng.random() < density
    }


MAPS = [
    random_map(1, 12, 12, 0.6),
    random_map(2, 30, 30, 0.5),
    random_map(3, 20, 45, 0.4),
    random_map(4, 45, 20, 0.7),
    random_map(5, 40, 40, 0.1),
]


@contextmanager
def started_with(method: str) -> Iterator[None]:
    before = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method(method, force=True)
    try:
        yield
    finally:
        multiprocessing.set_start_method(before, force=True)


@pytest.fixture(params=["fork", "spawn"])
def start_method(request: pytest.FixtureRequest) -> Iterator[str]:
    with started_with(request.param):
        yield request.param


def on_processes(
    processes: int, solver: Callable[[Trees], int], trees: Trees
) -> int:
    before = day03_parallel.default_processes()
    day03_parallel.set_default_processes(processes)
    try:
        return solver(trees)
    finally:
        day03_parallel.set_default_processes(before)


# Step 3: parallel == serial, both solvers, random maps


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_three_workers_count_as_one(
    start_method: str, solver: Callable[[Trees], int]
) -> None:
    serial = [on_processes(1, solver, trees) for trees in MAPS]
    assert [on_processes(3, solver, trees) for trees in MAPS] == serial
    assert all(serial[1:])  # the maps do have squares to count


def test_dense_and_sparse_agree_on_workers(start_method: str) -> None:
    for trees in MAPS:
        assert on_processes(3, part2_dense, trees) == on_processes(
            3, part2_sparse, trees
        )


# Step 4: on forked workers, no partition carries the map


@pytest.fixture
def partition_blobs(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """Every blob pseq pickles for a partition, while the test runs."""
    blobs: list[bytes] = []
    pack = functional.util.pack

    def spy(func: Any, args: Any) -> bytes:
        blob: bytes = pack(func, args)
        blobs.append(blob)
        return blob

    monkeypatch.setattr(functional.util, "pack", spy)
    return blobs


def test_sparse_partitions_are_small_on_fork(partition_blobs: list[bytes]) -> None:
    # Over 7 kB of trees pickled; a partition is a few row numbers.
    trees = random_map(6, 60, 60, 0.5)
    with started_with("fork"):
        on_processes(3, part2_sparse, trees)
    assert len(partition_blobs) > 1
    assert max(len(b) for b in partition_blobs) < 2_000


def test_dense_partitions_are_small_on_fork(partition_blobs: list[bytes]) -> None:
    # A dense task is sent as its (lo, hi) pair of row operation numbers and
    # expanded into pieces in the worker; the row bitmasks stay in the parent.
    # So a partition's blob depends neither on the trees nor on the map's
    # size: an almost empty small map and a full larger one send blobs of
    # the same sizes, all small.
    sizes = []
    for n, trees in [(40, {(0, 0), (39, 39)}), (90, random_map(7, 90, 90, 1.0))]:
        partition_blobs.clear()
        with started_with("fork"):
            on_processes(3, part2_dense, trees)
        assert len(partition_blobs) > 1
        sizes.append(sorted(len(b) for b in partition_blobs))
    assert max(sizes[1]) < 2_000
    assert max(sizes[1]) - max(sizes[0]) < 50  # only the cut numbers grow


def mixed_rows(trees: Trees) -> int:
    """part2_rows with the solvers taking turns down the rows, all three in use."""
    height = max(r for r, _ in trees) + 1
    names: list[Solver] = ["sparse", "dense", "complement"]
    solvers = [names[r % 3] for r in range(height)]
    return part2_rows(trees, solvers, [1.0] * height)


@pytest.mark.parametrize("solver", [part2_by_rows, mixed_rows], ids=["planned", "mixed"])
def test_rows_on_three_workers_count_as_one(
    start_method: str, solver: Callable[[Trees], int]
) -> None:
    serial = [on_processes(1, part2_sparse, trees) for trees in MAPS]
    assert [on_processes(3, solver, trees) for trees in MAPS] == serial


def test_rows_partitions_are_small_on_fork(partition_blobs: list[bytes]) -> None:
    # A task travels as its two cut positions; the maps stay in the parent.
    with started_with("fork"):
        on_processes(3, mixed_rows, random_map(8, 60, 60, 0.5))
    assert len(partition_blobs) > 1
    assert max(len(b) for b in partition_blobs) < 2_000

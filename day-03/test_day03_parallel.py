"""Tasks(...).par.map(f).sum() gives the same total as sum, on worker processes
forked or spawned, sends f to them cheaply and cleans up after itself."""

import multiprocessing
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from multiprocessing.pool import Pool
from typing import Any

import dill  # type: ignore[import-untyped]
import functional.util
import pytest
from plumbum import LocalPath, local

import day03_parallel
from day03_parallel import Tasks, default_processes, set_default_processes


BIG = 200_000
"""Elements in the set the closures hold: well over 200 kB pickled."""


@pytest.fixture
def temp_dir(monkeypatch: pytest.MonkeyPatch) -> Iterator[LocalPath]:
    """An empty directory for tempfile to write to, to see what is left in it."""
    with local.tempdir() as tmp:
        monkeypatch.setattr(tempfile, "tempdir", str(tmp))
        yield tmp


@pytest.fixture
def processes(monkeypatch: pytest.MonkeyPatch) -> int:
    """Two workers for .par, back to 1 after the test."""
    monkeypatch.setattr(day03_parallel, "_default_processes", 2)
    return 2


@contextmanager
def started_with(method: str) -> Iterator[None]:
    """Workers started with `method` within the block."""
    before = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method(method, force=True)
    try:
        yield
    finally:
        multiprocessing.set_start_method(before, force=True)


@pytest.fixture(params=["fork", "spawn"])
def start_method(request: pytest.FixtureRequest) -> Iterator[str]:
    """Each test once with forked workers (Linux) and once with spawned ones
    (macOS), whichever this machine defaults to."""
    with started_with(request.param):
        yield request.param


def big_set() -> set[int]:
    return set(range(BIG))


# 1. Serial


@pytest.mark.parametrize("tasks", [range(0), range(1), range(7)])
def test_serial_equals_sum(tasks: range) -> None:
    assert default_processes() == 1
    assert Tasks(tasks).par.map(lambda t: 3 * t).sum() == sum(3 * t for t in tasks)


def test_no_tasks_sum_to_zero(processes: int) -> None:
    assert Tasks[int]().par.map(lambda t: 1 // 0).sum() == 0


def test_set_default_processes_round_trips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(day03_parallel, "_default_processes", 1)
    assert default_processes() == 1
    set_default_processes(4)
    assert default_processes() == 4


# 2. Lambdas and closures, on both start methods


@pytest.mark.parametrize("tasks", [range(2), range(7), range(1000)])
def test_parallel_equals_sum(
    start_method: str, processes: int, temp_dir: LocalPath, tasks: range
) -> None:
    assert Tasks(tasks).par.map(lambda t: 3 * t).sum() == sum(3 * t for t in tasks)
    assert temp_dir.list() == []


def test_a_closure_over_local_data(start_method: str, processes: int) -> None:
    big = big_set()
    tasks = Tasks([0, 5, BIG + 1, -1, 7])
    assert tasks.par.map(lambda t: int(t in big)).sum() == 3


# 3. Forked workers get nothing but a key


def test_fork_sends_no_data(
    processes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    blobs: list[bytes] = []
    pack = functional.util.pack

    def spy(func: Any, args: Any) -> bytes:
        blob: bytes = pack(func, args)
        blobs.append(blob)
        return blob

    monkeypatch.setattr(functional.util, "pack", spy)
    big = big_set()
    with started_with("fork"):
        assert Tasks(range(20)).par.map(lambda t: int(t in big)).sum() == 20
    assert len(blobs) > 1
    assert max(len(b) for b in blobs) < 2_000


# 4. Spawned workers read f from one file, once each


def test_spawn_writes_f_once(
    processes: int, temp_dir: LocalPath, monkeypatch: pytest.MonkeyPatch
) -> None:
    dumps: list[object] = []
    dump = dill.dump

    def spy(obj: object, *args: Any, **kwargs: Any) -> None:
        dumps.append(obj)
        dump(obj, *args, **kwargs)

    monkeypatch.setattr(dill, "dump", spy)
    big = big_set()
    with started_with("spawn"):
        assert Tasks(range(20)).par.map(lambda t: int(t in big)).sum() == 20
    assert len(dumps) == 1
    assert temp_dir.list() == []


def test_a_worker_loads_f_once(temp_dir: LocalPath, monkeypatch: pytest.MonkeyPatch) -> None:
    path = temp_dir / "f.dill"
    with open(path, "wb") as file:
        dill.dump(lambda t: 2 * t, file)
    loads: list[object] = []
    load = dill.load

    def spy(file: Any) -> object:
        loads.append(file)
        return load(file)

    monkeypatch.setattr(dill, "load", spy)
    assert [day03_parallel._call_loaded(str(path), t) for t in range(3)] == [0, 2, 4]
    assert len(loads) == 1


@pytest.mark.parametrize(
    "f, error",
    [
        (lambda t: 1 // (t - 3), ZeroDivisionError),  # raised in a worker
        (lambda t: "x", TypeError),  # raised in the parent: sum can't add str
    ],
)
def test_pool_is_terminated_before_cleanup(
    start_method: str,
    processes: int,
    temp_dir: LocalPath,
    monkeypatch: pytest.MonkeyPatch,
    f: Callable[[int], Any],
    error: type[Exception],
) -> None:
    left_at_terminate: list[tuple[int, int]] = []
    terminate = Pool.terminate

    def look_then_terminate(pool: Pool) -> None:
        left_at_terminate.append((len(temp_dir.list()), len(day03_parallel._registry)))
        terminate(pool)

    monkeypatch.setattr(Pool, "terminate", look_then_terminate)
    with pytest.raises(error):
        Tasks(range(8)).par.map(f).sum()
    assert left_at_terminate == [(0, 1) if start_method == "fork" else (1, 0)]
    assert temp_dir.list() == []
    assert day03_parallel._registry == {}


# 5. No leak across calls


def test_registry_is_empty_after_success_and_failure(
    start_method: str, processes: int
) -> None:
    assert Tasks(range(8)).par.map(lambda t: t).sum() == 28
    assert day03_parallel._registry == {}
    with pytest.raises(ZeroDivisionError):
        Tasks(range(8)).par.map(lambda t: 1 // 0).sum()
    assert day03_parallel._registry == {}


def test_two_chains_in_a_row(start_method: str, processes: int) -> None:
    tasks = Tasks(range(10))
    assert tasks.par.map(lambda t: t).sum() == 45
    assert tasks.par.map(lambda t: 2 * t).sum() == 90

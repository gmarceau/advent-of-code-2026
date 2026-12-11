"""Measure how part 2 scales with worker processes on this machine, and fit
the parallel half of the cost model that part2 uses to choose between serial
and parallel, dense and sparse.

    uv run python day-03/bench_day03_scaling.py [--target 10] [--max-processes N]
        [--start-method fork|spawn|forkserver]
        [--sparse-trees T] [--dense-side N] [--worker-counts 1,2,4,8]

For each algorithm it times one random map that the serial cost model says
takes about TARGET seconds, at each worker count, and a nearly empty map to
time the workers' startup alone. It also times shipping each map's closure
to the workers: one dill dump and one load, with the closure's size. Then
it fits:

  startup(p)  = s0 + s1 * p                                      seconds
  ship        = ship_ns_per_byte * closure bytes / 1e9 (0 with fork)
  capacity(p) = min(p, fast) + slow_speed * max(0, p - fast)     cores' worth
  parallel(p) = startup(p) + ship + serial / capacity(p)

and prints, for -j 2, 4 and 8, the time that model predicts over the time
measured, with the fit and with the constants now in day03.py.

"fast" is how many workers run at full single-core speed (performance cores,
or physical cores), and slow_speed what each further one adds (efficiency
cores, or a core's second SMT thread).
"""

import csv
import multiprocessing
import os
import statistics
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import dill  # type: ignore[import-untyped]
from plumbum import cli, local
from plumbum.cli.progress import Progress

from bench_day03 import random_map
from day03 import (
    DENSE_NS_PER_ROW_OP,
    DENSE_NS_PER_ROW_OP_PER_COLUMN,
    SPARSE_NS_PER_PAIR,
    Trees,
    parallel_seconds,
    shipped_bytes,
)
from day03_dense import dense_row_ops, part2_dense
from day03_parallel import ParMapped, set_default_processes
from day03_sparse import part2_sparse, sparse_pairs

HERE = local.path(__file__).dirname

SOLVERS: dict[str, Callable[[Trees], int]] = {
    "sparse": part2_sparse,
    "dense": part2_dense,
}


def on_workers(solve: Callable[[Trees], int], trees: Trees, processes: int) -> int:
    """solve(trees) with `processes` as the default worker count."""
    set_default_processes(processes)
    return solve(trees)


@contextmanager
def capturing() -> Iterator[list[Callable[[object], int]]]:
    """A list that collects, instead of running them, the functions that
    .par maps in the block."""
    caught: list[Callable[[object], int]] = []
    real = ParMapped.sum

    def catch(self: ParMapped[object]) -> int:
        caught.append(self.f)
        return 0

    ParMapped.sum = catch  # type: ignore[method-assign, assignment]
    try:
        yield caught
    finally:
        ParMapped.sum = real  # type: ignore[method-assign]


def shipping(solve: Callable[[Trees], int], trees: Trees) -> tuple[int, float]:
    """(bytes, seconds) of the closure that solve's .par ships to spawned
    workers: its size, dill-dumped, and the time to dump it once and load
    it once, best of 3."""
    set_default_processes(8)  # dense cuts its work by the worker count
    with capturing() as caught:
        solve(trees)
    f = caught[0]
    blob = dill.dumps(f, protocol=dill.HIGHEST_PROTOCOL)
    seconds = best_of(3, lambda: dill.loads(dill.dumps(f, protocol=dill.HIGHEST_PROTOCOL)))
    return len(blob), seconds


SPARSE_DENSITY = 0.01
DENSE_DENSITY = 0.05


def sparse_map(target: float) -> Trees:
    """A 1% map that the serial cost model says part2_sparse solves in about
    `target` seconds."""
    trees = (4 * target * 1e9 / SPARSE_NS_PER_PAIR) ** 0.5
    return random_map(round((trees / SPARSE_DENSITY) ** 0.5), SPARSE_DENSITY)


def dense_side(target: float) -> int:
    """The side n of a map that the serial cost model says part2_dense solves
    in about `target` seconds."""
    n = 20
    while dense_row_ops(n, n) * (DENSE_NS_PER_ROW_OP + DENSE_NS_PER_ROW_OP_PER_COLUMN * n) < target * 1e9:
        n += 10
    return n


def side(trees: Trees) -> int:
    """The side of the smallest square from (0, 0) that holds the trees."""
    return max(max(r, c) for r, c in trees) + 1


def worker_counts(most: int) -> list[int]:
    return [p for p in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64] if p <= most]


def best_of(times: int, solve: Callable[[], object]) -> float:
    best = float("inf")
    for _ in range(times):
        start = time.perf_counter()
        solve()
        best = min(best, time.perf_counter() - start)
    return best


def fit_line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least-squares (b0, b1) for y = b0 + b1 * x."""
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    b1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b1 * mx, b1


def capacity(p: int, fast: int, slow_speed: float) -> float:
    return min(p, fast) + slow_speed * max(0, p - fast)


def fit_capacity(measured: dict[int, float]) -> tuple[int, float]:
    """(fast, slow_speed) that best fit the measured capacities, on relative
    error, by trying every `fast` and slow speeds in steps of 0.01."""
    def error(fast: int, slow: float) -> float:
        return sum((capacity(p, fast, slow) / e - 1) ** 2 for p, e in measured.items())

    return min(
        ((fast, slow / 100) for fast in range(1, max(measured) + 1) for slow in range(0, 101)),
        key=lambda fs: error(*fs),
    )


class ScalingDay03(cli.Application):
    """Time part 2 at each worker count and fit the parallel cost model."""

    target = cli.SwitchAttr("--target", float, default=10.0,
                            help="Serial seconds of work per algorithm")
    most = cli.SwitchAttr("--max-processes", int, default=os.process_cpu_count() or 1,
                          help="Largest worker count to try")
    out = cli.SwitchAttr("--out", cli.NonexistentPath, default=None,
                         help="CSV of the runs (default: bench_results-scaling.csv here)")
    start_method = cli.SwitchAttr(
        "--start-method", cli.Set("fork", "spawn", "forkserver"),
        default=multiprocessing.get_start_method(),
        help="How .par starts its workers (default: this platform's)")
    sparse_trees = cli.SwitchAttr("--sparse-trees", int, default=None,
                                  help="About this many trees on the sparse map, instead of TARGET")
    dense_n = cli.SwitchAttr("--dense-side", int, default=None,
                             help="This side for the dense map, instead of TARGET")
    counts_wanted = cli.SwitchAttr("--worker-counts", str, default=None,
                                   help="Comma-separated worker counts, 1 included (default: 1 to 8, "
                                        "then up to --max-processes)")

    def main(self) -> None:
        multiprocessing.set_start_method(str(self.start_method), force=True)
        forked = self.start_method == "fork"
        counts = ([int(p) for p in self.counts_wanted.split(",")] if self.counts_wanted
                  else worker_counts(self.most))
        assert counts[0] == 1 and len(counts) >= 3, "need 1 and at least two parallel counts"
        sparse_n = (round((self.sparse_trees / SPARSE_DENSITY) ** 0.5) if self.sparse_trees
                    else None)
        maps = {"sparse": random_map(sparse_n, SPARSE_DENSITY) if sparse_n
                else sparse_map(self.target),
                "dense": random_map(self.dense_n or dense_side(self.target), DENSE_DENSITY)}
        tiny = random_map(20, 0.1)
        load = os.getloadavg()
        print(f"sparse map: {len(maps['sparse'])} trees; dense map: side "
              f"{side(maps['dense'])}; worker counts {counts}; "
              f"start method {self.start_method}; load average "
              f"{load[0]:.2f} {load[1]:.2f} {load[2]:.2f}")
        ships = {name: shipping(SOLVERS[name], maps[name]) for name in SOLVERS}
        ship = {name: 0.0 if forked else ships[name][1] for name in SOLVERS}
        for name, (size, seconds) in ships.items():
            print(f"{name} closure: {size / 1e6:.2f} MB, dump + load {seconds:.3f} s"
                  f" (model's size {shipped_bytes(maps[name])[name, False] / 1e6:.2f} MB)")

        steps = [(name, p) for name in SOLVERS for p in counts]
        bar: Progress[None] = Progress(length=2 * len(steps), has_output=True)
        bar.start()
        startup: dict[tuple[str, int], float] = {}
        took: dict[tuple[str, int], float] = {}
        for name, p in steps:
            solve = SOLVERS[name]
            startup[name, p] = best_of(3, lambda: on_workers(solve, tiny, p)) if p > 1 else 0.0
            bar.increment()
            took[name, p] = best_of(1, lambda: on_workers(solve, maps[name], p))
            bar.increment()
        bar.done()

        out = local.path(self.out or HERE / "bench_results-scaling.csv")
        with open(out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["algorithm", "processes", "startup_seconds", "seconds", "capacity"])
            for name, p in steps:
                net = took[name, p] - startup[name, p] - (ship[name] if p > 1 else 0.0)
                cap = took[name, 1] / max(net, 1e-9)
                writer.writerow([name, p, f"{startup[name, p]:.4f}", f"{took[name, p]:.4f}", f"{cap:.3f}"])
        print(f"wrote {out}\n")

        print(f"{'p':>3}  {'startup s':>9}  {'sparse s':>8} {'speedup':>7} {'capacity':>8}"
              f"  {'dense s':>7} {'speedup':>7} {'capacity':>8}")
        capacities: dict[int, list[float]] = {}
        for p in counts:
            row = f"{p:>3}  {statistics.fmean(startup[n, p] for n in SOLVERS):>9.3f}"
            for name in SOLVERS:
                net = took[name, p] - startup[name, p] - (ship[name] if p > 1 else 0.0)
                cap = took[name, 1] / net
                capacities.setdefault(p, []).append(cap)
                row += f"  {took[name, p]:>8.2f} {took[name, 1] / took[name, p]:>7.2f} {cap:>8.2f}"
            print(row)

        parallel = [p for p in counts if p > 1]
        s0, s1 = fit_line([float(p) for p in parallel],
                          [statistics.fmean(startup[n, p] for n in SOLVERS) for p in parallel])
        fast, slow = fit_capacity({p: statistics.fmean(c) for p, c in capacities.items()})
        n = side(maps["dense"])
        serial_ratio = {
            "sparse": took["sparse", 1] / (SPARSE_NS_PER_PAIR * sparse_pairs(len(maps["sparse"])) / 1e9),
            "dense": took["dense", 1] / (
                dense_row_ops(n, n) * (DENSE_NS_PER_ROW_OP + DENSE_NS_PER_ROW_OP_PER_COLUMN * n) / 1e9
            ),
        }
        print(f"\nserial time / serial model: sparse {serial_ratio['sparse']:.2f}, "
              f"dense {serial_ratio['dense']:.2f}")
        print("fit, for day03.py:")
        print(f"  STARTUP_SECONDS[{self.start_method!r}] = {s0:.3f}")
        print(f"  STARTUP_SECONDS_PER_WORKER[{self.start_method!r}] = {s1:.4f}")
        print(f"  FAST_WORKERS = {fast}")
        print(f"  SLOW_WORKER_SPEED = {slow:.2f}")
        ship_ns = 1e9 * sum(s for _, s in ships.values()) / sum(b for b, _ in ships.values())
        print(f"  SHIP_NS_PER_BYTE = {ship_ns:.0f}  # from dump + load, used only without fork")
        print("capacity, measured against fitted:")
        for p in counts:
            print(f"  p = {p:>2}: {statistics.fmean(capacities[p]):5.2f}  {capacity(p, fast, slow):5.2f}")

        print("\npredicted / measured, with the fit and with day03.py's constants:")
        print(f"{'':>10} {'p':>3}  {'measured s':>10}  {'fit':>5}  {'day03.py':>8}")
        for name in SOLVERS:
            serial = took[name, 1]
            for p in (2, 4, 8):
                if (name, p) not in took:
                    continue
                fitted = s0 + s1 * p + (0.0 if forked else ship_ns * ships[name][0] / 1e9) \
                    + serial / capacity(p, fast, slow)
                ours = parallel_seconds(serial, p, ships[name][0])
                print(f"{name:>10} {p:>3}  {took[name, p]:>10.2f}  {fitted / took[name, p]:>5.2f}"
                      f"  {ours / took[name, p]:>8.2f}")


if __name__ == "__main__":
    ScalingDay03.run()

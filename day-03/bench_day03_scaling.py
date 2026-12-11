"""Measure how part 2 scales with worker processes on this machine, and fit
the parallel half of the cost model that part2 uses to choose between serial
and parallel, dense and sparse.

    uv run python day-03/bench_day03_scaling.py [--target 10] [--max-processes N]

For each algorithm it times one random map that the serial cost model says
takes about TARGET seconds, at each worker count, and a nearly empty map to
time the workers' startup alone. Then it fits:

  startup(p)  = s0 + s1 * p                                      seconds
  capacity(p) = min(p, fast) + slow_speed * max(0, p - fast)     cores' worth
  parallel(p) = startup(p) + serial / capacity(p)

"fast" is how many workers run at full single-core speed (performance cores,
or physical cores), and slow_speed what each further one adds (efficiency
cores, or a core's second SMT thread).
"""

import csv
import os
import statistics
import time
from collections.abc import Callable

from plumbum import cli, local
from plumbum.cli.progress import Progress

from bench_day03 import random_map
from day03 import (
    DENSE_NS_PER_ROW_OP,
    DENSE_NS_PER_ROW_OP_PER_COLUMN,
    SPARSE_NS_PER_PAIR,
    Trees,
)
from day03_dense import dense_row_ops, part2_dense
from day03_parallel import set_default_processes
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

    def main(self) -> None:
        counts = worker_counts(self.most)
        maps = {"sparse": sparse_map(self.target),
                "dense": random_map(dense_side(self.target), DENSE_DENSITY)}
        tiny = random_map(20, 0.1)
        print(f"sparse map: {len(maps['sparse'])} trees; dense map: side "
              f"{side(maps['dense'])}; worker counts {counts}")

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
                cap = took[name, 1] / max(took[name, p] - startup[name, p], 1e-9)
                writer.writerow([name, p, f"{startup[name, p]:.4f}", f"{took[name, p]:.4f}", f"{cap:.3f}"])
        print(f"wrote {out}\n")

        print(f"{'p':>3}  {'startup s':>9}  {'sparse s':>8} {'speedup':>7} {'capacity':>8}"
              f"  {'dense s':>7} {'speedup':>7} {'capacity':>8}")
        capacities: dict[int, list[float]] = {}
        for p in counts:
            row = f"{p:>3}  {statistics.fmean(startup[n, p] for n in SOLVERS):>9.3f}"
            for name in SOLVERS:
                net = took[name, p] - startup[name, p]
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
        print(f"  STARTUP_SECONDS = {s0:.3f}")
        print(f"  STARTUP_SECONDS_PER_WORKER = {s1:.4f}")
        print(f"  FAST_WORKERS = {fast}")
        print(f"  SLOW_WORKER_SPEED = {slow:.2f}")
        print("capacity, measured against fitted:")
        for p in counts:
            print(f"  p = {p:>2}: {statistics.fmean(capacities[p]):5.2f}  {capacity(p, fast, slow):5.2f}")


if __name__ == "__main__":
    ScalingDay03.run()

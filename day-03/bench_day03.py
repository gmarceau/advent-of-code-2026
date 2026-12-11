"""Time part2_sparse, part2_dense and part2_complement on random maps, from small grids up to
runs of about LIMIT seconds each, and fit the cost model that part2 uses.

    uv run python day-03/bench_day03.py [--limit 20] [-j PROCESSES] [--out FILE]

With -j over 1 it times the parallel versions, and the fitted costs are then
per unit of work on that many processes.

Fitted models (work measures from day03_sparse.py and day03_dense.py):
  sparse = a * sparse_pairs(T)                  T trees, about T^2 / 4 pairs
  dense  = dense_row_ops(n, n) * (b0 + b1 * n)  about n^3 / 6 operations on
                                                n-bit ints, slower as n grows
  complement = c0 * complement_squares_found(e, n, n)   e holes, ~e^2 squares
             + c1 * complement_hole_rows(e, n)          e * n
             + c2 * n^2                                 listing the holes

Every run is appended to the CSV as it finishes, so a stopped run keeps its
data. The progress bar counts predicted seconds, not runs, so that its time
estimate means something when runs range from microseconds to LIMIT.
"""

import csv
import random
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

from plumbum import LocalPath, cli, local
from plumbum.cli.progress import Progress

from day03 import (
    COMPLEMENT_NS_PER_CELL,
    COMPLEMENT_NS_PER_HOLE_ROW,
    COMPLEMENT_NS_PER_SQUARE_FOUND,
    DENSE_NS_PER_ROW_OP,
    DENSE_NS_PER_ROW_OP_PER_COLUMN,
    SPARSE_NS_PER_PAIR,
    Trees,
    complement_serial_seconds,
)
from day03_complement import complement_hole_rows, complement_squares_found, part2_complement
from day03_dense import dense_row_ops, part2_dense
from day03_parallel import set_default_processes
from day03_sparse import part2_sparse, sparse_pairs

HERE = local.path(__file__).dirname

# The small grid: every size against every density.
GRID_SIZES = [20, 40, 80, 141, 200, 280]
GRID_DENSITIES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
GRID_MAX_SECONDS = 1.0  # skip grid runs predicted to take longer

# Large series, each run until one takes over LIMIT seconds. Sparse time
# depends on the number of trees, dense time on the side n, so each series
# grows that one variable, at two densities to check the other doesn't matter.
# The guesses for 30 s, from the small grid's fit: sparse about 16k trees,
# dense about n = 740.
# The sizes past those are for --processes runs on many cores; serial runs
# stop long before them.
SPARSE_TREES = [3000, 5000, 7000, 9000, 11000, 13000, 15000, 17000, 19000,
                24000, 30000, 38000, 48000, 60000, 75000]
SPARSE_DENSITIES = [0.01, 0.1]
DENSE_SIZES = [350, 420, 500, 580, 660, 740, 800, 850,
               950, 1050, 1200, 1350, 1500, 1700, 1900]
DENSE_DENSITIES = [0.02, 0.3]
# Complement time grows with the holes squared, so on nearly full maps: a
# small grid of its own, then series in n at fixed hole densities. Full maps
# (no holes) time the per-cell term alone.
COMPLEMENT_GRID_SIZES = [40, 80, 141, 200, 280, 400, 560, 740]
COMPLEMENT_GRID_DENSITIES = [1.0, 0.999, 0.995, 0.99, 0.98, 0.95, 0.9]
COMPLEMENT_SIZES = [141, 200, 280, 400, 500, 600, 740, 850, 1000]
COMPLEMENT_DENSITIES = [0.995, 0.99, 0.98]
ALGORITHMS = ["sparse", "dense"]


def solvers(processes: int) -> dict[str, Callable[[Trees], int]]:
    set_default_processes(processes)
    return {"sparse": part2_sparse, "dense": part2_dense, "complement": part2_complement}


@dataclass(frozen=True)
class Plan:
    algorithm: str
    n: int
    density: float
    series: str  # runs in one series stop after the first one over the limit

    @property
    def predicted(self) -> float:
        """Seconds, from the cost model in day03.py."""
        if self.algorithm == "sparse":
            return SPARSE_NS_PER_PAIR * sparse_pairs(round(self.density * self.n**2)) / 1e9
        if self.algorithm == "complement":
            return complement_serial_seconds(round(self.density * self.n**2), self.n, self.n)
        per_op = DENSE_NS_PER_ROW_OP + DENSE_NS_PER_ROW_OP_PER_COLUMN * self.n
        return dense_row_ops(self.n, self.n) * per_op / 1e9


def plans() -> list[Plan]:
    grid = [
        Plan(algorithm, n, density, series=f"grid {algorithm} {n} {density}")
        for n in GRID_SIZES
        for density in GRID_DENSITIES
        for algorithm in ALGORITHMS
    ]
    grid += [
        Plan("complement", n, density, series=f"grid complement {n} {density}")
        for n in COMPLEMENT_GRID_SIZES
        for density in COMPLEMENT_GRID_DENSITIES
    ]
    grid = [p for p in grid if p.predicted <= GRID_MAX_SECONDS]
    sparse = [
        Plan("sparse", round((trees / density) ** 0.5), density, f"sparse {density}")
        for density in SPARSE_DENSITIES
        for trees in SPARSE_TREES
    ]
    dense = [
        Plan("dense", n, density, f"dense {density}")
        for density in DENSE_DENSITIES
        for n in DENSE_SIZES
    ]
    complement = [
        Plan("complement", n, density, f"complement {density}")
        for density in COMPLEMENT_DENSITIES
        for n in COMPLEMENT_SIZES
    ]
    return grid + sparse + dense + complement


def trimmed(todo: list[Plan], limit: float) -> list[Plan]:
    """`todo`, each series cut after its first run that the cost model
    predicts takes over `limit` seconds. Runs still stop a series early when
    one actually takes over `limit`."""
    over: set[str] = set()
    kept = []
    for plan in todo:
        if plan.series in over:
            continue
        kept.append(plan)
        if plan.predicted > limit:
            over.add(plan.series)
    return kept


def random_map(n: int, density: float, seed: int = 0) -> Trees:
    rng = random.Random(seed)
    return {(r, c) for r in range(n) for c in range(n) if rng.random() < density}


def seconds(solve: Callable[[Trees], int], trees: Trees) -> float:
    """Best of three runs, or of fewer if it is slow anyway."""
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        solve(trees)
        best = min(best, time.perf_counter() - start)
        if best > 0.2:
            break
    return best


def say(line: str) -> None:
    """Print a line above the progress bar."""
    sys.stdout.write("\r\033[K" + line + "\n")


@dataclass(frozen=True)
class Run:
    algorithm: str
    n: int
    density: float
    trees: int
    seconds: float


def fit_through_origin(xs: list[float], ys: list[float]) -> float:
    """a for y = a * x, as the median of y / x. Each run weighs the same, so
    the large runs don't drown out the small ones."""
    return statistics.median(y / x for x, y in zip(xs, ys))


def fit_line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least-squares (b0, b1) for y = b0 + b1 * x."""
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    b1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum(
        (x - mx) ** 2 for x in xs
    )
    return my - b1 * mx, b1


def fit_relative(rows: list[list[float]], ys: list[float]) -> list[float]:
    """Least-squares coefficients for y = sum(c_i * x_i), each run's error
    taken relative to its y, so the large runs don't drown out the small
    ones."""
    scaled = [[x / y for x in row] for row, y in zip(rows, ys)]
    k = len(rows[0])
    # Normal equations A c = b, for a target of 1 on every scaled run.
    a = [[sum(row[i] * row[j] for row in scaled) for j in range(k)] for i in range(k)]
    b = [sum(row[i] for row in scaled) for i in range(k)]
    for i in range(k):  # Gauss-Jordan
        pivot = a[i][i]
        a[i], b[i] = [v / pivot for v in a[i]], b[i] / pivot
        for j in range(k):
            if j != i:
                f = a[j][i]
                a[j] = [v - f * w for v, w in zip(a[j], a[i])]
                b[j] -= f * b[i]
    return b


def complement_terms(r: Run) -> list[float]:
    """The complement model's work measures for a run: squares found, hole
    rows, cells."""
    holes = r.n * r.n - r.trees
    return [complement_squares_found(holes, r.n, r.n), complement_hole_rows(holes, r.n), r.n * r.n]


def report_complement(runs: list[Run], min_seconds: float) -> None:
    """Fit and print the complement constants, and predicted against
    measured for each run."""
    complement = [r for r in runs if r.algorithm == "complement" and r.seconds > min_seconds]
    if len(complement) < 3:
        print(f"\nnot enough complement runs over {min_seconds} s to fit its model")
        return
    c = fit_relative([complement_terms(r) for r in complement], [r.seconds for r in complement])
    print("\ncomplement, measured against predicted by the fit (and by day03.py now):")
    for r in sorted(complement, key=lambda r: (r.n, r.trees)):
        fitted = sum(ci * xi for ci, xi in zip(c, complement_terms(r)))
        now = complement_serial_seconds(r.trees, r.n, r.n)
        print(f"  n={r.n:>4} holes={r.n * r.n - r.trees:>6}: {r.seconds:8.3f} s  "
              f"fit {fitted:8.3f} s ({r.seconds / fitted:4.2f})  "
              f"day03 {now:8.3f} s ({r.seconds / now:4.2f})")
    print(f"fit: complement {c[0] * 1e9:.0f} ns per square found + "
          f"{c[1] * 1e9:.0f} ns per hole row + {c[2] * 1e9:.0f} ns per cell")


def report(runs: list[Run], min_seconds: float) -> None:
    """Fit on runs over `min_seconds`: with worker processes, short runs are
    mostly the pool's startup, which the per-work-unit model doesn't have."""
    report_complement(runs, min_seconds)
    sparse = [r for r in runs if r.algorithm == "sparse" and r.seconds > min_seconds]
    dense = [r for r in runs if r.algorithm == "dense" and r.seconds > min_seconds]
    if not sparse or not dense:
        print(f"\nnot enough runs over {min_seconds} s for both algorithms to fit a model")
        return
    a = fit_through_origin([sparse_pairs(r.trees) for r in sparse], [r.seconds for r in sparse])
    sizes = sorted({r.n for r in dense})
    per_op = {
        n: statistics.median(r.seconds / dense_row_ops(n, n) for r in dense if r.n == n)
        for n in sizes
    }
    b0, b1 = fit_line([float(n) for n in per_op], list(per_op.values()))

    print("\nsparse, ns per pair, by number of trees:")
    for r in sorted(sparse, key=lambda r: r.trees):
        if r.seconds > 0.1:
            print(f"  {r.trees:>6} trees (n={r.n}, {r.density}): "
                  f"{r.seconds * 1e9 / sparse_pairs(r.trees):6.0f}  ({r.seconds:.1f} s)")
    print("\ndense, ns per row operation, by n:")
    for n in sizes:
        print(f"  n = {n:>4}: {per_op[n] * 1e9:6.0f}")
    print(f"\nfit: sparse {a * 1e9:.0f} ns per pair; "
          f"dense {b0 * 1e9:.0f} + {b1 * 1e9:.3f} * n ns per row operation")

    errors = [
        r.seconds / (a * sparse_pairs(r.trees)) for r in sparse
    ] + [r.seconds / (dense_row_ops(r.n, r.n) * (b0 + b1 * r.n)) for r in dense]
    print(f"actual / predicted, runs over {min_seconds} s: {min(errors):.2f} to {max(errors):.2f}")

    print("\ncrossover density (dense is faster above it; - where the fit fails):")
    for n in [20, 40, 80, 141, 200, 280, 400, 600, 800, 1000, 1500, 2000]:
        ns_per_op = b0 + b1 * n
        if ns_per_op <= 0:
            print(f"  n = {n:>4}: -")
            continue
        rho = (4 * dense_row_ops(n, n) * ns_per_op / a) ** 0.5 / n**2
        print(f"  n = {n:>4}: {rho:.3f}")


class BenchDay03(cli.Application):
    """Benchmark the three part 2 algorithms and fit their cost model."""

    only = cli.SwitchAttr("--only", str, default=None,
                          help="Time just this algorithm (sparse, dense or complement)")

    limit = cli.SwitchAttr("--limit", float, default=20.0,
                           help="Seconds per run to stop a series at (default 20: about 5 min "
                                "in all, serial on the M1)")
    processes = cli.SwitchAttr(["-j", "--processes"], int, default=1,
                               help="Worker processes; over 1 times the parallel versions")
    out = cli.SwitchAttr("--out", cli.NonexistentPath, default=None,
                         help="CSV to write the runs to (default: bench_results-jN.csv here)")

    def main(self) -> None:
        todo = trimmed([p for p in plans() if self.only in (None, p.algorithm)], self.limit)
        solve = solvers(self.processes)
        # Predicted seconds, assuming perfect speedup: only for the progress bar.
        total = sum(p.predicted for p in todo) / self.processes
        say(f"{len(todo)} runs planned, about {total / 60:.0f} min "
            f"on {self.processes} processes, as day03.py predicts")
        runs: list[Run] = []
        stopped: set[str] = set()
        out: LocalPath = local.path(self.out or HERE / f"bench_results-j{self.processes}.csv")
        with open(out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["algorithm", "n", "density", "trees", "processes", "seconds"])
            bar: Progress[None] = Progress(length=max(1, round(total)), has_output=False)
            bar.start()
            done = 0.0
            for plan in todo:
                done += plan.predicted / self.processes
                if plan.series in stopped:
                    continue
                trees = random_map(plan.n, plan.density)
                took = seconds(solve[plan.algorithm], trees)
                run = Run(plan.algorithm, plan.n, plan.density, len(trees), took)
                runs.append(run)
                writer.writerow([run.algorithm, run.n, run.density, run.trees,
                                 self.processes, f"{took:.6f}"])
                f.flush()
                if took > self.limit:
                    stopped.add(plan.series)
                if took > 0.5 or plan.series in stopped:
                    note = "  <- over the limit, series stopped" if plan.series in stopped else ""
                    say(f"{plan.algorithm:>6} n={plan.n:<5} density={plan.density:<5} "
                        f"trees={len(trees):<6} {took:7.2f} s "
                        f"(serial predicted {plan.predicted:.2f} s){note}")
                bar.value = min(round(done), bar.length or 1)
                bar.display()
            bar.done()
        say(f"wrote {len(runs)} runs to {out}")
        report(runs, min_seconds=0.005 if self.processes == 1 else 2.0)


if __name__ == "__main__":
    BenchDay03.run()

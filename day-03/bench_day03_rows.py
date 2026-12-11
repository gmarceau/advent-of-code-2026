"""Time part 2 row by row against the best single solver, serially, on uniform
and uneven maps, and compare with the cost model's predictions.

    uv run python day-03/bench_day03_rows.py [--skip-big]
"""

import random
import time
from collections import Counter
from collections.abc import Callable

from plumbum import cli

from day03 import SOLVERS, Plan, Trees, plan_rows, serial_seconds, transpose
from day03_rows import part2_rows
from day03_parallel import set_default_processes


def uniform(n: int, density: float, seed: int = 0) -> Trees:
    rng = random.Random(seed)
    return {(r, c) for r in range(n) for c in range(n) if rng.random() < density}


def cluster(n: int, side: int, density: float, seed: int = 0) -> Trees:
    """A side x side patch at `density` in the middle of an empty n x n map
    (its corners planted to fix the extent)."""
    rng = random.Random(seed)
    lo = (n - side) // 2
    patch = {
        (r, c)
        for r in range(lo, lo + side)
        for c in range(lo, lo + side)
        if rng.random() < density
    }
    return patch | {(0, 0), (n - 1, n - 1)}


def top_half_full(n: int) -> Trees:
    """Rows 0 to n/2 - 1 full, the rest empty but for the bottom right corner."""
    return {(r, c) for r in range(n // 2) for c in range(n)} | {(n - 1, n - 1)}


def timed(f: Callable[[], int], repeats: int = 3) -> tuple[int, float]:
    """f's result and its best time of `repeats` runs, of one run if that
    takes over 5 s."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        result = f()
        best = min(best, time.perf_counter() - start)
        if best > 5:
            break
    return result, best


def best_single(trees: Trees) -> Plan:
    """The serial plan the cost model predicts fastest with one solver for
    the whole map."""
    serial = serial_seconds(trees)
    algorithm, transposed = min(serial, key=serial.__getitem__)
    return Plan(algorithm, 1, serial[algorithm, transposed], transposed)


def bench(name: str, trees: Trees) -> None:
    single = best_single(trees)
    rows = plan_rows(trees)
    t_single = transpose(trees) if single.transposed else trees
    t_rows = transpose(trees) if rows.transposed else trees
    a, s_single = timed(lambda: SOLVERS[single.algorithm](t_single))
    b, s_rows = timed(lambda: part2_rows(t_rows, rows.solvers, rows.costs))
    assert a == b, (a, b)
    mix = "/".join(f"{k[0]}{v}" for k, v in sorted(Counter(rows.solvers).items()))
    print(
        f"{name:<28} {single.algorithm:>10}{'ᵀ' if single.transposed else ' '}"
        f" pred {single.seconds:7.3f} meas {s_single:7.3f} | rows {mix:<18}"
        f" pred {rows.seconds:7.3f} meas {s_rows:7.3f} |"
        f" saving pred {1 - rows.seconds / single.seconds:6.1%}"
        f" meas {1 - s_rows / s_single:6.1%}",
        flush=True,
    )


class BenchRows(cli.Application):
    skip_big = cli.Flag("--skip-big", help="Skip the n = 740 map (about 100 s)")

    def main(self) -> None:
        set_default_processes(1)
        bench("uniform n=141 6%", uniform(141, 0.06))
        bench("uniform n=141 10%", uniform(141, 0.10))
        bench("uniform n=141 99%", uniform(141, 0.99))
        bench("uniform n=300 5%", uniform(300, 0.05))
        bench("cluster 50% 100 in n=400", cluster(400, 100, 0.5))
        bench("cluster 20% 150 in n=400", cluster(400, 150, 0.2))
        bench("top half full n=200", top_half_full(200))
        bench("top half full n=300", top_half_full(300))
        if not self.skip_big:
            bench("uniform n=740 4%", uniform(740, 0.04))


if __name__ == "__main__":
    BenchRows.run()

"""Time part2_numpy against part2_planned (the cost model's pick among the
older solvers, workers allowed) on the map families of the Hypothesis suite.

    uv run python day-03/bench_day03_numpy.py [--minutes 5]

(a) the strategies of test_day03_properties as they are, maps up to 12 x 12
    (24 long): mostly per-call overhead;
(b) the same families scaled up, round-robin over (family, size) cells
    until the time is up, a fresh random map per cell per round.

Every map is solved both ways and the answers compared.
"""

import os
import random
import statistics
import time
import warnings
from collections.abc import Callable

from hypothesis.errors import NonInteractiveExampleWarning
from plumbum import cli

from day03 import Trees, part2_planned
from day03_numpy import part2_numpy
from day03_parallel import set_default_processes
from test_day03_properties import (
    any_map,
    dense_maps,
    long_maps,
    maps,
    maps_of_any_density,
)


def timed(f: Callable[[Trees], int], trees: Trees) -> tuple[int, float]:
    start = time.perf_counter()
    result = f(trees)
    return result, time.perf_counter() - start


def both(trees: Trees) -> tuple[float, float]:
    """(numpy seconds, planned seconds), after checking they agree."""
    fast, t_numpy = timed(part2_numpy, trees)
    slow, t_planned = timed(part2_planned, trees)
    assert fast == slow, (fast, slow)
    return t_numpy, t_planned


def strategies_as_written(per_strategy: int) -> None:
    print(f"(a) Hypothesis strategies as written, {per_strategy} maps each")
    print(f"{'strategy':<20} {'numpy':>9} {'planned':>9} {'speedup':>8}")
    warnings.simplefilter("ignore", NonInteractiveExampleWarning)
    strategies = {
        "maps": maps().map(lambda m: m[1]),
        "dense_maps": dense_maps().map(lambda m: m[1]),
        "any_map": any_map.map(lambda m: m[1]),
        "maps_of_any_density": maps_of_any_density(),
        "long_maps": long_maps(),
    }
    for name, strategy in strategies.items():
        times = [both(strategy.example()) for _ in range(per_strategy)]
        numpy_total = sum(t for t, _ in times)
        planned_total = sum(t for _, t in times)
        print(
            f"{name:<20} {numpy_total / per_strategy * 1e6:7.0f}us"
            f" {planned_total / per_strategy * 1e6:7.0f}us"
            f" {planned_total / numpy_total:7.1f}x"
        )


def uniform(height: int, width: int, density: float, rng: random.Random) -> Trees:
    return {
        (r, c) for r in range(height) for c in range(width) if rng.random() < density
    }


# family -> (size, rng) -> trees, after the strategies of the same names
FAMILIES: dict[str, Callable[[int, random.Random], Trees]] = {
    # maps_of_any_density, square: density 1% to 100%
    "square, any density": lambda n, rng: uniform(n, n, rng.uniform(0.01, 1.0), rng),
    # maps: a set of up to n^2 cells, often sparse
    "square, sparse 1-10%": lambda n, rng: uniform(n, n, rng.uniform(0.01, 0.1), rng),
    # dense_maps: density 50% to 100%
    "square, crowded": lambda n, rng: uniform(n, n, rng.uniform(0.5, 1.0), rng),
    # maps_of_any_density: height and width drawn apart
    "rectangle, any": lambda n, rng: uniform(
        rng.randint(n // 2, n), rng.randint(n // 2, n), rng.uniform(0.01, 1.0), rng
    ),
    # long_maps: 2 to 10x longer one way, half planted
    "wide or tall": lambda n, rng: long_map(n, rng),
}


def long_map(n: int, rng: random.Random) -> Trees:
    short = max(1, n // rng.randint(2, 10))
    height, width = rng.choice([(short, n), (n, short)])
    return uniform(height, width, 0.5, rng)


SIZES = [12, 50, 141, 300, 600]


def scaled_families(seconds: float) -> None:
    print(f"\n(b) the same families scaled up, round-robin for {seconds / 60:.0f} min")
    rng = random.Random(2026)
    cells = [(family, n) for n in SIZES for family in FAMILIES]
    results: dict[tuple[str, int], list[tuple[float, float]]] = {c: [] for c in cells}
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        for family, n in cells:
            if time.perf_counter() >= deadline:
                break
            results[family, n].append(both(FAMILIES[family](n, rng)))
    for n in SIZES:
        print(f"\nn = {n}")
        print(f"{'family':<22} {'maps':>4} {'numpy':>9} {'planned':>9} {'speedup (min-max)':>20}")
        for family in FAMILIES:
            runs = results[family, n]
            if not runs:
                continue
            speedups = [p / t for t, p in runs]
            print(
                f"{family:<22} {len(runs):>4}"
                f" {fmt(statistics.median(t for t, _ in runs))}"
                f" {fmt(statistics.median(p for _, p in runs))}"
                f" {statistics.median(speedups):6.1f}x"
                f" ({min(speedups):.1f}-{max(speedups):.1f})"
            )


def fmt(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:7.0f}us"
    if seconds < 1:
        return f"{seconds * 1e3:7.1f}ms"
    return f"{seconds:8.2f}s"


class Bench(cli.Application):
    minutes = cli.SwitchAttr("--minutes", float, default=5.0, help="Total budget")

    def main(self) -> None:
        set_default_processes(os.process_cpu_count() or 1)
        start = time.perf_counter()
        strategies_as_written(200)
        spent = time.perf_counter() - start
        scaled_families(max(10.0, self.minutes * 60 - spent))


if __name__ == "__main__":
    Bench.run()

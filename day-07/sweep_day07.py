"""Run the Day 7 solvers over growing puzzle sizes, to measure how their cost grows.

    uv run python day-07/sweep_day07.py [--sizes 1000,3000,10000,30000,100000] [--budget 10] [--seed 0]

For each trap of generate_day07.py alone, then all of them together, it builds
a puzzle at each size and runs every solver on it. It prints the operation
counts (worklist: instruction checks; backward: goals visited, Extend and
Check; hybrid: both) and the wall times in milliseconds. Under each trap, a
`slope` row gives the growth exponent between the smallest and largest size a
solver ran at: the slope of log(cost) against log(instructions). 1 is linear,
2 quadratic.

Some traps make a solver blow up. So a solver is skipped (`-`) at a size where
its predicted time would pass `--budget` seconds. The prediction carries on the
growth seen between the two sizes before. lstsq solves a dense system, cubic in
the size, so it only runs up to LSTSQ_MAX instructions.
"""

import gc
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from plumbum import cli

from day07_backward import part1_backward_cost
from day07_forward import part1_worklist_cost
from day07_hybrid import part1_hybrid_cost
from day07_lstsq import part1_lstsq
from day07_rules import Instructions
from generate_day07 import TRAPS, Puzzle, generated

LSTSQ_MAX = 3000
QUICK_MS = 100.0  # runs faster than this are repeated, and the best of 3 kept

Counted = Callable[[Instructions, str], tuple[str, int]]


def lstsq_cost(data: Instructions, target: str) -> tuple[str, int]:
    """lstsq has no count of its own: 0."""
    return part1_lstsq(data, target), 0


SOLVERS: dict[str, Counted] = {
    "worklist": part1_worklist_cost,
    "backward": part1_backward_cost,
    "hybrid": part1_hybrid_cost,
    "lstsq": lstsq_cost,
}
COUNTED = ("worklist", "backward", "hybrid")


@dataclass(frozen=True)
class Run:
    size: int  # instructions
    count: int
    ms: float


def run(solver: Counted, puzzle: Puzzle) -> Run:
    """The solver's count and best wall time on the puzzle; it must find the answer."""

    def once() -> tuple[int, float]:
        start = time.perf_counter()
        answer, count = solver(puzzle.instructions, puzzle.target)
        ms = (time.perf_counter() - start) * 1000
        assert answer == puzzle.answer, (answer, puzzle.answer)
        return count, ms

    count, ms = once()
    if ms < QUICK_MS:
        ms = min(ms, *(once()[1] for _ in range(2)))
    return Run(len(puzzle.instructions), count, ms)


def slope(first: Run, last: Run, value: Callable[[Run], float]) -> float | None:
    """The growth exponent between two runs, or None when it cannot be told."""
    if last.size == first.size or value(first) <= 0 or value(last) <= 0:
        return None
    return math.log(value(last) / value(first)) / math.log(last.size / first.size)


def growth(runs: list[Run], value: Callable[[Run], float]) -> float | None:
    """The growth exponent from the first run to the last, or None with fewer than two."""
    return slope(runs[0], runs[-1], value) if len(runs) > 1 else None


def predicted_ms(runs: list[Run], size: int) -> float:
    """The predicted time at `size`, from the growth between the last two runs, taken as at least linear."""
    if not runs:
        return 0.0
    exponent = max(1.0, growth(runs[-2:], lambda run: run.ms) or 1.0)
    return runs[-1].ms * math.pow(size / runs[-1].size, exponent)


@dataclass
class Sweep:
    """Every solver's runs on one trap, size by size."""

    runs: dict[str, list[Run]] = field(default_factory=lambda: {name: [] for name in SOLVERS})

    def skips(self, name: str, size: int, budget_ms: float) -> bool:
        if name == "lstsq" and size > LSTSQ_MAX:
            return True
        return predicted_ms(self.runs[name], size) > budget_ms


def cell(value: float | None, digits: int = 0) -> str:
    return f"{'-':>9}" if value is None else f"{value:>9.{digits}f}"


def header() -> str:
    counts = " ".join(f"{name:>9}" for name in COUNTED)
    times = " ".join(f"{name + ' ms':>9}" for name in SOLVERS)
    return f"{'trap':<18} {'size':>7} {'instr':>7} | {counts} | {times}"


class SweepApp(cli.Application):
    """Time the Day 7 solvers on generated puzzles of growing size."""

    sizes = cli.SwitchAttr("--sizes", str, default="1000,3000,10000,30000,100000", help="comma-separated puzzle sizes")
    budget = cli.SwitchAttr("--budget", float, default=10.0, help="skip a solver whose predicted time passes this, in seconds")
    seed_value = cli.SwitchAttr("--seed", int, default=0, help="the generator's seed")

    def main(self) -> None:
        sizes = [int(size) for size in self.sizes.split(",")]
        print(header())
        for traps in [*(frozenset({trap}) for trap in TRAPS), frozenset(TRAPS)]:
            label = "all traps" if len(traps) > 1 else next(iter(traps))
            sweep = Sweep()
            for size in sizes:
                puzzle = generated(size, traps, self.seed_value)
                # Hide the puzzle from the garbage collector, so the times count
                # the solvers' own garbage, not rescans of the input.
                gc.collect()
                gc.freeze()
                done: dict[str, Run | None] = {}
                for name, solver in SOLVERS.items():
                    skipped = sweep.skips(name, len(puzzle.instructions), self.budget * 1000)
                    done[name] = None if skipped else run(solver, puzzle)
                    if (result := done[name]) is not None:
                        sweep.runs[name].append(result)
                gc.unfreeze()
                counts = " ".join(cell(None if (r := done[name]) is None else r.count) for name in COUNTED)
                times = " ".join(cell(None if (r := done[name]) is None else r.ms, 1) for name in SOLVERS)
                print(f"{label:<18} {size:>7} {len(puzzle.instructions):>7} | {counts} | {times}", flush=True)
            count_slopes = " ".join(cell(growth(sweep.runs[name], lambda run: run.count), 2) for name in COUNTED)
            ms_slopes = " ".join(cell(growth(sweep.runs[name], lambda run: run.ms), 2) for name in SOLVERS)
            print(f"{'  slope':<18} {'':>7} {'':>7} | {count_slopes} | {ms_slopes}\n", flush=True)


if __name__ == "__main__":
    SweepApp.run()

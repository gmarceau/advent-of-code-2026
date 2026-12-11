"""Compare the Day 7 solvers' costs: operation counts and wall times.

    uv run python day-07/bench_day07.py [--examples 200] [--scale 10] [--seed 0]

Two parts:

1. Worst cases. A Hypothesis search over `puzzles()` (the generator in
   test_day07_properties.py), with `hypothesis.target()` pushing up, in turn:
     worklist / hybrid   where the hybrid beats the forward search most
     backward / hybrid   where the hybrid beats the backward search most
     hybrid / bound      the hybrid's cost over 2 * min(worklist, closure
                         bound), the bound its docstring promises: at most 1
   Each search prints the worst puzzle it found, with every solver's counts.

2. Wall times. Every solver on the real input, and on a few large puzzles
   drawn with `puzzles(traps, scale)`: one per trap alone, and one with all.

Each solver counts in its own unit, so the counts are not directly comparable:
`worklist` counts instruction checks, `backward` counts the goals it visits
(Extend and Check), `hybrid` counts both. `lstsq` has no count. The counts
leave out the indexes the solvers build before they start, which take Theta(N)
time: `waiting_on` (worklist, hybrid) and the backward `Index` (backward, hybrid).
The solver times include them; the `waiting ms` and `index ms` columns time
each one alone. The times are the best of REPEATS runs, in milliseconds.
"""

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from hypothesis import HealthCheck, Phase, given, seed, settings, target
from plumbum import cli, local

HERE = local.path(__file__).dirname

from day07_backward import index_of, part1_backward_cost  # noqa: E402
from day07_forward import part1_worklist_cost, waiting_on  # noqa: E402
from day07_hybrid import part1_hybrid_cost  # noqa: E402
from day07_lstsq import part1_lstsq  # noqa: E402
from day07_rules import Instructions, parse  # noqa: E402
from test_day07_hybrid import closure_bound  # noqa: E402
from test_day07_properties import TRAPS, Puzzle, puzzles  # noqa: E402

REPEATS = 5
SOLVERS = ("worklist", "backward", "hybrid", "lstsq")
INDEXES = {"waiting": waiting_on, "index": index_of}  # built by the solvers, timed alone
RATIOS = {
    "worklist / hybrid": lambda c: c["worklist"] / c["hybrid"],
    "backward / hybrid": lambda c: c["backward"] / c["hybrid"],
    "hybrid / bound": lambda c: c["hybrid"] / (2 * min(c["worklist"], c["closure"])),
}
Costs = dict[str, int]


COUNTED: dict[str, Callable[[Instructions, str], tuple[str, int]]] = {
    "worklist": part1_worklist_cost,
    "backward": part1_backward_cost,
    "hybrid": part1_hybrid_cost,
}


def costs(data: Instructions, target_name: str, answer: str = "18916,12073") -> Costs:
    """Every counted solver's cost, each must find `answer`; plus the closure bound."""
    found = {name: solver(data, target_name) for name, solver in COUNTED.items()}
    assert all(located == answer for located, _cost in found.values()), found
    return {**{name: cost for name, (_located, cost) in found.items()}, "closure": closure_bound(data, target_name)}


def puzzle_costs(puzzle: Puzzle) -> Costs:
    return costs(puzzle.instructions, puzzle.target, puzzle.answer)


def best_ms(run: Callable[[], object]) -> float:
    """The fastest of REPEATS runs, in milliseconds."""
    def once() -> float:
        start = time.perf_counter()
        run()
        return (time.perf_counter() - start) * 1000
    return min(once() for _ in range(REPEATS))


def wall_times(data: Instructions, target_name: str) -> dict[str, float]:
    """Every solver's best wall time, lstsq included, then each index's alone."""
    timed: dict[str, Callable[[], object]] = {
        **{name: partial(solver, data, target_name) for name, solver in COUNTED.items()},
        "lstsq": partial(part1_lstsq, data, target_name),
        **{name: partial(build, data) for name, build in INDEXES.items()},
    }
    return {name: best_ms(run) for name, run in timed.items()}


@dataclass
class Worst:
    """The worst puzzle found so far for one ratio."""

    ratio: float = 0.0
    puzzle: Puzzle | None = None
    costs: Costs | None = None


def search_worst(label: str, examples: int, seed_value: int) -> Worst:
    """Hypothesis's targeted search for the puzzle that maximizes `RATIOS[label]`."""
    worst = Worst()

    @seed(seed_value)
    @settings(
        max_examples=examples,
        database=None,
        deadline=None,
        phases=[Phase.generate, Phase.target],
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )
    @given(puzzles())
    def probe(puzzle: Puzzle) -> None:
        found = puzzle_costs(puzzle)
        ratio = RATIOS[label](found)
        target(ratio, label=label)
        if ratio > worst.ratio:
            worst.ratio, worst.puzzle, worst.costs = ratio, puzzle, found

    probe()
    return worst


def draw_large(traps: frozenset[str], scale: int, seed_value: int) -> Puzzle:
    """The largest of a few puzzles drawn with `traps` at `scale`."""
    drawn: list[Puzzle] = []

    @seed(seed_value)
    @settings(max_examples=3, database=None, deadline=None, phases=[Phase.generate], suppress_health_check=list(HealthCheck))
    @given(puzzles(traps, scale))
    def keep(puzzle: Puzzle) -> None:
        drawn.append(puzzle)

    keep()
    return max(drawn, key=lambda puzzle: len(puzzle.instructions))


def cost_row(costs_: Costs) -> str:
    return " ".join(f"{costs_[name]:>9}" for name in COUNTED)


def time_row(times: dict[str, float]) -> str:
    return " ".join(f"{times[name]:>9.1f}" for name in (*SOLVERS, *INDEXES))


def report(label: str, data: Instructions, target_name: str, costs_: Costs) -> None:
    times = wall_times(data, target_name)
    print(f"{label:<28} {len(data):>6} | {cost_row(costs_)} | {time_row(times)}")


class Bench(cli.Application):
    """Compare the Day 7 solvers on worst-case and large inputs."""

    examples = cli.SwitchAttr("--examples", int, default=200, help="Hypothesis examples per worst-case search")
    scale = cli.SwitchAttr("--scale", int, default=10, help="size multiplier for the large puzzles")
    seed_value = cli.SwitchAttr("--seed", int, default=0, help="Hypothesis seed, for reproducible runs")

    def main(self) -> None:
        counts = " ".join(f"{name:>9}" for name in COUNTED)
        times = " ".join(f"{name + ' ms':>9}" for name in (*SOLVERS, *INDEXES))
        print(f"{'input':<28} {'instr':>6} | {counts} | {times}")

        # The real input.
        data = parse((HERE / "input.txt").read())
        report("real input", data, "SHOVEL", costs(data, "SHOVEL"))

        # Large drawn puzzles: each trap alone, then all of them.
        for traps in [*(frozenset({trap}) for trap in TRAPS), frozenset(TRAPS)]:
            puzzle = draw_large(traps, self.scale, self.seed_value)
            name = "all traps" if len(traps) > 1 else next(iter(traps))
            report(f"x{self.scale} {name}", puzzle.instructions, puzzle.target, puzzle_costs(puzzle))

        # The worst cases for each ratio.
        print()
        for label in RATIOS:
            worst = search_worst(label, self.examples, self.seed_value)
            assert worst.puzzle is not None and worst.costs is not None
            report(f"max {label} {worst.ratio:.2f}", worst.puzzle.instructions, worst.puzzle.target, worst.costs)
        sys.stdout.flush()


if __name__ == "__main__":
    Bench.run()

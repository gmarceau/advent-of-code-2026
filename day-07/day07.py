"""Advent of Code 2026, Day 7: Lava Flows. See problem.md.

The searches live in day07_forward, day07_backward, day07_hybrid and
day07_lstsq, on the shared rules of day07_rules.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from plumbum import LocalPath, cli, local

from day07_backward import part1_backward_cost
from day07_forward import part1, part1_worklist_cost
from day07_hybrid import part1_hybrid_cost
from day07_lstsq import part1_lstsq
from day07_rules import Instructions, parse

__all__ = ["Day07", "parse", "part1", "part2", "timed"]

HERE = local.path(__file__).dirname


def timed(solver: Callable[[Instructions], tuple[str, int]], data: Instructions) -> tuple[str, int, float]:
    """The solver's answer and operation count, with its wall time in milliseconds."""
    start = time.perf_counter()
    answer, cost = solver(data)
    return answer, cost, (time.perf_counter() - start) * 1000


def part2(data: Instructions) -> str:
    """Where the X is.

    No search finds it. X depends on a name that is never defined, and only a
    `between` used in reverse fixes its place. The linear system handles that
    with no extra code.
    """
    return part1_lstsq(data, target="X")


class Day07(cli.Application):
    """Solve Day 7 for INPUT_FILE (default: input.txt next to this script)."""

    @cli.positional(cli.ExistingFile)
    def main(self, input_file: LocalPath = HERE / "input.txt") -> None:
        data = parse(input_file.read())
        print("Part 1:", part1(data))
        answer, cost, ms = timed(part1_worklist_cost, data)
        print(f"Part 1 (worklist): {answer}, after {cost} instruction checks, {ms:.1f} ms")
        answer, cost, ms = timed(part1_backward_cost, data)
        print(f"Part 1 (backward): {answer}, after {cost} goals visited, {ms:.1f} ms")
        answer, cost, ms = timed(part1_hybrid_cost, data)
        print(f"Part 1 (hybrid):   {answer}, after {cost} checks plus goals, {ms:.1f} ms")
        try:
            print("Part 2:", part2(data))
        except NotImplementedError:
            print("Part 2: not implemented")


if __name__ == "__main__":
    Day07.run()

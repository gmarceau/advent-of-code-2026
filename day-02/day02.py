"""Advent of Code 2026, Day 2: Fulminating Farmland. See problem.md."""

from functools import cache
from itertools import pairwise

from plumbum import LocalPath, cli, local

HERE = local.path(__file__).dirname


COLORS = "roygbv"  # the waypoints repeat in this order, starting on red

@cache
def jump(here: str, there: str) -> int:
    """Distance from a `here` waypoint to the next `there` one.

    Same color is a full lap of 6, not 0.
    """
    return (COLORS.index(there) - COLORS.index(here)) % 6 or 6


def parse(text: str | bytes) -> str:
    assert isinstance(text, str)
    return text.strip()


def part1(program: str) -> int:
    # The robot starts on red, then hops color to color through the program.
    return sum(jump(here, there) for here, there in pairwise("r" + program))


def part2(program: str) -> int:
    # The Elves' greedy order is all the reds, then the other colors in
    # descending order (v...v b...b ... o...o). Every jump is a full lap of 6
    # except the single climb from red to the first non-red, which falls short
    # of a lap by 6 - (the smallest non-red color, where the robot ends up).
    non_reds = [COLORS.index(c) for c in program if c != "r"]
    if not non_reds:
        return 6 * len(program)
    return 6 * len(program) - 6 + min(non_reds)


class Day02(cli.Application):
    """Solve Day 2 for INPUT_FILE (default: input.txt next to this script)."""

    @cli.positional(cli.ExistingFile)
    def main(self, input_file: LocalPath = HERE / "input.txt") -> None:
        data = parse(input_file.read())
        print("Part 1:", part1(data))
        try:
            print("Part 2:", part2(data))
        except NotImplementedError:
            print("Part 2: not implemented")


if __name__ == "__main__":
    Day02.run()

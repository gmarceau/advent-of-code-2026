"""Advent of Code 2026, Day 1: Dusty Shed. See problem.md."""

import math

from plumbum import LocalPath, cli, local
from triefocals import count_by

HERE = local.path(__file__).dirname


def parse(text: str | bytes) -> list[int]:
    return [int(line) for line in text.split()]


def part1(ids: list[int]) -> int:
    counts = count_by(ids)  # Map[id, occurrences]
    most_common = sorted(counts, key=lambda i: counts[i], reverse=True)[:3]
    return math.prod(most_common)


def part2(ids: list[int]) -> int:
    counts = count_by(ids)  # Map[id, occurrences]
    least_common = sorted(counts, key=lambda i: counts[i])[:3]
    return math.prod(least_common)


class Day01(cli.Application):
    """Solve Day 1 for INPUT_FILE (default: input.txt next to this script)."""

    @cli.positional(cli.ExistingFile)
    def main(self, input_file: LocalPath = HERE / "input.txt") -> None:
        ids = parse(input_file.read())
        print("Part 1:", part1(ids))
        try:
            print("Part 2:", part2(ids))
        except NotImplementedError:
            print("Part 2: not implemented")


if __name__ == "__main__":
    Day01.run()

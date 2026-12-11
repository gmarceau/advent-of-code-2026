"""Advent of Code 2026, Day 5: Rhythmic Factory. See problem.md."""

import math
import re

from plumbum import LocalPath, cli, local

HERE = local.path(__file__).dirname


def parse(text: str | bytes) -> list[str]:
    """The button labels, without brackets: ["9", "*9", "1->9", "oct", ...]."""
    return re.findall(r"\[([^\]]+)\]", str(text))


def press(value: int, button: str) -> int:
    """The displayed value after pressing `button` on a screen showing `value`."""
    digits = str(value)
    match button[0], button[1:]:
        case "*", a:
            return value * int(a)
        case "/", a:
            return value // int(a)
        case _ if button == "oct":
            return int(f"{value:o}")
        case _ if button == "bksp":
            return int(digits[:-1] or 0)
        case _ if "->" in button:
            a, b = button.split("->")
            return int(digits.replace(a, b))
        case _:
            return int(button if value == 0 else digits + button)


def reachable(
    buttons: list[str], presses: float = math.inf, limit: float = math.inf
) -> set[int]:
    """Every value reachable from 0 in at most `presses` presses, where a press
    whose result would exceed `limit` does nothing."""

    def step(value: int, button: str) -> int:
        result = press(value, button)
        return result if result <= limit else value

    seen = frontier = {0}
    while frontier and presses > 0:
        frontier = {step(v, b) for v in frontier for b in buttons} - seen
        seen = seen | frontier
        presses -= 1
    return seen


def part1(data: list[str]) -> int:
    return sum(reachable(data, presses=3))


def part2(data: list[str]) -> int:
    return sum(reachable(data, limit=9999))


class Day05(cli.Application):
    """Solve Day 5 for INPUT_FILE (default: input.txt next to this script)."""

    @cli.positional(cli.ExistingFile)
    def main(self, input_file: LocalPath = HERE / "input.txt") -> None:
        data = parse(input_file.read())
        print("Part 1:", part1(data))
        try:
            print("Part 2:", part2(data))
        except NotImplementedError:
            print("Part 2: not implemented")


if __name__ == "__main__":
    Day05.run()

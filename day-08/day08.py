"""Advent of Code 2026, Day 8: Word Pass. See problem.md.

Positions are 0-based throughout: the puzzle's "Nth letter" is position N - 1.
Step N copies the N letters at positions N - 1 to 2N - 2, in reverse, to the
end of the string. Each step reads one letter further right than the one
before, so the string is only ever read near its start; its far end matters
only where the password sits. Both solvers use that to handle a huge
password start.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import reduce
from math import isqrt

from immutables import Map
from plumbum import LocalPath, cli, local
from triefocals import merge, unset

HERE = local.path(__file__).dirname

type Deque = Map[int, str]  # letters by absolute position: drop the front, add at the end, index anywhere

PART2_SHIFT = 100_000_000_000_000  # part 2 adds this to the password start


@dataclass(frozen=True)
class Puzzle:
    seed: str
    start: int  # 1-based, as the puzzle gives it
    length: int

    @property
    def password(self) -> range:
        """The positions of the password's letters."""
        return range(self.start - 1, self.start - 1 + self.length)


def parse(text: str | bytes) -> Puzzle:
    """The puzzle from `Seed: abcde`, `Password start: 60`, `Password length: 8`."""
    seed, start, length = (line.split(": ")[1] for line in str(text).splitlines())
    return Puzzle(seed, int(start), int(length))


def length_after(seed_length: int, steps: int) -> int:
    """How long the string is after that many steps: step N adds N letters."""
    return seed_length + steps * (steps + 1) // 2


def steps_to_reach(seed_length: int, end: int) -> int:
    """The fewest steps after which the string has at least `end` letters."""
    # The steps must add `gap` letters, and n steps add the triangle number n(n+1)/2.
    gap = end - seed_length
    if gap <= 0:
        return 0
    # isqrt solves n(n+1)/2 <= gap for the largest n; one more step if that falls short.
    steps = (isqrt(8 * gap + 1) - 1) // 2
    return steps if length_after(seed_length, steps) >= end else steps + 1


def source_of(step: int, offset: int) -> int:
    """Where step's copy read the letter it wrote `offset` letters into its copy.

    The copy is reversed: its first letter comes from the last position read, 2 * step - 2.
    """
    return 2 * step - 2 - offset


def overlap(a: range, b: range) -> range:
    """The positions in both ranges."""
    return range(max(a.start, b.start), min(a.stop, b.stop))


def extended(letters: Deque, step: int, puzzle: Puzzle, reads: range) -> Deque:
    """The deque after the step: the letters someone will need copied, the front dropped."""
    # Where this step's copy lands, at the end of the string.
    first = length_after(len(puzzle.seed), step - 1)
    copy = range(first, first + step)
    # Keep only the copied letters a later step reads or the password needs.
    written: Deque = Map(
        (position, letters[source_of(step, position - first)])
        for wanted in (reads, puzzle.password)
        for position in overlap(copy, wanted)
    )
    # Later steps read from position `step` on, so this step's first source letter
    # is never read again; drop it unless it is part of the password.
    front = step - 1
    remaining = letters if front in puzzle.password else unset(letters, [front])
    return merge(remaining, written)


def part1(puzzle: Puzzle) -> str:
    """The password, extending the seed in a deque that keeps only the letters still needed."""
    # Run just enough steps for the string to reach past the password.
    steps = steps_to_reach(len(puzzle.seed), puzzle.password.stop)
    # The last step reads up to position 2 * steps - 2; nothing ever reads further.
    reads = range(0, 2 * steps - 1)
    # Start from the seed, then let each step extend the deque.
    seed: Deque = Map(enumerate(puzzle.seed))
    letters = reduce(lambda deque, step: extended(deque, step, puzzle, reads), range(1, steps + 1), seed)
    return "".join(letters[position] for position in puzzle.password)


def letter_at(seed: str, position: int) -> str:
    """The letter at the position, traced back through the copies that put it there."""
    # Every chain of copies starts in the seed.
    if position < len(seed):
        return seed[position]
    # The step that wrote this position, and how far into its copy the position is.
    step = steps_to_reach(len(seed), position + 1)
    offset = position - length_after(len(seed), step - 1)
    # The letter is whatever sat where that step read it from.
    return letter_at(seed, source_of(step, offset))


def part1_backtrack(puzzle: Puzzle) -> str:
    """The password again, tracing each letter back to the seed without building the string."""
    return "".join(letter_at(puzzle.seed, position) for position in puzzle.password)


def part2(puzzle: Puzzle) -> str:
    """The password once the start moves 100 trillion letters further.

    The deque would need about 14 million steps to get there, so this traces back instead.
    """
    return part1_backtrack(replace(puzzle, start=puzzle.start + PART2_SHIFT))


class Day08(cli.Application):
    """Solve Day 8 for INPUT_FILE (default: input.txt next to this script)."""

    @cli.positional(cli.ExistingFile)
    def main(self, input_file: LocalPath = HERE / "input.txt") -> None:
        puzzle = parse(input_file.read())
        print("Part 1:", part1(puzzle))
        print("Part 1 (backtrack):", part1_backtrack(puzzle))
        try:
            print("Part 2:", part2(puzzle))
        except NotImplementedError:
            print("Part 2: not implemented")


if __name__ == "__main__":
    Day08.run()

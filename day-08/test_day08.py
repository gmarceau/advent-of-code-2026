from collections.abc import Callable
from functools import reduce

import pytest
from hypothesis import given
from hypothesis import strategies as st
from plumbum import local

from day08 import Puzzle, length_after, parse, part1, part1_backtrack, part2, steps_to_reach

HERE = local.path(__file__).dirname
EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def naive(puzzle: Puzzle) -> str:
    """The password from the whole string, built step by step as the puzzle tells."""
    # Step N appends the N letters from position N - 1, reversed.
    steps = steps_to_reach(len(puzzle.seed), puzzle.password.stop)
    text = reduce(lambda text, n: text + text[n - 1 : 2 * n - 1][::-1], range(1, steps + 1), puzzle.seed)
    return text[puzzle.password.start : puzzle.password.stop]


def test_parse() -> None:
    assert EXAMPLE == Puzzle("abcde", 60, 8)


def test_steps_to_reach() -> None:
    # The example needs 11 steps: 10 give 60 letters, 11 give 71, and the password ends at 67.
    assert steps_to_reach(5, 67) == 11
    assert length_after(5, 10) == 60
    # Exactly reaching the end is enough; already long enough takes no step.
    assert steps_to_reach(5, length_after(5, 11)) == 11
    assert steps_to_reach(5, 3) == 0


@pytest.mark.parametrize("solver", [naive, part1, part1_backtrack])
def test_part1_example(solver: Callable[[Puzzle], str]) -> None:
    assert solver(EXAMPLE) == "dceacbed"


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_input() -> None:
    puzzle = parse(INPUT_FILE.read())
    assert part1(puzzle) == part1_backtrack(puzzle) == naive(puzzle) == "cjnrskcjnpwnrwcj"  # accepted


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part2_input() -> None:
    assert part2(parse(INPUT_FILE.read())) == "npwsknjnpwskcjrn"  # accepted


def test_huge_start() -> None:
    # A billion-letter string in 44,721 steps: the deque peaks near 89,000 letters, the backtrack keeps none.
    puzzle = Puzzle("spwrnjck", 10**9, 16)
    assert part1(puzzle) == part1_backtrack(puzzle)


# Seeds of 2 letters or more: with 1, step 2 would read a letter not written yet.
puzzles = st.builds(
    Puzzle,
    seed=st.text(alphabet="abcdefgh", min_size=2, max_size=10),
    start=st.integers(min_value=1, max_value=3000),
    length=st.integers(min_value=1, max_value=30),
)


@given(puzzles)
def test_solvers_agree_with_the_naive_string(puzzle: Puzzle) -> None:
    assert part1(puzzle) == part1_backtrack(puzzle) == naive(puzzle)

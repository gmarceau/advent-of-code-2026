"""Tests for the seeded generator: its instructions hold at the true points,
every solver finds the answer, and each trap appears. Small sizes, so lstsq
runs too."""

import sys
from collections import Counter
from collections.abc import Callable

import pytest
from plumbum import local

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from day07 import part1  # noqa: E402
from day07_backward import Definitions, backward, definitions_of, part1_backward  # noqa: E402
from day07_forward import generations  # noqa: E402
from day07_hybrid import part1_hybrid  # noqa: E402
from day07_lstsq import part1_lstsq  # noqa: E402
from day07_rules import Between, Instructions, dependencies, locate  # noqa: E402
from generate_day07 import TRAPS, Puzzle, generated  # noqa: E402
from test_day07_properties import first_dependencies, generations_to_locate, reachable  # noqa: E402

SIZE = 400
SHAPES = [*(frozenset({trap}) for trap in TRAPS), frozenset(TRAPS)]


def label(traps: frozenset[str]) -> str:
    return "all traps" if len(traps) > 1 else next(iter(traps))


@pytest.fixture(params=[(traps, seed) for traps in SHAPES for seed in range(3)], ids=lambda p: f"{label(p[0])}-{p[1]}")
def puzzle(request: pytest.FixtureRequest) -> Puzzle:
    traps, seed = request.param
    return generated(SIZE, traps, seed)


def alone(trap: str) -> list[Puzzle]:
    return [generated(SIZE, frozenset({trap}), seed) for seed in range(3)]


# The generator keeps its promises.


def test_every_instruction_holds_at_the_true_points(puzzle: Puzzle) -> None:
    for instruction in puzzle.instructions:
        assert locate(instruction.rule, puzzle.points) == puzzle.points[instruction.name]


def test_the_size_is_about_right(puzzle: Puzzle) -> None:
    assert SIZE // 2 <= len(puzzle.instructions) <= 2 * SIZE


def test_the_same_seed_gives_the_same_puzzle() -> None:
    assert generated(SIZE, frozenset(TRAPS), 7) == generated(SIZE, frozenset(TRAPS), 7)


@pytest.mark.parametrize("solver", [part1, part1_backward, part1_hybrid, part1_lstsq])
def test_every_solver_finds_the_answer(puzzle: Puzzle, solver: Callable[[Instructions, str], str]) -> None:
    assert solver(puzzle.instructions, puzzle.target) == puzzle.answer


# Each trap appears.


def never_located(puzzle: Puzzle) -> set[str]:
    *_, last = generations(puzzle.instructions)
    return {instruction.name for instruction in puzzle.instructions} - set(last.known)


@pytest.mark.parametrize("puzzle", alone("long chain"))
def test_long_chain_takes_many_generations(puzzle: Puzzle) -> None:
    assert generations_to_locate(puzzle.instructions, puzzle.target) > SIZE // 4


@pytest.mark.parametrize("puzzle", alone("unrelated regions"))
def test_unrelated_regions_are_located_but_never_visited_backward(puzzle: Puzzle) -> None:
    *_, forward = generations(puzzle.instructions)
    *_, search = backward(puzzle.instructions, puzzle.target)
    assert len(set(forward.known) - set(search.known)) >= SIZE // 4


def deep_dead_end_first(definitions: Definitions, name: str) -> bool:
    """Whether `name`'s first definition leads 10 steps or more down to an
    undefined name, and it has another definition."""
    *walk, bottom = first_dependencies(definitions, name)
    return bottom not in definitions and len(walk) >= 10 and len(definitions[name]) > 1


@pytest.mark.parametrize("puzzle", alone("dead ends"))
def test_dead_ends_are_deep_and_come_first(puzzle: Puzzle) -> None:
    definitions = definitions_of(puzzle.instructions)
    assert any(deep_dead_end_first(definitions, name) for name in definitions)


@pytest.mark.parametrize("puzzle", alone("cycles"))
def test_cycles_appear(puzzle: Puzzle) -> None:
    definitions = definitions_of(puzzle.instructions)
    assert any(name in reachable(definitions, name) for name in definitions)


@pytest.mark.parametrize("puzzle", alone("undefined names"))
def test_undefined_names_appear_among_the_definitions(puzzle: Puzzle) -> None:
    definitions = definitions_of(puzzle.instructions)
    assert any(dep not in definitions for rules in definitions.values() for rule in rules for dep in dependencies(rule))


@pytest.mark.parametrize("puzzle", alone("shared dead ends"))
def test_shared_dead_ends_are_shared_and_doubled(puzzle: Puzzle) -> None:
    definitions = definitions_of(puzzle.instructions)
    dead = never_located(puzzle)
    # Many definitions lead into the same dead name.
    leading = Counter(dep for rules in definitions.values() for rule in rules for dep in dependencies(rule) if dep in dead)
    assert max(leading.values()) >= SIZE // 8
    # And a tower: dead names defined twice.
    assert sum(len(definitions[name]) == 2 for name in dead) >= 3


@pytest.mark.parametrize("puzzle", alone("cycle and sibling"))
def test_cycle_and_sibling_appears(puzzle: Puzzle) -> None:
    definitions = definitions_of(puzzle.instructions)
    match definitions["X"]:
        # Not an `at` after the decoy: the backward search would try it first.
        case (Between(first=y), Between(), *_):
            assert "X" in reachable(definitions, y)
        case rules:
            pytest.fail(f"X is defined by {rules}")


@pytest.mark.parametrize("puzzle", alone("hub"))
def test_a_hub_has_a_wide_fan_out(puzzle: Puzzle) -> None:
    fanout = Counter(dep for instruction in puzzle.instructions for dep in dependencies(instruction.rule))
    assert max(fanout.values()) >= SIZE // 4

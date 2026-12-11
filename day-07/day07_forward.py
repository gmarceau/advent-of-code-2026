"""Day 7 part 1, the forward search.

It starts from the `at`s and locates names round by round. Each round is a
generation. It is a worklist search: a round checks only the instructions that
wait on a name the round before located.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import dataclass

import pydash as _
from immutables import Map
from plumbum import local
from triefocals import group_by, map_values, merge

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402
from day07_rules import Instruction, Instructions, Known, dependencies, locate  # noqa: E402


def newly_located(data: Instructions, known: Known) -> Iterator[tuple[str, Point]]:
    """The names not located yet that these instructions can locate now, with their points."""
    # Try every instruction for a name not located yet.
    candidates = (
        (instruction.name, locate(instruction.rule, known))
        for instruction in data
        if instruction.name not in known
    )
    # Keep the ones whose inputs are all known.
    return ((name, point) for name, point in candidates if point is not None)


Waiting = Map[str, Instructions]  # each name, and the instructions that need it


@dataclass(frozen=True)
class Wait:
    """`instruction` waits on `name` to be located."""

    name: str
    instruction: Instruction


def waiting_on(data: Instructions) -> Waiting:
    """Index the instructions by each name they depend on.

    `Z is between X and Y` waits on both X and Y.
    """
    # One wait for each instruction and each name it depends on. A name
    # counts once, so `X is between Y and Y` is not checked twice.
    waits = (Wait(dep, instruction) for instruction in data for dep in _.uniq(dependencies(instruction.rule)))
    # Group the waits by name, in input order. Appending to a list is O(1), so
    # even a name with thousands of dependents (a hub) takes linear time.
    groups = group_by(waits, lambda wait: wait.name)
    # Turn each group into a tuple of its instructions, once.
    return map_values(groups, lambda group: tuple(wait.instruction for wait in group))


@dataclass(frozen=True)
class Generation:
    """One generation of the forward search."""

    known: Known  # every name located so far
    fresh: Known  # the names this generation located
    cost: int  # the instruction checks so far, this generation's included
    pending: Instructions  # what the next generation will check; their count is its cost


def generation_zero(data: Instructions) -> Generation:
    """The state before the first generation: nothing located, and the `at`s (which need no other name) pending."""
    ats = tuple(instruction for instruction in data if not dependencies(instruction.rule))
    return Generation(known=Map(), fresh=Map(), cost=0, pending=ats)


def next_generation(generation: Generation, waiting: Waiting) -> Generation:
    """Check the pending instructions, then queue the ones that wait on the names just located."""
    # Locate what the pending instructions can. Only the new names are merged,
    # so merging costs no more than locating, and the total stays linear.
    fresh = Map(newly_located(generation.pending, generation.known))
    known = merge(generation.known, fresh)
    cost = generation.cost + len(generation.pending)
    # Next, check only the instructions waiting on a name just located.
    pending = tuple(instruction for name in fresh for instruction in waiting.get(name, ()))
    return Generation(known, fresh, cost, pending)


def generations(data: Instructions) -> Iterator[Generation]:
    """The forward search, one generation at a time.

    A generation checks only the instructions that wait on a name the one
    before located. So each instruction is checked at most once per name it
    depends on, and the total work is linear. A name whose inputs are never
    defined, or that depends on itself, is never located. The stream ends when
    a generation locates nothing new, since then nothing is left to check.
    """
    waiting = waiting_on(data)
    generation = generation_zero(data)
    while generation.pending:
        generation = next_generation(generation, waiting)
        yield generation


def part1_worklist_cost(data: Instructions, target: str = "SHOVEL") -> tuple[str, int]:
    """Where the target is, by the worklist search, with its cost in instruction checks."""
    # Run generation by generation, until the target is located.
    generation = next(generation for generation in generations(data) if target in generation.known)
    return str(generation.known[target]), generation.cost


def part1(data: Instructions, target: str = "SHOVEL") -> str:
    """Where the target is, by the worklist search."""
    answer, _cost = part1_worklist_cost(data, target)
    return answer

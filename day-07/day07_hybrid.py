"""Day 7 part 1, the hybrid search: the forward and backward searches, taking turns."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import reduce

from day07_backward import Search, advance, index_of, search_zero, seeded, steps
from day07_forward import Generation, generation_zero, next_generation, waiting_on
from day07_rules import Instructions


@dataclass(frozen=True)
class Hybrid:
    """The forward and backward searches, side by side."""

    generation: Generation  # the forward search's latest generation
    # The backward search. It is given every name the forward search located,
    # so its `known` holds every name either search located.
    search: Search

    @property
    def cost(self) -> int:
        """Instruction checks plus goals visited."""
        return self.generation.cost + self.search.cost


def hybrid(data: Instructions, target: str) -> Iterator[Hybrid]:
    """The backward and forward searches, taking turns, backward first.

    Before each forward generation, the backward search gets as many goals as
    that generation will check. The backward search treats every name the
    forward search located as solved, so the two meet in the middle. The
    stream yields after every turn, so the search stops at the first turn
    that locates the target.

    The cost is at most 2 * min(F, bound_C). F is the cost of the forward
    search alone. bound_C is the number of names in the target's backward
    closure (the target and every name it depends on, directly or not), plus,
    for each instruction that defines one of them, 1 + its number of
    dependencies.

    Why: the forward half never looks at the backward half, so turn by turn
    it spends exactly what the forward search alone spends. The backward half
    never spends more than bound_C, whatever seeds it gets: each closure name
    is opened once, each of its definitions tried once, and each shortcut
    checked once per input. Both halves get the same budget each turn. So:

    - If the forward search finishes first, the backward one spent no more,
      at most F, so the total is at most 2F. And F is less than bound_C: the
      backward search goes first each turn, so with a budget of bound_C it
      would have finished already.
    - If the backward search finishes first, the forward one spent no more,
      since it only paid for the earlier turns. Both are at most
      min(F, bound_C).

    The bound is not twice the cost of the backward search alone: a seed can
    send the backward search down a branch it would otherwise have left early.
    """
    waiting = waiting_on(data)
    index = index_of(data)
    turn = Hybrid(generation_zero(data), search_zero(index, target))
    yield turn
    while turn.generation.pending:
        # The backward search's turn: as many goals as the next generation will check.
        turn = Hybrid(turn.generation, advance(turn.search, index, len(turn.generation.pending)))
        yield turn
        # The forward search's turn. Only its new names are passed to the
        # backward search, so that costs no more than locating them, and the
        # total stays linear.
        generation = next_generation(turn.generation, waiting)
        turn = Hybrid(generation, seeded(turn.search, generation.fresh))
        yield turn
    # The forward search has nothing left to check: the backward search finishes alone.
    last = reduce(lambda _earlier, search: search, steps(turn.search, index))
    yield Hybrid(turn.generation, last)


def part1_hybrid_cost(data: Instructions, target: str = "SHOVEL") -> tuple[str, int]:
    """part1 by the hybrid search, with its cost in checks plus goals."""
    # Take turns until either search locates the target.
    turn = next(turn for turn in hybrid(data, target) if target in turn.search.known)
    return str(turn.search.known[target]), turn.cost


def part1_hybrid(data: Instructions, target: str = "SHOVEL") -> str:
    """part1 again, by the hybrid search."""
    answer, _cost = part1_hybrid_cost(data, target)
    return answer

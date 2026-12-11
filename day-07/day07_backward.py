"""Day 7 part 1, the backward search: start at the target and work down through the names it needs. No step is ever undone."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import reduce

import pydash as _
from immutables import Map
from plumbum import local
from triefocals import count_by, group_by_with, map_values, merge, set_, unset, update

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402
from day07_rules import At, Between, From, Instruction, Instructions, Known, Rule, dependencies, locate  # noqa: E402


Set = Map[str, bool]  # a persistent set: each member maps to True
Definitions = Map[str, tuple[Rule, ...]]  # each name, and every rule that defines it
ZERO = Point(0, 0)


def definitions_of(data: Instructions) -> Definitions:
    """Index the rules by the name they define, in the input's order."""
    return group_by_with(
        data,
        lambda instruction: instruction.name,
        combine=lambda rules, instruction: (*rules, instruction.rule),
        initial=(),
    )


@dataclass(frozen=True)
class Link:
    """One link of a chain: once `name` is located, the head is `offset` away from it.

    `up` is the next link toward the head, or None for the head's own link.
    When a name has several definitions, the chains below it all share its
    link as `up`.
    """

    name: str
    offset: Point
    head: str
    up: Link | None


@dataclass(frozen=True)
class Index:
    """What the backward search looks up for each name, built once from the input."""

    definitions: Definitions  # each name, and every rule that defines it
    dependents: Map[str, int]  # each name, and how many instructions depend on it


RANK = {At: 0, From: 1, Between: 2}  # the order in which the search tries a name's definitions


def index_of(data: Instructions) -> Index:
    """The definitions and the dependents of every name in `data`.

    Each name's definitions come `at`s first, then `from`s, then `between`s,
    each kind in input order. An `at` locates its name in one visit, so it
    goes first.
    """
    definitions = map_values(definitions_of(data), lambda rules: tuple(sorted(rules, key=lambda rule: RANK[type(rule)])))
    # An instruction counts once per name it depends on: `between X and X` adds one to X, not two.
    distinct_dependencies = (dep for instruction in data for dep in _.uniq(dependencies(instruction.rule)))
    return Index(definitions, count_by(distinct_dependencies))


def ends_chain(index: Index, name: str) -> bool:
    """Whether a chain stops at `name`. If so, `name` is a junction and starts chains of its own.

    A name is a junction when more than one instruction depends on it, or when
    one of its definitions is a `between`. Any other name sits inside a chain:
    only one instruction leads to it, so the search reaches it at most once.
    """
    return index.dependents.get(name, 0) > 1 or any(
        isinstance(rule, Between) for rule in index.definitions.get(name, ())
    )


@dataclass(frozen=True)
class Placed:
    """The head is located: a fixed point plus the chain's offset."""

    name: str
    point: Point


@dataclass(frozen=True)
class Continued:
    """The chain grows by one link, to a name that is not a junction."""

    link: Link


@dataclass(frozen=True)
class Shortcut:
    """The chain reaches a junction: `instruction` locates the head directly from it."""

    instruction: Instruction  # Instruction(head, From(the summed offset, the junction))


@dataclass(frozen=True)
class Fork:
    """The head is between two names: `instruction` waits on both."""

    instruction: Instruction  # the Between definition itself


Growth = Placed | Continued | Shortcut | Fork  # what one rule does to a chain


def grown(index: Index, link: Link, rule: Rule) -> Growth:
    """What `rule`, one definition of `link.name`, does to the chain below `link`."""
    match rule:
        case At(point=point):
            # A fixed point: the head is the chain's offset away from it.
            return Placed(link.head, point + link.offset)
        case From(offset=offset, origin=origin) if ends_chain(index, origin):
            # A junction: the head is the two offsets, added, away from it.
            return Shortcut(Instruction(link.head, From(offset + link.offset, origin)))
        case From(offset=offset, origin=origin):
            # Not a junction: the chain goes on through it, adding the offsets.
            return Continued(Link(origin, offset + link.offset, link.head, link))
        case Between():
            # A name with a Between definition is a junction, so it heads its own chain.
            assert link.name == link.head
            return Fork(Instruction(link.name, rule))


type Stack[T] = tuple[T, Stack[T]] | None  # a persistent stack: its top and the rest, or None when empty


def pushed[T](items: Sequence[T], stack: Stack[T]) -> Stack[T]:
    """`stack` with `items` on top, the first one topmost.

    It costs one step per item, however deep the stack: the stack is shared, not copied.
    """
    return reduce(lambda below, item: (item, below), reversed(items), stack)


def from_top[T](stack: Stack[T]) -> Iterator[T]:
    """The items of `stack`, the top one first."""
    while stack is not None:
        item, stack = stack
        yield item


@dataclass(frozen=True)
class Extend:
    """Goal: try the definitions of `link.name` that are left, to grow the chain."""

    link: Link
    rules: tuple[Rule, ...]


@dataclass(frozen=True)
class Check:
    """Goal: a name that `instruction` (a shortcut or fork) needs was just located. See if it can locate its name now."""

    instruction: Instruction


Goal = Extend | Check
Goals = Stack[Goal]  # the open goals, the next one on top
# Each input; each name that waits on it; and that name's shortcuts and forks that wait on it.
Waiting = Map[str, Map[str, Stack[Instruction]]]
Watching = Map[str, Stack[str]]  # each name, and the inputs its shortcuts and forks wait on


@dataclass(frozen=True)
class Search:
    """The state of the backward search after one step."""

    goals: Goals  # what is left to do, the next goal on top
    known: Known  # the heads this search located, plus every seed
    opened: Set  # the names a chain has reached; each is opened only once
    waiting: Waiting  # the shortcuts and forks, by the inputs they wait on
    watching: Watching  # the same, by the name they locate
    cost: int  # the goals visited so far


def opened(search: Search, index: Index, link: Link) -> Search:
    """`search` with the chain grown to `link`, and a goal to try its name's definitions."""
    goal = Extend(link, index.definitions.get(link.name, ()))
    return replace(search, goals=(goal, search.goals), opened=merge(search.opened, Map({link.name: True})))


def headed(search: Search, index: Index, name: str, up: Link | None) -> Search:
    """`search` with `name` opened as the head of a new chain, below `up`.

    A name already opened or located gets no second chain.
    """
    if name in search.opened or name in search.known:
        return search
    return opened(search, index, Link(name, ZERO, name, up))


def waited(search: Search, name: str, instruction: Instruction) -> Search:
    """`search` with `instruction` (a shortcut or fork) waiting on `name`, recorded in both indexes."""
    waiting = update(search.waiting, [name, instruction.name], lambda stack: (instruction, stack), default=None)
    watching = update(search.watching, [instruction.name], lambda stack: (name, stack), default=None)
    return replace(search, waiting=waiting, watching=watching)


def forgotten(search: Search, name: str) -> Search:
    """`search` without `name`'s shortcuts and forks: `name` is located, so it no longer needs them."""
    # Remove them from each input they wait on, then drop `name` from `watching`.
    waiting = reduce(lambda waiting, dep: unset(waiting, [dep, name]), from_top(search.watching.get(name)), search.waiting)
    return replace(search, waiting=waiting, watching=unset(search.watching, [name]))


def placed(search: Search, name: str, point: Point) -> Search:
    """`search` with `name` located at `point`, and its own waits removed."""
    return forgotten(replace(search, known=set_(search.known, [name], point)), name)


def checked(search: Search, name: str) -> Search:
    """`search` with a Check for each shortcut and fork that waits on `name`, now located."""
    # A Map's order follows string hashes, which change from run to run. Sort by name so every run is the same.
    waiters = sorted(search.waiting.get(name, Map()).items())
    checks = tuple(Check(instruction) for _waiter, stack in waiters for instruction in from_top(stack))
    return replace(search, goals=pushed(checks, search.goals), waiting=unset(search.waiting, [name]))


def located(search: Search, name: str, point: Point) -> Search:
    """`search` with `name` located at `point`: its own waits removed, and a Check for each one waiting on it."""
    return checked(placed(search, name, point), name)


def awaited(search: Search, index: Index, instruction: Instruction, up: Link) -> Search:
    """`search` with `instruction` (a shortcut or fork) used now, if it can locate its name.

    If not, it waits on each missing input, and each input starts a new chain
    below `up`. The first input goes on top, so the search explores it first.
    """
    point = locate(instruction.rule, search.known)
    if point is not None:
        return located(search, instruction.name, point)
    missing = [dep for dep in _.uniq(dependencies(instruction.rule)) if dep not in search.known]
    waits = reduce(lambda search, dep: waited(search, dep, instruction), missing, search)
    return reduce(lambda search, dep: headed(search, index, dep, up), reversed(missing), waits)


def extended(search: Search, index: Index, link: Link, rule: Rule) -> Search:
    """`search` after trying `rule`, one of `link.name`'s definitions, on the chain at `link`."""
    match grown(index, link, rule):
        case Placed(name=name, point=point):
            return located(search, name, point)
        case Continued(link=below) if below.name in search.known:
            # Already located, by a seed for instance: the head follows from it.
            return located(search, below.head, search.known[below.name] + below.offset)
        case Continued(link=below) if below.name in search.opened:
            # Already opened, as when a ring of `from`s loops back: nothing more to do.
            return search
        case Continued(link=below):
            return opened(search, index, below)
        case Shortcut(instruction=instruction) | Fork(instruction=instruction):
            return awaited(search, index, instruction, link)


def step(search: Search, index: Index) -> Search:
    """Work on the next goal."""
    assert search.goals is not None
    goal, rest = search.goals
    popped = replace(search, goals=rest, cost=search.cost + 1)
    match goal:
        case Check(instruction=instruction) if instruction.name not in search.known:
            # Locate its name, unless another input is still missing.
            point = locate(instruction.rule, search.known)
            return popped if point is None else located(popped, instruction.name, point)
        case Extend(link=link, rules=(rule, *later)) if link.head not in search.known:
            # Try the next definition, and keep the rest for later.
            tried = popped if not later else replace(popped, goals=(Extend(link, tuple(later)), rest))
            return extended(tried, index, link, rule)
        case _:
            # Nothing to do: the name was located in the meantime, or no definition is left.
            return popped


def seeded(search: Search, fresh: Known) -> Search:
    """`search` with `fresh`, names located some other way (seeds).

    Their own waits are removed, and a Check is pushed for each instruction
    waiting on them. All the names are placed before any Check is pushed, so
    no Check is pushed for a name about to be seeded. They go in name order so
    every run is the same.
    """
    names = sorted(fresh.items())
    placed_all = reduce(lambda search, item: placed(search, *item), names, search)
    return reduce(lambda search, item: checked(search, item[0]), names, placed_all)


def search_zero(index: Index, target: str, known: Known = Map()) -> Search:
    """The state before the first step: the target opened as the head of a chain."""
    return headed(Search(None, known, Map(), Map(), Map(), 0), index, target, None)


def steps(search: Search, index: Index) -> Iterator[Search]:
    """The backward search from `search` onward: `search` itself, then the state after each goal."""
    yield search
    while search.goals is not None:
        search = step(search, index)
        yield search


def backward(data: Instructions, target: str, known: Known = Map()) -> Iterator[Search]:
    """The backward search from `target`, one goal at a time.

    It starts at the target and works down through the names each definition
    needs. A run of `from`s makes a chain. The name at its top is the chain's
    head, and each link records where the head is once that link's name is
    located. A chain stops at an `at`, which locates the head, or at a
    junction. A junction is a name that several instructions depend on, or
    that has a `between` definition. There the chain leaves a shortcut (or, for
    a `between`, a fork) that waits for the junction to be located, and the
    junction starts chains of its own.

    Nothing is ever undone, and each name is opened once. The search does not
    go below a name already in `known`, so names located some other way
    (seeds) end it early. The stream starts before the first goal and ends
    when no goal is left. By then the target is in `known`, unless it cannot
    be located.
    """
    index = index_of(data)
    return steps(search_zero(index, target, known), index)


def part1_backward_cost(data: Instructions, target: str = "SHOVEL", known: Known = Map()) -> tuple[str, int]:
    """part1 by the backward search, with its cost in goals visited.

    Each definition tried costs one Extend visit. Each shortcut or fork costs
    one Check visit per input located.
    """
    # Run goal by goal until the target is located, without keeping earlier states.
    last = next(search for search in backward(data, target, known) if target in search.known)
    return str(last.known[target]), last.cost


def part1_backward(data: Instructions, target: str = "SHOVEL") -> str:
    """part1 again, by the backward search."""
    answer, _cost = part1_backward_cost(data, target)
    return answer


def advance(search: Search, index: Index, budget: int) -> Search:
    """The backward search after up to `budget` more goals, fewer if it ends first."""
    return reduce(lambda search, _turn: search if search.goals is None else step(search, index), range(budget), search)

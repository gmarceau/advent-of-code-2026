"""Day 7 part 1, the backward search: causality chains grown down from the target, never undone."""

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
    """One cell of a causality chain: once `name` is located, `head` is `offset` from it.

    `up` is the link above, toward the head: the chains that fork below a name
    share it, and the head's own link has none.
    """

    name: str
    offset: Point
    head: str
    up: Link | None


@dataclass(frozen=True)
class Index:
    """What the backward search looks up per name, built once from the input."""

    definitions: Definitions  # each name, and every rule that defines it
    dependents: Map[str, int]  # each name, and how many instructions depend on it


RANK = {At: 0, From: 1, Between: 2}  # the order the search tries a name's definitions in


def index_of(data: Instructions) -> Index:
    """The definitions and the dependents of every name in `data`.

    Each name's definitions come `at`s first, then `from`s, then `between`s,
    each kind in the input's order: an `at` locates its name in one visit.
    """
    definitions = map_values(definitions_of(data), lambda rules: tuple(sorted(rules, key=lambda rule: RANK[type(rule)])))
    # An instruction counts once per distinct dependency: `between X and X` is one dependent of X.
    distinct_dependencies = (dep for instruction in data for dep in _.uniq(dependencies(instruction.rule)))
    return Index(definitions, count_by(distinct_dependencies))


def ends_chain(index: Index, name: str) -> bool:
    """Whether a chain stops at `name`, which then heads chains of its own (a junction).

    It does when more than one instruction depends on it, or when it can be
    located between two names. Otherwise it is a chain's interior: reached only
    through its one dependent, so never reached twice.
    """
    return index.dependents.get(name, 0) > 1 or any(
        isinstance(rule, Between) for rule in index.definitions.get(name, ())
    )


@dataclass(frozen=True)
class Placed:
    """The chain's head is located: at a fixed point plus the chain's offset."""

    name: str
    point: Point


@dataclass(frozen=True)
class Continued:
    """The chain grows by one link, to an interior name."""

    link: Link


@dataclass(frozen=True)
class Shortcut:
    """The chain reaches a junction: `instruction` locates the head straight from it."""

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
            # A junction: from it, the head is the two offsets away.
            return Shortcut(Instruction(link.head, From(offset + link.offset, origin)))
        case From(offset=offset, origin=origin):
            # An interior name: the chain goes on through it, offsets summed.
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
    """Goal: grow the chain below `link` by the definitions of `link.name` not tried yet."""

    link: Link
    rules: tuple[Rule, ...]


@dataclass(frozen=True)
class Check:
    """Goal: an input of `instruction`, a shortcut or a fork, was just located: see whether it fires."""

    instruction: Instruction


Goal = Extend | Check
Goals = Stack[Goal]  # the open goals, the next one on top
# Each input, each name waiting on it, and that name's shortcuts and forks waiting on it.
Waiting = Map[str, Map[str, Stack[Instruction]]]
Watching = Map[str, Stack[str]]  # each name, and the inputs its shortcuts and forks wait on


@dataclass(frozen=True)
class Search:
    """One step of the backward search."""

    goals: Goals  # what is left to do, the next goal on top
    known: Known  # the heads this search located, plus every seed
    opened: Set  # the names a chain has reached: each is extended once
    waiting: Waiting  # the shortcuts and forks, by the inputs they wait on
    watching: Watching  # the same, by the name they locate
    cost: int  # the goals visited so far


def opened(search: Search, index: Index, link: Link) -> Search:
    """`search` with the chain grown to `link`: its name's definitions are to be tried."""
    goal = Extend(link, index.definitions.get(link.name, ()))
    return replace(search, goals=(goal, search.goals), opened=merge(search.opened, Map({link.name: True})))


def headed(search: Search, index: Index, name: str, up: Link | None) -> Search:
    """`search` with `name` opened as the head of a chain of its own, below `up`.

    A name already opened or known needs no second chain.
    """
    if name in search.opened or name in search.known:
        return search
    return opened(search, index, Link(name, ZERO, name, up))


def waited(search: Search, name: str, instruction: Instruction) -> Search:
    """`search` with `instruction`, a shortcut or a fork, waiting on `name`, indexed both ways."""
    waiting = update(search.waiting, [name, instruction.name], lambda stack: (instruction, stack), default=None)
    watching = update(search.watching, [instruction.name], lambda stack: (name, stack), default=None)
    return replace(search, waiting=waiting, watching=watching)


def forgotten(search: Search, name: str) -> Search:
    """`search` without the shortcuts and forks of `name`, which is located and needs none."""
    # Unregister them from every input they wait on, then drop the reverse index.
    waiting = reduce(lambda waiting, dep: unset(waiting, [dep, name]), from_top(search.watching.get(name)), search.waiting)
    return replace(search, waiting=waiting, watching=unset(search.watching, [name]))


def placed(search: Search, name: str, point: Point) -> Search:
    """`search` with `name` known at `point`, and its own waits forgotten."""
    return forgotten(replace(search, known=set_(search.known, [name], point)), name)


def checked(search: Search, name: str) -> Search:
    """`search` with one Check per shortcut and fork waiting on `name`, which is located."""
    # A Map's order follows the str hashes, which vary per run: sort by name, so every run is the same.
    waiters = sorted(search.waiting.get(name, Map()).items())
    checks = tuple(Check(instruction) for _waiter, stack in waiters for instruction in from_top(stack))
    return replace(search, goals=pushed(checks, search.goals), waiting=unset(search.waiting, [name]))


def located(search: Search, name: str, point: Point) -> Search:
    """`search` with `name` located at `point`: its own waits are forgotten, and its waiters checked."""
    return checked(placed(search, name, point), name)


def awaited(search: Search, index: Index, instruction: Instruction, up: Link) -> Search:
    """`search` with `instruction`, a shortcut or a fork, fired now if it can be.

    Otherwise it waits on each missing input, and each is opened as a head
    below `up`, the first input on top: the search goes down it first.
    """
    point = locate(instruction.rule, search.known)
    if point is not None:
        return located(search, instruction.name, point)
    missing = [dep for dep in _.uniq(dependencies(instruction.rule)) if dep not in search.known]
    waits = reduce(lambda search, dep: waited(search, dep, instruction), missing, search)
    return reduce(lambda search, dep: headed(search, index, dep, up), reversed(missing), waits)


def extended(search: Search, index: Index, link: Link, rule: Rule) -> Search:
    """`search` after `rule`, one definition of `link.name`, grows the chain below `link`."""
    match grown(index, link, rule):
        case Placed(name=name, point=point):
            return located(search, name, point)
        case Continued(link=below) if below.name in search.known:
            # A seed: the two searches meet here.
            return located(search, below.head, search.known[below.name] + below.offset)
        case Continued(link=below) if below.name in search.opened:
            # A ring of froms, back into the chain: nothing to wait for.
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
            # Fire it, unless another input is still missing.
            point = locate(instruction.rule, search.known)
            return popped if point is None else located(popped, instruction.name, point)
        case Extend(link=link, rules=(rule, *later)) if link.head not in search.known:
            # Try the next definition, and keep the later ones for a later visit.
            tried = popped if not later else replace(popped, goals=(Extend(link, tuple(later)), rest))
            return extended(tried, index, link, rule)
        case _:
            # Stale: the name is located since, or no definition is left.
            return popped


def seeded(search: Search, fresh: Known) -> Search:
    """`search` with `fresh`, names located some other way: their waits forgotten, their waiters checked.

    Every fresh name is placed before any is checked, so no Check is pushed
    for a name seeded a moment later. In name order, so every run is the same.
    """
    names = sorted(fresh.items())
    placed_all = reduce(lambda search, item: placed(search, *item), names, search)
    return reduce(lambda search, item: checked(search, item[0]), names, placed_all)


def search_zero(index: Index, target: str, known: Known = Map()) -> Search:
    """Before the backward search: the target opened as the head of a chain."""
    return headed(Search(None, known, Map(), Map(), Map(), 0), index, target, None)


def steps(search: Search, index: Index) -> Iterator[Search]:
    """The backward search from `search` on: it first, then one goal at a time."""
    yield search
    while search.goals is not None:
        search = step(search, index)
        yield search


def backward(data: Instructions, target: str, known: Known = Map()) -> Iterator[Search]:
    """The backward search from `target`, one goal at a time.

    It grows causality chains down from the target: each link says where the
    chain's head is once the link's name is located. A chain ends at an `at`,
    which locates its head, or at a junction, a name several instructions
    depend on or one defined between two names: the chain then leaves a
    shortcut (or a fork) waiting on it, and the junction heads chains of its
    own. Nothing is ever undone, and every name is opened once. A name in
    `known` is not descended into, so a seed of names located some other way
    stops the search early. The stream starts before the first goal, and ends
    when no goal is left: the target is then in `known`, unless it cannot be
    located.
    """
    index = index_of(data)
    return steps(search_zero(index, target, known), index)


def part1_backward_cost(data: Instructions, target: str = "SHOVEL", known: Known = Map()) -> tuple[str, int]:
    """part1 by the backward search, with its cost in goals visited.

    Each definition tried costs one Extend visit, and each shortcut or fork
    checks once per input located: one Check visit.
    """
    # Follow the goals until the target is located, keeping no earlier state.
    last = next(search for search in backward(data, target, known) if target in search.known)
    return str(last.known[target]), last.cost


def part1_backward(data: Instructions, target: str = "SHOVEL") -> str:
    """part1 again, by the backward search."""
    answer, _cost = part1_backward_cost(data, target)
    return answer


def advance(search: Search, index: Index, budget: int) -> Search:
    """The backward search after up to `budget` more goals, fewer if it ends first."""
    return reduce(lambda search, _turn: search if search.goals is None else step(search, index), range(budget), search)

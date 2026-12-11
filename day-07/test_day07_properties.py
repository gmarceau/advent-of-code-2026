"""Property tests for Day 7: every solver against puzzles built from a known answer.

The strategy starts from the answer. It gives every name its true point first,
then writes only instructions those points satisfy. An `at` gives the point
itself, and a `from` the difference from its origin. A `between` only joins two
parents whose coordinate sums are even, so the midpoint is whole. Undefined
names get a point too, so the equations never contradict each other, which
`lstsq` needs. So every puzzle has one known answer, `points[target]`.

On top of a plain region of names, the strategy mixes in traps, each hard for
some solver:

- long chain: the target sits 20 to 60 steps from its region, so the forward
  search runs many generations.
- unrelated regions: names the forward searches pay to locate, and the backward
  search never sees.
- dead ends: a name's first definition is a 10- to 50-step chain down to an
  undefined name, while a later one is a plain `at`. The backward search digs
  the whole chain first.
- cycles: a name's first definition goes round a ring of names, either back to
  the name or round a ring that leads nowhere else.
- undefined names: a name's first definition is `from` or `between` an
  undefined name.
- cycle and sibling: a name's first definition is between Y and W, where Y is
  between Q and the name itself. Q tops a short chain, W a 10- to 50-step one,
  both from an `at`. If the forward search hands the name over while the
  backward search is inside Q, the backward search must not go down W.

`puzzles(traps)` forces the given traps on and the others off; `puzzles()` draws
which ones to use. Each trap has a test that checks, from the instructions
alone, that it really appears.
"""

import sys
from collections.abc import Iterator
from dataclasses import dataclass

from hypothesis import event, given
from hypothesis import strategies as st
from immutables import Map
from plumbum import local
from triefocals import merge, set_

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402
from day07 import part1  # noqa: E402
from day07_backward import Definitions, backward, definitions_of, part1_backward  # noqa: E402
from day07_forward import generations  # noqa: E402
from day07_hybrid import part1_hybrid  # noqa: E402
from day07_lstsq import part1_lstsq  # noqa: E402
from day07_rules import At, Between, From, Instruction, Instructions, Rule, dependencies, locate  # noqa: E402

TRAPS = ("long chain", "unrelated regions", "dead ends", "cycles", "undefined names", "cycle and sibling")
DECOYS = ("dead ends", "cycles", "undefined names", "cycle and sibling")  # the traps that add a first definition
KINDS = ("at", "from", "between")

Points = Map[str, Point]  # each name's true point

coordinates = st.builds(Point, st.integers(0, 20_000), st.integers(0, 20_000))
offsets = st.builds(Point, st.integers(-300, 300), st.integers(-300, 300))


@dataclass(frozen=True)
class Region:
    """Some names' true points, and instructions those points satisfy."""

    points: Points
    instructions: Instructions

    @property
    def latest(self) -> str:
        """The name the last instruction defines."""
        return self.instructions[-1].name


def joined(*regions: Region) -> Region:
    """The regions side by side. Each name keeps its definitions in region order."""
    return Region(
        merge(Map(), *(region.points for region in regions)),
        tuple(instruction for region in regions for instruction in region.instructions),
    )


@dataclass(frozen=True)
class Puzzle:
    instructions: Instructions
    target: str
    points: Points  # every name's true point, the undefined ones included

    @property
    def answer(self) -> str:
        return str(self.points[self.target])


def whole_midpoint(p: Point, q: Point) -> bool:
    """Whether the midpoint of p and q is on the grid: both coordinate sums even."""
    total = p + q
    return total.x % 2 == 0 and total.y % 2 == 0


@st.composite
def rules(
    draw: st.DrawFn, parents: Points, parent: str | None, kinds: tuple[str, ...]
) -> tuple[Rule, Point]:
    """A rule built on `parent`, or on any of `parents` when it is None, with
    the point that rule gives."""
    kind = draw(st.sampled_from(kinds if parents else ("at",)))
    if kind == "at":
        point = draw(coordinates)
        return At(point), point
    first = parent if parent is not None else draw(st.sampled_from(sorted(parents)))
    if kind == "from":
        offset = draw(offsets)
        return From(offset, first), parents[first] + offset
    # A partner whose midpoint with `first` is whole; `first` itself always is one.
    partners = sorted(name for name, point in parents.items() if whole_midpoint(point, parents[first]))
    second = draw(st.sampled_from(partners))
    midpoint = (parents[first] + parents[second]) // 2
    # In a chain, the previous name stays first, so following first
    # dependencies walks the chain step by step.
    swap = parent is None and draw(st.booleans())
    return (Between(second, first) if swap else Between(first, second)), midpoint


@st.composite
def grown(
    draw: st.DrawFn,
    prefix: str,
    size: int,
    parents: Points = Map(),
    start: str | None = None,
    kinds: tuple[str, ...] = KINDS,
) -> Region:
    """`size` new names, each placed by one rule on the names before it.

    With `start`, they form a chain: each rule builds on the name just before,
    `start` for the first.
    """
    region = Region(parents, ())
    latest = start
    for name in (f"{prefix}{i}" for i in range(size)):
        rule, point = draw(rules(region.points, latest, kinds))
        region = Region(set_(region.points, name, point), (*region.instructions, Instruction(name, rule)))
        latest = name if start is not None else None
    return region


@st.composite
def dead_end(draw: st.DrawFn, prefix: str, name: str, point: Point) -> Region:
    """`name`'s first definition: a long chain down to an undefined name. Then a plain `at`."""
    bottom = f"{prefix}U"
    depth = draw(st.integers(10, 50))
    # No `at` anywhere on the chain, so nothing on it is ever located.
    chain = draw(grown(prefix, depth, Map({bottom: draw(coordinates)}), start=bottom, kinds=("from", "between")))
    top = chain.latest
    return Region(chain.points, (*chain.instructions, Instruction(name, From(point - chain.points[top], top)), Instruction(name, At(point))))


@st.composite
def cycle(draw: st.DrawFn, prefix: str, name: str, point: Point) -> Region:
    """`name`'s first definition: a ring of `from`s, back to `name` or to itself."""
    ring = [f"{prefix}{i}" for i in range(draw(st.integers(1, 5)))]
    points = Map(zip(ring, draw(st.lists(coordinates, min_size=len(ring), max_size=len(ring)))))
    # Back to `name`: the ring is located once `name` is. Back to its own
    # start: it never is. A ring of one is a name defined from itself.
    back = draw(st.sampled_from([name, ring[0]]))
    points = set_(points, name, point)
    links = [(here, there) for here, there in zip(ring, [*ring[1:], back])]
    return Region(
        points,
        (
            Instruction(name, From(point - points[ring[0]], ring[0])),
            *(Instruction(here, From(points[here] - points[there], there)) for here, there in links),
        ),
    )


@st.composite
def undefined(draw: st.DrawFn, prefix: str, name: str, point: Point, located: Points) -> Region:
    """`name`'s first definition: `from` or `between` a name never defined."""
    missing = f"{prefix}U"
    if draw(st.booleans()):
        missing_point = draw(coordinates)
        return Region(Map({missing: missing_point}), (Instruction(name, From(point - missing_point, missing)),))
    # Between: the undefined name sits opposite the partner, across `name`.
    partner = draw(st.sampled_from(sorted(located)))
    missing_point = point + point - located[partner]
    return Region(Map({missing: missing_point}), (Instruction(name, Between(missing, partner)),))


@st.composite
def rooted_chain(draw: st.DrawFn, prefix: str, length: int) -> Region:
    """An `at`, then `length` names each `from` the one before. Its top is located last."""
    root = f"{prefix}A"
    root_point = draw(coordinates)
    chain = draw(grown(prefix, length, Map({root: root_point}), start=root, kinds=("from",)))
    return Region(chain.points, (Instruction(root, At(root_point)), *chain.instructions))


@st.composite
def cycle_and_sibling(draw: st.DrawFn, prefix: str, name: str, point: Point) -> Region:
    """`name`'s first definition: between Y and W, where Y is between Q and `name`.

    Q tops a chain of 1 to 5 names, W one of 10 to 50.
    """
    short = draw(rooted_chain(f"{prefix}q", draw(st.integers(1, 5))))
    long = draw(rooted_chain(f"{prefix}w", draw(st.integers(10, 50))))
    q, y, w = f"{prefix}Q", f"{prefix}Y", f"{prefix}W"
    # Q: of the same parity as `name`, so that Y, halfway, is whole.
    drawn = draw(coordinates)
    q_point = drawn + Point((point.x - drawn.x) % 2, (point.y - drawn.y) % 2)
    y_point = (q_point + point) // 2
    # W: opposite Y across `name`, so `name` is halfway between them.
    w_point = point + point - y_point
    points = merge(short.points, long.points, Map({name: point, q: q_point, y: y_point, w: w_point}))
    return Region(
        points,
        (
            Instruction(name, Between(y, w)),
            Instruction(y, Between(q, name)),
            Instruction(q, From(q_point - points[short.latest], short.latest)),
            Instruction(w, From(w_point - points[long.latest], long.latest)),
            *short.instructions,
            *long.instructions,
        ),
    )


@st.composite
def decoy(draw: st.DrawFn, prefix: str, name: str, located: Points, traps: frozenset[str]) -> Region:
    """A first definition for `name` that never locates it, of a drawn trap kind."""
    kind = draw(st.sampled_from(sorted(traps & set(DECOYS))))
    match kind:
        case "dead ends":
            return draw(dead_end(prefix, name, located[name]))
        case "cycles":
            return draw(cycle(prefix, name, located[name]))
        case "cycle and sibling":
            return draw(cycle_and_sibling(prefix, name, located[name]))
        case _:
            return draw(undefined(prefix, name, located[name], located))


@st.composite
def interleaved(draw: st.DrawFn, instructions: Instructions) -> Instructions:
    """The instructions in a drawn order, each name's own definitions kept in theirs."""
    order = draw(st.permutations(instructions))
    pending = {name: iter(rules) for name, rules in definitions_of(instructions).items()}
    return tuple(Instruction(slot.name, next(pending[slot.name])) for slot in order)


@st.composite
def puzzles(draw: st.DrawFn, traps: frozenset[str] | None = None, scale: int = 1) -> Puzzle:
    """A puzzle with a known answer, with `traps` mixed in (drawn when None).

    `scale` multiplies the sizes: the region, the long chain, the unrelated
    regions and the number of decoys. The bench draws large puzzles this way.
    """
    if traps is None:
        traps = frozenset(draw(st.sets(st.sampled_from(TRAPS))))
    for trap in sorted(traps):
        event(f"trap: {trap}")
    # The target's region: names grown from a few `at`s, then a chain to the target.
    base = draw(grown("R", draw(st.integers(1, 12 * scale))))
    length = draw(st.integers(20 * scale, 60 * scale) if "long chain" in traps else st.integers(0, 3))
    # No `at` on the chain, which would cut it short.
    chain = draw(grown("C", length, base.points, start=base.latest, kinds=("from", "between")))
    located = joined(base, chain)
    target = located.latest
    # Unrelated regions, with no instruction leading to the target.
    sizes = st.lists(st.integers(10 * scale, 30 * scale), min_size=1, max_size=3) if "unrelated regions" in traps else st.just([])
    unrelated = [draw(grown(f"S{i}_", size)) for i, size in enumerate(draw(sizes))]
    # Decoys go first, so they come before each name's own definition.
    names = sorted(located.points)
    decoyed = draw(st.lists(st.sampled_from(names), min_size=1, max_size=min(5 * scale, len(names)), unique=True)) if traps & set(DECOYS) else []
    decoys = [draw(decoy(f"D{i}_", name, located.points, traps)) for i, name in enumerate(decoyed)]
    everything = joined(*decoys, located, *unrelated)
    return Puzzle(draw(interleaved(everything.instructions)), target, everything.points)


def only(trap: str) -> st.SearchStrategy[Puzzle]:
    return puzzles(frozenset({trap}))


# The generator keeps its promises.


@given(puzzles())
def test_every_instruction_holds_at_the_true_points(puzzle: Puzzle) -> None:
    for instruction in puzzle.instructions:
        assert locate(instruction.rule, puzzle.points) == puzzle.points[instruction.name]


def generations_to_locate(data: Instructions, target: str) -> int:
    return next(i for i, generation in enumerate(generations(data), start=1) if target in generation.known)


@given(only("long chain"))
def test_long_chain_takes_many_generations(puzzle: Puzzle) -> None:
    assert generations_to_locate(puzzle.instructions, puzzle.target) > 20


@given(only("unrelated regions"))
def test_unrelated_regions_are_located_but_never_visited_backward(puzzle: Puzzle) -> None:
    *_, forward = generations(puzzle.instructions)
    *_, search = backward(puzzle.instructions, puzzle.target)
    assert len(set(forward.known) - set(search.known)) >= 10


def first_dependencies(definitions: Definitions, name: str) -> Iterator[str]:
    """`name`, the first dependency of its first definition, that one's, and so on."""
    yield name
    rules = definitions.get(name, ())
    if rules and dependencies(rules[0]):
        yield from first_dependencies(definitions, dependencies(rules[0])[0])


def deep_dead_end_then_at(definitions: Definitions, name: str) -> bool:
    """Whether `name`'s first definition leads 10 steps or more down to an
    undefined name, and a later one is a plain `at`."""
    rules = definitions[name]
    *walk, bottom = first_dependencies(definitions, name)
    return bottom not in definitions and len(walk) >= 10 and any(isinstance(rule, At) for rule in rules[1:])


@given(only("dead ends"))
def test_dead_ends_are_deep_and_come_first(puzzle: Puzzle) -> None:
    definitions = definitions_of(puzzle.instructions)
    assert any(deep_dead_end_then_at(definitions, name) for name in definitions)


def reachable(definitions: Definitions, name: str) -> set[str]:
    """Every name `name`'s definitions depend on, directly or not."""
    seen: set[str] = set()
    frontier = [name]
    while frontier:
        deps = {dep for here in frontier for rule in definitions.get(here, ()) for dep in dependencies(rule)}
        frontier = list(deps - seen)
        seen |= deps
    return seen


@given(only("cycles"))
def test_cycles_appear(puzzle: Puzzle) -> None:
    definitions = definitions_of(puzzle.instructions)
    assert any(name in reachable(definitions, name) for name in definitions)


def cycle_with_sibling(definitions: Definitions, name: str) -> bool:
    """Whether `name`'s first definition is between two names, the first
    leading back to `name`, the second 10 steps or more down to an `at`."""
    match definitions[name][0]:
        case Between(first=first, second=second):
            return name in reachable(definitions, first) and len(list(first_dependencies(definitions, second))) > 10
    return False


@given(only("cycle and sibling"))
def test_cycle_and_sibling_appears(puzzle: Puzzle) -> None:
    definitions = definitions_of(puzzle.instructions)
    assert any(cycle_with_sibling(definitions, name) for name in definitions)


@given(only("undefined names"))
def test_undefined_names_appear_among_the_definitions(puzzle: Puzzle) -> None:
    definitions = definitions_of(puzzle.instructions)
    assert any(dep not in definitions for rules in definitions.values() for rule in rules for dep in dependencies(rule))


# Every solver finds the known answer.


@given(puzzles())
def test_part1_finds_the_answer(puzzle: Puzzle) -> None:
    assert part1(puzzle.instructions, puzzle.target) == puzzle.answer


@given(puzzles())
def test_backward_finds_the_answer(puzzle: Puzzle) -> None:
    assert part1_backward(puzzle.instructions, puzzle.target) == puzzle.answer


@given(puzzles())
def test_backward_stays_within_the_closure_bound(puzzle: Puzzle) -> None:
    # The whole backward search, to its last goal: each name of the target's
    # closure opened once, each of their definitions tried once, and each
    # shortcut or fork checked at most once per input.
    definitions = definitions_of(puzzle.instructions)
    closure = {puzzle.target} | reachable(definitions, puzzle.target)
    bound = len(closure) + sum(1 + len(dependencies(rule)) for name in closure for rule in definitions.get(name, ()))
    *_, search = backward(puzzle.instructions, puzzle.target)
    assert search.cost <= bound


@given(puzzles())
def test_hybrid_finds_the_answer(puzzle: Puzzle) -> None:
    assert part1_hybrid(puzzle.instructions, puzzle.target) == puzzle.answer


@given(puzzles())
def test_lstsq_finds_the_answer(puzzle: Puzzle) -> None:
    assert part1_lstsq(puzzle.instructions, puzzle.target) == puzzle.answer

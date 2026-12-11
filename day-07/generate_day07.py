"""Day 7: large puzzles with a known answer, from a seeded random generator.

The Hypothesis strategy in test_day07_properties.py searches and shrinks, so it
gets slow past a few thousand instructions. This generator builds the same kind
of puzzle directly, with 10k to 100k instructions, for the size sweep
(sweep_day07.py). As there, every name gets its true point first, and only
instructions those points satisfy are written. So `points[target]` is the
answer. The same seed always gives the same puzzle.

It has the five traps of the property tests, scaled with the size:

- long chain: the target sits a whole share of names away from its region.
- unrelated regions: names that never lead to the target.
- dead ends: names whose first definition is a 10- to 50-step chain down to an
  undefined name.
- cycles: names whose first definition goes round a ring of up to 5 names.
- undefined names: names whose first definition is `from` or `between` an
  undefined name.

It also has three shapes found by a big-O review (bead advent-of-code-2026-dix):

- shared dead ends: half a share of decoys, on names that lead to the target,
  go into one long dead chain. One more goes into a tower: names each defined
  twice from the one below, down to an undefined name. A backward search that
  does not remember failures digs the chain once per name (quadratic) and the
  tower once per path through it (exponential in its height; the height is
  the log of the share).
- cycle and sibling: the chain to the target starts at X. X's first
  definition is between Y and W, and Y is between Q and X. The plain backward
  search meets X on its own path, digs W's long chain, and only then falls
  back to X's second definition, between two `at`s. The hybrid is handed X
  while its backward search is still inside Q. It then places Y and must not
  dig W too. Junk chains alongside keep the forward generations wide. The
  trap is sized to work when it runs alone: with many other `at`s, X arrives
  too late.
- hub: thousands of names `from` one name, which would make a careless
  forward-search index (waiting_on) quadratic.

Each trap gets an equal share of `size`, and the target's own region one more,
so a puzzle has about `size` instructions.

The builders keep names and points in plain lists and dicts, and turn them
into a Region at the end. That way drawing a parent is O(1), and a 100k-name
region grows in linear time.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from math import isqrt
from random import Random

import pydash as _
from immutables import Map
from plumbum import local
from triefocals import merge, set_

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402
from day07_rules import At, Between, From, Instruction, Instructions, Rule, dependencies  # noqa: E402

CLASSIC = ("long chain", "unrelated regions", "dead ends", "cycles", "undefined names")
ADVERSARIAL = ("shared dead ends", "cycle and sibling", "hub")
TRAPS = (*CLASSIC, *ADVERSARIAL)
KINDS = ("at", "from", "between")

Points = Map[str, Point]  # each name's true point
Parity = tuple[int, int]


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


def halfway(rng: Random, name: str) -> Region:
    """`name is between {name}A and {name}B`, two `at`s of the same parity."""
    a, b = f"{name}A", f"{name}B"
    a_point, drawn = coordinate(rng), coordinate(rng)
    b_point = drawn + Point((a_point.x - drawn.x) % 2, (a_point.y - drawn.y) % 2)
    points = Map({a: a_point, b: b_point, name: (a_point + b_point) // 2})
    return Region(points, (Instruction(a, At(a_point)), Instruction(b, At(b_point)), Instruction(name, Between(a, b))))


@dataclass(frozen=True)
class Puzzle:
    instructions: Instructions
    target: str
    points: Points  # every name's true point, the undefined ones included

    @property
    def answer(self) -> str:
        return str(self.points[self.target])


def coordinate(rng: Random) -> Point:
    return Point(rng.randint(0, 20_000), rng.randint(0, 20_000))


def offset(rng: Random) -> Point:
    return Point(rng.randint(-300, 300), rng.randint(-300, 300))


def parity(point: Point) -> Parity:
    """Two points have a whole midpoint when they have the same parity."""
    return point.x % 2, point.y % 2


def grown(
    rng: Random,
    prefix: str,
    size: int,
    parents: Points = Map(),
    start: str | None = None,
    kinds: tuple[str, ...] = KINDS,
) -> Region:
    """`size` new names, each placed by one rule on the names before it.

    With `start`, they form a chain: each name builds first on the one before
    it, starting from `start`. The region's points include the parents'.
    """
    points = dict(parents)
    names = list(parents)
    by_parity: dict[Parity, list[str]] = _.group_by(names, lambda name: parity(points[name]))
    instructions: list[Instruction] = []
    latest = start
    for i in range(size):
        name = f"{prefix}{i}"
        rule, point = drawn_rule(rng, points, names, by_parity, latest, kinds)
        points[name] = point
        names.append(name)
        by_parity.setdefault(parity(point), []).append(name)
        instructions.append(Instruction(name, rule))
        latest = name if start is not None else None
    return Region(Map(points), tuple(instructions))


def drawn_rule(
    rng: Random,
    points: dict[str, Point],
    names: list[str],
    by_parity: dict[Parity, list[str]],
    parent: str | None,
    kinds: tuple[str, ...],
) -> tuple[Rule, Point]:
    """A rule built on `parent`, or on any of `names` when it is None, with the point it gives."""
    kind = rng.choice(kinds if names else ("at",))
    if kind == "at":
        point = coordinate(rng)
        return At(point), point
    first = parent if parent is not None else rng.choice(names)
    if kind == "from":
        step = offset(rng)
        return From(step, first), points[first] + step
    # A partner of the same parity, so the midpoint is whole. `first` itself always qualifies.
    second = rng.choice(by_parity[parity(points[first])])
    midpoint = (points[first] + points[second]) // 2
    # In a chain, the previous name stays first, so following first
    # dependencies walks the chain step by step.
    swap = parent is None and rng.random() < 0.5
    return (Between(second, first) if swap else Between(first, second)), midpoint




def rooted_chain(rng: Random, prefix: str, length: int) -> Region:
    """An `at`, then `length` names each `from` the one before. Its top is located last."""
    root = f"{prefix}A"
    chain = grown(rng, prefix, length, Map({root: coordinate(rng)}), start=root, kinds=("from",))
    return Region(chain.points, (Instruction(root, At(chain.points[root])), *chain.instructions))


def dead_chain(rng: Random, prefix: str, depth: int) -> Region:
    """`depth` names, each built first on the one before, down to an undefined name.

    No `at` anywhere on it, so nothing on it is ever located.
    """
    bottom = f"{prefix}U"
    return grown(rng, prefix, depth, Map({bottom: coordinate(rng)}), start=bottom, kinds=("from", "between"))


def from_(name: str, point: Point, origin: str, points: Points) -> Instruction:
    """`name` is `from` origin, by the offset between their true points."""
    return Instruction(name, From(point - points[origin], origin))


# The decoys: first definitions that never locate their name. The name's own
# definition, later in the puzzle, still does.


def dead_end(rng: Random, prefix: str, name: str, point: Point) -> Region:
    """`name`'s first definition: a 10- to 50-step chain down to an undefined name."""
    chain = dead_chain(rng, prefix, rng.randint(10, 50))
    return Region(set_(chain.points, name, point), (from_(name, point, chain.latest, chain.points), *chain.instructions))


def cycle(rng: Random, prefix: str, name: str, point: Point) -> Region:
    """`name`'s first definition: a ring of `from`s, back to `name` or to itself."""
    ring = [f"{prefix}{i}" for i in range(rng.randint(1, 5))]
    points = merge(Map({name: point}), Map((here, coordinate(rng)) for here in ring))
    # Back to `name`: the ring is located once `name` is. Back to its own
    # start: it never is. A ring of one is a name defined from itself.
    back = rng.choice([name, ring[0]])
    links = zip(ring, [*ring[1:], back])
    return Region(
        points,
        (from_(name, point, ring[0], points), *(from_(here, points[here], there, points) for here, there in links)),
    )


def undefined(rng: Random, prefix: str, name: str, located: Points, names: list[str]) -> Region:
    """`name`'s first definition: `from` or `between` a name never defined."""
    missing = f"{prefix}U"
    point = located[name]
    if rng.random() < 0.5:
        points = Map({name: point, missing: coordinate(rng)})
        return Region(points, (from_(name, point, missing, points),))
    # Between: the undefined name sits opposite the partner, across `name`.
    partner = rng.choice(names)
    return Region(Map({missing: point + point - located[partner]}), (Instruction(name, Between(missing, partner)),))


def shared_dead_ends(rng: Random, prefix: str, victims: list[str], located: Points, depth: int, height: int) -> Region:
    """Each victim's first definition leads into one dead chain, `depth` long.
    The first victim's leads instead into a tower of `height` names, each defined twice."""
    chain = dead_chain(rng, f"{prefix}c", depth)
    tower = [f"{prefix}t{i}" for i in range(height + 1)]  # the last one is undefined
    points = merge(chain.points, located, Map((name, coordinate(rng)) for name in tower))
    twice = tuple(from_(here, points[here], below, points) for here, below in zip(tower, tower[1:]) for _copy in range(2))
    firsts = (
        from_(victims[0], points[victims[0]], tower[0], points),
        *(from_(victim, points[victim], chain.latest, points) for victim in victims[1:]),
    )
    return Region(points, (*firsts, *chain.instructions, *twice))


def cycle_and_sibling(rng: Random, prefix: str, x: str, x_point: Point, width: int, length: int, far: int) -> Region:
    """`x`'s first definition: between Y and W, where Y is between Q and `x`.

    Q tops a chain `width` long, and W one `far` long. `width` junk chains,
    each `length` long, keep the forward generations wide.
    """
    q_chain = rooted_chain(rng, f"{prefix}q", width)
    w_chain = rooted_chain(rng, f"{prefix}w", far)
    junk = [rooted_chain(rng, f"{prefix}j{i}_", length) for i in range(width)]
    # Q: of the same parity as `x`, so that Y, halfway, is whole.
    q, y, w = f"{prefix}Q", f"{prefix}Y", f"{prefix}W"
    q_point = coordinate(rng)
    q_point = q_point + Point((x_point.x - q_point.x) % 2, (x_point.y - q_point.y) % 2)
    y_point = (q_point + x_point) // 2
    # W: opposite Y across `x`, so `x` is halfway between them.
    points = merge(q_chain.points, w_chain.points, Map({x: x_point, q: q_point, y: y_point, w: x_point + x_point - y_point}))
    return joined(
        Region(
            points,
            (
                Instruction(x, Between(y, w)),
                Instruction(y, Between(q, x)),
                from_(q, q_point, q_chain.latest, points),
                from_(w, points[w], w_chain.latest, points),
                *q_chain.instructions,
                *w_chain.instructions,
            ),
        ),
        *junk,
    )


def hub(rng: Random, prefix: str, name: str, point: Point, fanout: int) -> Region:
    """`fanout` names, each `from` `name`."""
    spokes = [(f"{prefix}{i}", point + offset(rng)) for i in range(fanout)]
    points = merge(Map({name: point}), Map(spokes))
    return Region(points, tuple(from_(spoke, spoke_point, name, points) for spoke, spoke_point in spokes))


def closure(instructions: Instructions, target: str) -> list[str]:
    """`target` and every name its definitions depend on, directly or not, in the order found."""
    needs = _.group_by(instructions, lambda instruction: instruction.name)
    seen = {target: True}
    frontier = [target]
    while frontier:
        found = [dep for name in frontier for instruction in needs.get(name, []) for dep in dependencies(instruction.rule)]
        frontier = [dep for dep in dict.fromkeys(found) if dep not in seen]
        seen.update(dict.fromkeys(frontier, True))
    return list(seen)


def interleaved(rng: Random, instructions: Instructions) -> Instructions:
    """The instructions shuffled, each name's own definitions kept in their order."""
    order = list(instructions)
    rng.shuffle(order)
    pending = {name: iter(group) for name, group in _.group_by(instructions, lambda instruction: instruction.name).items()}
    return tuple(next(pending[slot.name]) for slot in order)


def decoys(rng: Random, traps: frozenset[str], share: int, located: Region, victims: list[str]) -> Iterator[Region]:
    """The first definitions the traps put on `victims`, names that lead to the target."""
    names = list(located.points)
    if "dead ends" in traps:
        for i in range(max(1, share // 30)):
            victim = rng.choice(victims)
            yield dead_end(rng, f"D{i}_", victim, located.points[victim])
    if "cycles" in traps:
        for i in range(max(1, share // 4)):
            victim = rng.choice(victims)
            yield cycle(rng, f"O{i}_", victim, located.points[victim])
    if "undefined names" in traps:
        for i in range(share):
            yield undefined(rng, f"N{i}_", rng.choice(victims), located.points, names)
    if "shared dead ends" in traps:
        height = max(1, share.bit_length() - 1)
        chosen = [rng.choice(victims) for _i in range(max(1, share // 2))]
        yield shared_dead_ends(rng, "V_", chosen, located.points, max(1, share // 2 - 2 * height), height)
    if "cycle and sibling" in traps:
        # W's chain also takes the share the target's region left unused.
        width = isqrt(share)
        length = max(1, width // 2)
        yield cycle_and_sibling(rng, "K_", "X", located.points["X"], width, length, max(1, 2 * share - width * (length + 3)))


def generated(size: int, traps: frozenset[str], seed: int = 0) -> Puzzle:
    """A puzzle of about `size` instructions with a known answer, with `traps` mixed in."""
    rng = Random(seed)
    share = max(1, size // (len(traps) + 1))
    width = isqrt(share)
    # The target's region: names grown from a few `at`s, then a chain to the target.
    if "cycle and sibling" in traps:
        # Few `at`s, so the hybrid's first backward turn ends inside Q. The
        # chain starts at X and holds only `from`s, so the backward search
        # goes straight down to X. X is between two `at`s, not an `at` itself:
        # the backward search tries `at`s first and would never meet the cycle.
        base = joined(grown(rng, "R", width), halfway(rng, "X"))
    else:
        base = grown(rng, "R", share)
    length = share if "long chain" in traps else width // 2 if "cycle and sibling" in traps else rng.randint(0, 3)
    kinds = ("from",) if "cycle and sibling" in traps else ("from", "between")
    chain = grown(rng, "C", length, base.points, start=base.latest, kinds=kinds)
    located = joined(base, chain)
    target = located.latest
    victims = closure(located.instructions, target)
    # Unrelated regions, with no instruction leading to the target.
    count = rng.randint(1, 3) if "unrelated regions" in traps else 0
    unrelated = [grown(rng, f"S{i}_", share // count) for i in range(count)]
    # The hub: the name furthest from the target, so its spokes are checked before it is located.
    hubs = [hub(rng, "H_", victims[-1], located.points[victims[-1]], share)] if "hub" in traps else []
    # Decoys go first, so they come before each name's own definition.
    everything = joined(*decoys(rng, traps, share, located, victims), located, *unrelated, *hubs)
    return Puzzle(interleaved(rng, everything.instructions), target, everything.points)

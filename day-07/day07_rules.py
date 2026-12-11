"""Day 7: parse the instructions, and work out where a rule puts its name. Every search uses this."""

from __future__ import annotations

import sys
from dataclasses import dataclass

from immutables import Map
from plumbum import local

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402


@dataclass(frozen=True)
class At:
    """`X is at 123,456`"""

    point: Point


@dataclass(frozen=True)
class From:
    """`Y is -2,+8 from X`"""

    offset: Point
    origin: str


@dataclass(frozen=True)
class Between:
    """`Z is between X and Y`"""

    first: str
    second: str


Rule = At | From | Between


@dataclass(frozen=True)
class Instruction:
    """`name is ...`: a name, and the rule for where it is."""

    name: str
    rule: Rule


Instructions = tuple[Instruction, ...]  # a name may appear several times
Known = Map[str, Point]  # the names located so far, and where they are


def parse_point(text: str) -> Point:
    """`123,456` or `-2,+8`. int() reads the + and - signs itself."""
    x, y = text.split(",")
    return Point(int(x), int(y))


def parse_rule(words: list[str]) -> Rule:
    """`between E and B` becomes `Between("E", "B")`."""
    match words:
        case ["at", point]:
            return At(parse_point(point))
        case [offset, "from", origin]:
            return From(parse_point(offset), origin)
        case ["between", first, "and", second]:
            return Between(first, second)
    raise ValueError(f"unknown rule: {' '.join(words)}")


def parse_line(line: str) -> Instruction:
    """`D is between E and B` becomes `Instruction("D", Between("E", "B"))`."""
    name, _is, *rest = line.split()
    return Instruction(name, parse_rule(rest))


def parse(text: str | bytes) -> Instructions:
    """The instructions, line by line.

    `B is +17,-161 from A` becomes `Instruction("B", From(Point(17, -161), "A"))`.
    """
    return tuple(parse_line(line) for line in str(text).splitlines())


def dependencies(rule: Rule) -> tuple[str, ...]:
    """The names that must be located before the rule can locate its own name."""
    match rule:
        case At():
            return ()
        case From(origin=origin):
            return (origin,)
        case Between(first=first, second=second):
            return (first, second)


def locate(rule: Rule, known: Known) -> Point | None:
    """Where the rule puts its name, or None if a name it needs is not located yet."""
    match rule:
        case At(point=point):
            return point
        case From(offset=offset, origin=origin) if origin in known:
            return known[origin] + offset
        case Between(first=first, second=second) if first in known and second in known:
            # Halfway between: the midpoints in the input are whole numbers.
            return (known[first] + known[second]) // 2
    return None

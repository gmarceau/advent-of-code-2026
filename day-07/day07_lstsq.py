"""Day 7 part 1, as one linear system solved by least squares."""

from __future__ import annotations

import sys
from dataclasses import astuple

import numpy as np
from immutables import Map
from numpy.typing import NDArray
from plumbum import local

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402
from day07_rules import At, Between, From, Instructions, Rule, dependencies  # noqa: E402


def terms(name: str, rule: Rule) -> tuple[tuple[str, float], ...]:
    """The left-hand side of the rule's equation, as (name, weight) pairs.

    The name minus the mean of its dependencies: `X`, `Y - X`, `Z - X/2 - Y/2`.
    """
    deps = dependencies(rule)
    return ((name, 1.0), *((dep, -1 / len(deps)) for dep in deps))


def constant(rule: Rule) -> Point:
    """The right-hand side of the rule's equation, one entry per axis: `p`, `d`, `0`."""
    match rule:
        case At(point=point):
            return point
        case From(offset=offset):
            return offset
        case Between():
            return Point(0, 0)


def coefficient_row(name: str, rule: Rule, column: Map[str, int]) -> NDArray[np.float64]:
    """The rule's left-hand side as a matrix row: each name's weight in its column.

    bincount sums the weights of a name that appears twice (`X is +1,+1 from X`).
    """
    named_terms = terms(name, rule)
    columns = [column[term] for term, _weight in named_terms]
    weights = [weight for _term, weight in named_terms]
    return np.bincount(columns, weights=weights, minlength=len(column))


def part1_lstsq(data: Instructions, target: str = "SHOVEL") -> str:
    """part1 again, as one linear system solved by least squares.

    The equations never contradict each other, and they fix the target's
    point. So every exact solution, including the one lstsq picks, gives the
    same point for the target.
    """
    # Every name gets a variable, even the ones that are used but never defined.
    defined = {instruction.name for instruction in data}
    referenced = {dep for instruction in data for dep in dependencies(instruction.rule)}
    column = Map((name, i) for i, name in enumerate(sorted(defined | referenced)))
    # One equation per instruction: its terms on the left, its constant on the right.
    coefficients = np.array(
        [coefficient_row(instruction.name, instruction.rule, column) for instruction in data]
    )
    # The constants have one column per axis, so one solve does both axes.
    constants = np.array([astuple(constant(instruction.rule)) for instruction in data])
    solution = np.linalg.lstsq(coefficients, constants, rcond=None)[0]
    # Round away the floating-point noise.
    x, y = np.rint(solution[column[target]])
    return str(Point(int(x), int(y)))

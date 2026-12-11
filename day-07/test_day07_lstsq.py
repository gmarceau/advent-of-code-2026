import sys

import pytest
from immutables import Map
from plumbum import local

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402
from day07 import part1  # noqa: E402
from day07_lstsq import coefficient_row, constant, part1_lstsq, terms  # noqa: E402
from day07_rules import At, Between, From, parse  # noqa: E402

EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def test_terms() -> None:
    assert terms("X", At(Point(1, 2))) == (("X", 1.0),)
    assert terms("Y", From(Point(-2, 8), "X")) == (("Y", 1.0), ("X", -1.0))
    assert terms("Z", Between("X", "Y")) == (("Z", 1.0), ("X", -0.5), ("Y", -0.5))


def test_constant() -> None:
    assert constant(At(Point(1, 2))) == Point(1, 2)
    assert constant(From(Point(-2, 8), "X")) == Point(-2, 8)
    assert constant(Between("X", "Y")) == Point(0, 0)


def test_coefficient_row() -> None:
    column = Map({"X": 0, "Y": 1, "Z": 2})
    assert coefficient_row("Z", Between("X", "Y"), column).tolist() == [-0.5, -0.5, 1.0]
    # A name that depends on itself sums its weights.
    assert coefficient_row("X", From(Point(1, 1), "X"), column).tolist() == [0.0, 0.0, 0.0]


def test_part1_lstsq_example() -> None:
    assert part1_lstsq(EXAMPLE) == part1(EXAMPLE) == "10185,13797"


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_lstsq_input() -> None:
    data = parse(INPUT_FILE.read())
    assert part1_lstsq(data) == part1(data) == "18916,12073"

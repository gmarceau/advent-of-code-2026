import sys

from immutables import Map
from plumbum import local

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402
from day07_rules import (  # noqa: E402
    At,
    Between,
    From,
    Instruction,
    dependencies,
    locate,
    parse,
    parse_line,
    parse_point,
)

EXAMPLE = parse((HERE / "example.txt").read())


def test_parse_point() -> None:
    assert parse_point("123,456") == Point(123, 456)
    assert parse_point("-2,+8") == Point(-2, 8)


def test_parse_line() -> None:
    assert parse_line("D is between E and B") == Instruction("D", Between("E", "B"))


def test_parse() -> None:
    assert len(EXAMPLE) == 8
    assert EXAMPLE[0] == Instruction("A", At(Point(10606, 13707)))
    assert EXAMPLE[1] == Instruction("B", From(Point(17, -161), "A"))
    assert EXAMPLE[4] == Instruction("G", From(Point(0, 0), "H"))
    assert EXAMPLE[5] == Instruction("SHOVEL", Between("F", "C"))


def test_dependencies() -> None:
    assert dependencies(At(Point(1, 2))) == ()
    assert dependencies(From(Point(-91, 60), "D")) == ("D",)
    assert dependencies(Between("E", "B")) == ("E", "B")


def test_locate() -> None:
    known = Map({"A": Point(10, 20), "B": Point(15, 27)})
    assert locate(At(Point(1, 2)), known) == Point(1, 2)
    assert locate(From(Point(-2, 8), "A"), known) == Point(8, 28)
    assert locate(From(Point(-2, 8), "Z"), known) is None
    assert locate(Between("A", "B"), known) == Point(12, 23)
    assert locate(Between("A", "Z"), known) is None

from plumbum import local

from day01 import parse, part1

EXAMPLE = parse((local.path(__file__).dirname / "example.txt").read())


def test_parse() -> None:
    assert len(EXAMPLE) == 21
    assert EXAMPLE[:3] == [57, 57, 55]


def test_part1_example() -> None:
    assert part1(EXAMPLE) == 186276

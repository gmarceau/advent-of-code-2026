import pytest
from plumbum import local

from day02 import parse, part1, part2

HERE = local.path(__file__).dirname
EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def test_parse() -> None:
    assert EXAMPLE == "obbvb"


@pytest.mark.parametrize(
    "program, distance",
    [("obbvb", 16), ("roygbv", 11), ("vbgyor", 30), ("vvvvvv", 35)],
)
def test_part1_examples(program: str, distance: int) -> None:
    assert part1(program) == distance


def test_part1_example() -> None:
    assert part1(EXAMPLE) == 16


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_input() -> None:
    assert part1(parse(INPUT_FILE.read())) == 3960


@pytest.mark.parametrize(
    "program, distance",
    [
        ("rybryb", 32),
        ("rrbbyy", 32),  # same colors as rybryb, so the same answer
        ("vrvbvg", 33),
        ("rvvvbg", 33),
        ("groovyyoyo", 55),
        ("roygbvroygbvroygbv", 103),
    ],
)
def test_part2_examples(program: str, distance: int) -> None:
    assert part2(program) == distance


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part2_input() -> None:
    assert part2(parse(INPUT_FILE.read())) == 6445

import pytest
from plumbum import local

from day05 import parse, part1, part2, press, reachable

HERE = local.path(__file__).dirname
EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def test_parse() -> None:
    assert EXAMPLE == ["9", "*9", "/2", "1->9", "oct", "bksp"]


@pytest.mark.parametrize(
    "value, button, expected",
    [
        (0, "3", 3),
        (3, "3", 33),
        (0, "*11", 0),
        (123, "*11", 1353),
        (118, "/7", 16),
        (16, "/7", 2),
        (101, "1->8", 808),
        (0, "0->8", 8),
        (123, "oct", 173),
        (173, "oct", 255),
        (26, "bksp", 2),
        (2, "bksp", 0),
        (0, "bksp", 0),
    ],
)
def test_press(value: int, button: str, expected: int) -> None:
    assert press(value, button) == expected


def test_reachable_example() -> None:
    assert sorted(reachable(EXAMPLE, 3)) == [
        0, 1, 2, 4, 5, 8, 9, 11, 13, 36, 40, 49, 81, 89, 99,
        119, 121, 143, 729, 819, 891, 999,
    ]  # fmt: skip


def test_part1_example() -> None:
    assert part1(EXAMPLE) == 4268


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_input() -> None:
    assert part1(parse(INPUT_FILE.read())) == 26802


def test_limit_makes_press_a_no_op() -> None:
    assert reachable(["8192", "*2"], presses=2, limit=9999) == {0, 8192}


def test_part2_example() -> None:
    assert part2(EXAMPLE) == 35332647


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part2_input() -> None:
    assert part2(parse(INPUT_FILE.read())) == 38501760  # not yet submitted

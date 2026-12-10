import pytest
from plumbum import local

from day01 import parse, part1

HERE = local.path(__file__).dirname
EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def test_parse() -> None:
    assert len(EXAMPLE) == 21
    assert EXAMPLE[:3] == [57, 57, 55]


def test_part1_example() -> None:
    assert part1(EXAMPLE) == 186276


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_input() -> None:
    assert part1(parse(INPUT_FILE.read())) == 122120325

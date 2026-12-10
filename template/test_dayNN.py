import pytest
from plumbum import local

from dayNN import parse, part1, part2

HERE = local.path(__file__).dirname
EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def test_parse() -> None:
    assert EXAMPLE


def test_part1_example() -> None:
    assert part1(EXAMPLE) == 0  # TODO: expected example answer


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_input() -> None:
    assert part1(parse(INPUT_FILE.read())) == 0  # TODO: answer once accepted


def test_part2_example() -> None:
    assert part2(EXAMPLE) == 0  # TODO: expected example answer

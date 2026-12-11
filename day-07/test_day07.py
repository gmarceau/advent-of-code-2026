import sys

import pytest
from plumbum import local

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from day07 import parse, part1, part2  # noqa: E402

EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def test_part1_example() -> None:
    assert part1(EXAMPLE) == "10185,13797"


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_input() -> None:
    assert part1(parse(INPUT_FILE.read())) == "18916,12073"  # accepted


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part2_input() -> None:
    assert part2(parse(INPUT_FILE.read())) == "17483,13992"  # accepted

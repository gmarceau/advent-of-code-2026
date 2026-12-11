import pytest
from plumbum import local

from day04 import parse, part1, part2

HERE = local.path(__file__).dirname
EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared

# Part Two's example document is distinct from Part One's
PART2_DOC = """rro??
?g
?g???
??r?????
??g?
??
yy?v?o
???v
b?g??
?y??v?or
????r?o
??
?????
?r??v?r"""
PART2_BARCODE = "rro???g?g?????r???????g???yy?v?o???vb?g???y??v?or????r?o????????r??v?r"


def test_parse() -> None:
    assert len(EXAMPLE) == 6
    assert EXAMPLE[:3] == ["rgbrgbrgbr", "?rv", "o??v???y"]


def test_part1_example() -> None:
    assert part1(EXAMPLE) == 16


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_input() -> None:
    assert part1(parse(INPUT_FILE.read())) == 7931


def test_part2_example() -> None:
    assert part2(PART2_DOC.split("\n")) == 16


def test_part2_join() -> None:
    assert "".join(PART2_DOC.split("\n")) == PART2_BARCODE


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part2_input() -> None:
    assert part2(parse(INPUT_FILE.read())) == 1591

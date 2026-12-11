"""Advent of Code 2026, Day 4: Perilous Pier. See problem.md."""

from plumbum import LocalPath, cli, local

HERE = local.path(__file__).dirname


def parse(text: str | bytes) -> list[str]:
    return (text.decode() if isinstance(text, bytes) else text).split()


def min_instructions(barcode: str) -> int:
    """Fewest printer instructions reproducing this barcode.

    Instructions I of length p produce I repeated, truncated to the barcode
    length; so position i must match I[i mod p]. Length p is feasible iff all
    known positions in the same residue class mod p have the same color.
    """
    def feasible(p: int) -> bool:
        return all(len(set(barcode[r::p]) - {"?"}) <= 1 for r in range(p))

    # p = len(barcode) always works: every residue class is a single position.
    return next(p for p in range(1, len(barcode) + 1) if feasible(p))


def part1(data: list[str]) -> int:
    return sum(min_instructions(barcode) for barcode in data)


def part2(data: list[str]) -> int:
    # The document is one barcode: the newlines were accidental.
    return min_instructions("".join(data))


class Day04(cli.Application):
    """Solve Day 4 for INPUT_FILE (default: input.txt next to this script)."""

    @cli.positional(cli.ExistingFile)
    def main(self, input_file: LocalPath = HERE / "input.txt") -> None:
        data = parse(input_file.read())
        print("Part 1:", part1(data))
        try:
            print("Part 2:", part2(data))
        except NotImplementedError:
            print("Part 2: not implemented")


if __name__ == "__main__":
    Day04.run()

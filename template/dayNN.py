"""Advent of Code 2026, Day N: TITLE. See problem.md."""

from plumbum import LocalPath, cli, local

HERE = local.path(__file__).dirname


def parse(text: str | bytes) -> list[int]:
    raise NotImplementedError


def part1(data: list[int]) -> int:
    raise NotImplementedError


def part2(data: list[int]) -> int:
    raise NotImplementedError


class DayNN(cli.Application):
    """Solve Day N for INPUT_FILE (default: input.txt next to this script)."""

    @cli.positional(cli.ExistingFile)
    def main(self, input_file: LocalPath = HERE / "input.txt") -> None:
        data = parse(input_file.read())
        print("Part 1:", part1(data))
        try:
            print("Part 2:", part2(data))
        except NotImplementedError:
            print("Part 2: not implemented")


if __name__ == "__main__":
    DayNN.run()

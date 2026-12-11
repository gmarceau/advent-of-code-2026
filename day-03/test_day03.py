import random
import sys

import pytest
from plumbum import local

import day03
from day03 import (
    Trees,
    dense_is_faster,
    complement_serial_seconds,
    dense_serial_seconds,
    fastest_serial_algorithm,
    parse,
    part1,
    part2,
    plan_part2,
    plan_rows,
    serial_seconds,
)
from day03_dense import part2_dense
from day03_sparse import part2_sparse

HERE = local.path(__file__).dirname
EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def test_parse() -> None:
    assert len(EXAMPLE) == 9
    assert (0, 0) in EXAMPLE and (4, 4) in EXAMPLE and (1, 1) not in EXAMPLE


def test_part1_example() -> None:
    assert part1(EXAMPLE) == 5


ONE_SQUARE = [
    "#...#\n.....\n.....\n.....\n#...#",
    ".#..#\n.....\n.....\n.#..#\n.....",
    ".....\n.....\n.##..\n.##..\n.....",
    "#.###\n.##.#\n##.##\n.#.#.\n.##.#",
]
TWO_SQUARES = [
    "#..#\n.##.\n.##.\n#..#",
    "#...#\n.....\n..#.#\n.....\n#.#.#",
    "#...#..\n.......\n..#...#\n.......\n#...#..\n.......\n..#...#",
    ".##..\n.##.#\n.....\n#.##.\n..##.",
]
FULL = "#####\n#####\n#####\n#####\n#####"


@pytest.mark.parametrize(
    "grid, squares",
    [(g, 1) for g in ONE_SQUARE] + [(g, 2) for g in TWO_SQUARES] + [(FULL, 30)],
)
def test_part1_examples(grid: str, squares: int) -> None:
    assert part1(parse(grid)) == squares


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_input() -> None:
    assert part1(parse(INPUT_FILE.read())) == 361


ONE_ROTATED_SQUARE = [
    "#...#\n.....\n.....\n.....\n#...#",
    ".#...\n....#\n.....\n#....\n...#.",
    "..#..\n.....\n#...#\n.....\n..#..",
    "....#..\n.......\n#......\n.......\n......#\n.......\n..#....",
]
SIX_ROTATED_SQUARES = [
    "#..#..#\n.......\n.......\n#..#..#\n.......\n.......\n#..#..#",
    "..#....\n....#..\n.#....#\n...#...\n#....#.\n..#....\n....#..",
]
FIVE_ROTATED_SQUARES = "#.###\n.##.#\n##.##\n.#.#.\n.##.#"
FULL_7X7 = "\n".join(["#######"] * 7)


@pytest.mark.parametrize(
    "grid, squares",
    [(g, 1) for g in ONE_ROTATED_SQUARE]
    + [(g, 6) for g in SIX_ROTATED_SQUARES]
    + [(FIVE_ROTATED_SQUARES, 5), (FULL_7X7, 196)],
)
def test_part2_examples(grid: str, squares: int) -> None:
    assert part2(parse(grid)) == squares


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part2_input() -> None:
    assert part2(parse(INPUT_FILE.read())) == 1880


@pytest.mark.parametrize(
    "grid, dense, squares",
    [(ONE_ROTATED_SQUARE[1], False, 1), (FULL_7X7, True, 196)],
    ids=["sparse", "dense"],
)
def test_part2_on_worker_processes(
    grid: str, dense: bool, squares: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With free startup, the plan puts even these tiny maps on workers.
    monkeypatch.setattr(day03, "startup_seconds", lambda processes: 0.0)
    monkeypatch.setattr(day03, "SHIP_NS_PER_BYTE", 0.0)
    trees = parse(grid)
    assert dense_is_faster(trees) == dense  # so that both algorithms run
    assert plan_part2(trees, max_processes=2).processes == 2
    monkeypatch.setattr("day03_parallel._default_processes", 2)
    assert part2(trees) == squares


def test_cli_with_worker_processes() -> None:
    # On a map this small the plan stays serial: this checks that -j is
    # accepted and changes no answer. test_part2_on_worker_processes covers
    # part2 on workers.
    with local.tempdir() as tmp:
        (tmp / "map.txt").write(FULL_7X7)
        output = local[sys.executable](HERE / "day03.py", "-j", "2", tmp / "map.txt")
    assert output.splitlines() == ["Part 1: 91", "Part 2: 196"]


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_dense_is_chosen_for_the_input() -> None:
    # Only speed depends on the choice, so no answer would show it changing.
    assert dense_is_faster(parse(INPUT_FILE.read()))


def test_plan_stays_serial_on_small_maps() -> None:
    # A few hundred milliseconds of work: starting workers would cost more.
    assert plan_part2(EXAMPLE, max_processes=8).processes == 1


def test_plan_is_serial_when_only_one_process_is_allowed() -> None:
    big = {(r, c) for r in range(0, 1300, 3) for c in range(0, 1300, 11)}
    assert plan_part2(big, max_processes=1).processes == 1


def test_plan_never_predicts_slower_with_more_processes_allowed() -> None:
    big = {(r, c) for r in range(0, 1300, 3) for c in range(0, 1300, 11)}
    times = [plan_part2(big, max_processes=p).seconds for p in (1, 2, 4, 8)]
    assert times == sorted(times, reverse=True)


def test_plan_picks_the_serially_faster_algorithm_when_serial() -> None:
    big = {(r, c) for r in range(0, 1300, 3) for c in range(0, 1300, 11)}
    single = "dense" if dense_is_faster(big) else "sparse"
    plan = plan_part2(big, max_processes=1)
    assert plan.algorithm in (single, "rows")
    best = min(min(serial_seconds(big).values()), plan_rows(big).seconds)
    assert plan.seconds == best


def full_map(height: int, width: int) -> Trees:
    return {(r, c) for r in range(height) for c in range(width)}


def random_map(height: int, width: int, density: float, seed: int = 0) -> Trees:
    rng = random.Random(seed)
    return {
        (r, c) for r in range(height) for c in range(width) if rng.random() < density
    }


def with_holes(height: int, width: int, holes: int, seed: int = 0) -> Trees:
    """A full map less `holes` random cells, its far corner kept so that its
    extent stays height x width."""
    rng = random.Random(seed)
    cells = [(r, c) for r in range(height) for c in range(width - 1)]
    return full_map(height, width) - set(rng.sample(cells, holes))


@pytest.mark.parametrize(
    "height, width, transposed",
    [(1000, 100, True), (100, 1000, False), (300, 300, False)],
    ids=["tall", "wide", "square"],
)
def test_plan_solves_dense_in_the_wide_orientation(
    height: int, width: int, transposed: bool
) -> None:
    # Cost model only: half-full maps are far too crowded for sparse and
    # have far too many holes for complement, so the plan is dense, and part 2
    # is not run.
    plan = plan_part2(random_map(height, width, 0.5), max_processes=1)
    assert (plan.algorithm, plan.transposed) == ("dense", transposed)


@pytest.mark.parametrize(
    "trees, algorithm",
    [
        (with_holes(200, 200, 50), "complement"),
        (random_map(200, 200, 0.5), "dense"),
        (random_map(200, 200, 0.01), "sparse"),
    ],
    ids=["50 holes", "half full", "1% full"],
)
def test_plan_picks_the_algorithm_for_the_density(trees: Trees, algorithm: str) -> None:
    # Cost model only: part 2 is not run.
    assert plan_part2(trees, max_processes=1).algorithm == algorithm
    assert fastest_serial_algorithm(trees) == algorithm


def test_plan_picks_dense_once_the_holes_are_many() -> None:
    # The holes' pairs grow as their square: 50 holes favour complement
    # (above), 5,000 (1 in 8 cells) dense.
    assert fastest_serial_algorithm(with_holes(200, 200, 5000)) == "dense"


def test_wide_complement_is_predicted_faster_than_tall() -> None:
    # A hole finds its partners as B and L below it, so tall maps find more
    # squares per pair of holes.
    trees = 100 * 1000 - 500
    assert complement_serial_seconds(trees, 100, 1000) < complement_serial_seconds(
        trees, 1000, 100
    )


def test_plan_solves_complement_in_the_wide_orientation() -> None:
    tall = with_holes(1000, 200, 500)
    plan = plan_part2(tall, max_processes=1)
    assert (plan.algorithm, plan.transposed) == ("complement", True)


def test_wide_dense_is_predicted_faster_than_tall() -> None:
    assert dense_serial_seconds(100, 1000) < dense_serial_seconds(1000, 100)


@pytest.mark.parametrize(
    "height, width", [(1, 30), (30, 1), (5, 17), (17, 5)]
)
def test_full_wide_or_tall_map(height: int, width: int) -> None:
    # On a full map, the squares of side s (any rotation) number
    # s * (height - s) * (width - s) for s up to the short side.
    expected = sum(
        s * (height - s) * (width - s) for s in range(1, min(height, width))
    )
    trees = full_map(height, width)
    assert part2(trees) == part2_dense(trees) == part2_sparse(trees) == expected

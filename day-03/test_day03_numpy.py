"""Edge cases for part2_numpy. Random maps of every density and shape go
through day03.part2, which is part2_numpy, in test_day03_properties."""

import random
from collections.abc import Callable

import pytest

import day03
from day03 import Trees
from day03_numpy import as_grid, part2_numpy, wider_than_tall
from day03_sparse import part2_sparse


def test_no_trees() -> None:
    assert part2_numpy(set()) == 0


def test_one_tree() -> None:
    assert part2_numpy({(0, 0)}) == 0


def test_grid_marks_the_trees() -> None:
    grid = as_grid({(0, 2), (1, 0)})
    assert grid.shape == (2, 3)
    assert grid.tolist() == [[False, False, True], [True, False, False]]


def test_full_map() -> None:
    # Squares of side 1 to 6 in a 7 x 7 map, each with side - 1 tilted ones
    # inside its bounding box: sum of (7 - s)^2 * s.
    full = {(r, c) for r in range(7) for c in range(7)}
    assert part2_numpy(full) == 196


@pytest.mark.parametrize("height, width", [(3, 200), (200, 3), (1, 50), (50, 1)])
def test_wide_and_tall_maps(height: int, width: int) -> None:
    rng = random.Random(height * width)
    trees: Trees = {
        (r, c) for r in range(height) for c in range(width) if rng.random() < 0.6
    }
    assert part2_numpy(trees) == part2_sparse(trees)


def test_tall_grid_is_laid_wide() -> None:
    grid = as_grid({(0, 0), (4, 1)})
    assert wider_than_tall(grid).shape == (2, 5)
    assert wider_than_tall(grid).tolist() == grid.T.tolist()


DIAGONAL_3000 = {(k, k) for k in range(3000)}  # 0.03% full: minutes for NumPy
FULL_30 = {(r, c) for r in range(30) for c in range(30)}


@pytest.mark.parametrize(
    "trees, solver", [(DIAGONAL_3000, "sparse"), (FULL_30, "numpy")]
)
def test_part2_takes_sparse_only_on_very_sparse_maps(
    trees: Trees, solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    used: list[str] = []

    def spy(name: str) -> Callable[[Trees], int]:
        def solve(_: Trees) -> int:
            used.append(name)
            return 0

        return solve

    monkeypatch.setattr(day03, "part2_sparse", spy("sparse"))
    monkeypatch.setattr(day03, "part2_numpy", spy("numpy"))
    day03.part2(trees)
    assert used == [solver]

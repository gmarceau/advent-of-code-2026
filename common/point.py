"""A point on the integer grid, shared by the days that need coordinates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    x: int
    y: int

    def __str__(self) -> str:
        """`x,y`, the way the puzzles write coordinates."""
        return f"{self.x},{self.y}"

    def __add__(self, other: Point) -> Point:
        return Point(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Point) -> Point:
        return Point(self.x - other.x, self.y - other.y)

    def __floordiv__(self, divisor: int) -> Point:
        return Point(self.x // divisor, self.y // divisor)

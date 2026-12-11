from common.point import Point


def test_add_and_sub() -> None:
    assert Point(1, 2) + Point(10, -20) == Point(11, -18)
    assert Point(1, 2) - Point(10, -20) == Point(-9, 22)


def test_floordiv() -> None:
    assert Point(10, 7) // 2 == Point(5, 3)
    assert Point(-3, -4) // 2 == Point(-2, -2)  # floors toward -infinity


def test_str() -> None:
    assert str(Point(10185, -13797)) == "10185,-13797"

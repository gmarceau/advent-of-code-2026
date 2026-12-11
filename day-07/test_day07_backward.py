import sys

import pytest
from immutables import Map
from plumbum import local

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from common.point import Point  # noqa: E402
from day07 import part1  # noqa: E402
from day07_backward import (  # noqa: E402
    Check,
    Continued,
    Extend,
    Fork,
    Link,
    Placed,
    Shortcut,
    backward,
    definitions_of,
    ends_chain,
    from_top,
    grown,
    index_of,
    part1_backward,
    part1_backward_cost,
    pushed,
)
from day07_rules import At, Between, From, Instruction, parse  # noqa: E402

ZERO = Point(0, 0)

EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def test_definitions_of() -> None:
    data = parse("""X is at 1,2
Y is +1,+1 from X
X is between Y and Y""")
    assert dict(definitions_of(data)) == {"X": (At(Point(1, 2)), Between("Y", "Y")), "Y": (From(Point(1, 1), "X"),)}


def test_pushed() -> None:
    assert pushed(["a", "b"], ("c", None)) == ("a", ("b", ("c", None)))
    assert pushed([], None) is None


def test_index_of_dependents() -> None:
    # Z waits on X once, though it names X twice; Y and W wait on X too, and W on Y.
    data = parse("""Z is between X and X
Y is +1,+0 from X
W is between X and Y""")
    index = index_of(data)
    assert dict(index.dependents) == {"X": 3, "Y": 1}
    assert index.definitions == definitions_of(data)


def test_ends_chain() -> None:
    data = parse("""T is between A and B
A is +1,+0 from P
B is +1,+0 from S
C is +1,+0 from S
B is at 0,0""")
    index = index_of(data)
    # P has one dependent and no `between`: it sits inside a chain.
    assert not ends_chain(index, "P")
    # S has two dependents, B and C.
    assert ends_chain(index, "S")
    # T can be located between two names.
    assert ends_chain(index, "T")


def test_grown_chain_of_froms() -> None:
    # T is three `from`s above A: each link adds up the offsets and points up to the link above.
    data = parse("""T is +1,+0 from X
X is +0,+10 from Y
Y is +100,+0 from A
A is at 5,5""")
    index = index_of(data)
    top = Link("T", ZERO, "T", None)
    x = grown(index, top, From(Point(1, 0), "X"))
    assert isinstance(x, Continued)
    assert x.link == Link("X", Point(1, 0), "T", top) and x.link.up is top
    y = grown(index, x.link, From(Point(0, 10), "Y"))
    assert isinstance(y, Continued)
    assert y.link.offset == Point(1, 10) and y.link.up is x.link
    a = grown(index, y.link, From(Point(100, 0), "A"))
    assert isinstance(a, Continued)
    assert a.link.offset == Point(101, 10) and a.link.up is y.link
    # A is at a fixed point, so T is located.
    assert grown(index, a.link, At(Point(5, 5))) == Placed("T", Point(106, 15))


def test_grown_two_definitions_share_up() -> None:
    # X has two definitions: both chains below it point up to X's link.
    data = parse("""T is +1,+0 from X
X is +1,+0 from Y
X is +2,+0 from Z""")
    index = index_of(data)
    x = Link("X", Point(1, 0), "T", Link("T", ZERO, "T", None))
    y, z = (grown(index, x, rule) for rule in definitions_of(data)["X"])
    assert isinstance(y, Continued) and isinstance(z, Continued)
    assert y.link == Link("Y", Point(2, 0), "T", x)
    assert z.link == Link("Z", Point(3, 0), "T", x)
    assert y.link.up is z.link.up is x


def test_grown_outcomes() -> None:
    data = parse("""T is +1,+0 from X
X is +1,+0 from J
X is +2,+0 from P
U is +1,+1 from J
T is between J and K""")
    index = index_of(data)
    top = Link("T", ZERO, "T", None)
    x = Link("X", Point(1, 0), "T", top)
    # At: the head is the chain's offset from the fixed point.
    assert grown(index, x, At(Point(10, 10))) == Placed("T", Point(11, 10))
    # From a name that is not a junction: the chain goes on.
    assert grown(index, x, From(Point(2, 0), "P")) == Continued(Link("P", Point(3, 0), "T", x))
    # From a junction (J has two dependents): a shortcut from it to the head.
    assert grown(index, x, From(Point(1, 0), "J")) == Shortcut(Instruction("T", From(Point(2, 0), "J")))
    # Between: a fork on the head's own definition.
    assert grown(index, top, Between("J", "K")) == Fork(Instruction("T", Between("J", "K")))


def test_backward() -> None:
    first, second, *rest = backward(EXAMPLE, "SHOVEL")
    # The target heads the first chain.
    top = Link("SHOVEL", ZERO, "SHOVEL", None)
    assert first.goals == (Extend(top, (Between("F", "C"),)), None)
    # SHOVEL is between F and C: both start chains of their own, F on top.
    f, c, *_below = from_top(second.goals)
    assert f == Extend(Link("F", ZERO, "F", top), (At(Point(9960, 13817)),))
    assert c == Extend(Link("C", ZERO, "C", top), (From(Point(-91, 60), "D"),))
    assert isinstance(f, Extend) and isinstance(c, Extend) and f.link.up is c.link.up
    # The stream ends when no goal is left. G and H are never reached, and A,
    # inside B's chain, is reached but never located itself.
    last = rest[-1]
    assert last.goals is None
    assert dict(last.known) == {
        "SHOVEL": Point(10185, 13797),
        "F": Point(9960, 13817),
        "C": Point(10410, 13777),
        "D": Point(10501, 13717),
        "E": Point(10379, 13888),
        "B": Point(10623, 13546),
    }
    assert set(last.opened) == {"SHOVEL", "F", "C", "D", "E", "B", "A"}


def test_part1_backward_example() -> None:
    assert part1_backward(EXAMPLE) == part1(EXAMPLE) == "10185,13797"
    # Seven names opened, one definition each: 7 Extend visits. Five checks:
    # SHOVEL when F is located (C is missing), D when E is (B is missing), D
    # when B is, C when D is, SHOVEL when C is.
    assert part1_backward_cost(EXAMPLE) == ("10185,13797", 7 + 5)


def test_part1_backward_seeded() -> None:
    # Seeded with C, the search stops there: SHOVEL waits on F alone.
    seed = Map({"C": Point(10410, 13777)})
    # Extend SHOVEL and F, then check SHOVEL.
    assert part1_backward_cost(EXAMPLE, known=seed) == ("10185,13797", 3)
    # A seeded target costs nothing.
    assert part1_backward_cost(EXAMPLE, known=Map({"SHOVEL": Point(0, 0)})) == ("0,0", 0)


def test_part1_backward_dead_end_then_a_good_definition() -> None:
    # X's first definition dead-ends on U, undefined; the second works.
    data = parse("""T is +1,+1 from X
X is +5,+5 from U
X is between Y and Z
Y is at 0,0
Z is at 4,6""")
    answer, cost = part1_backward_cost(data, "T")
    assert answer == "3,4"
    # Extend T, X (from U), U (no definition), X (between), Y; check X (Z is
    # missing); Extend Z; check X, then T.
    assert cost == 9


def test_part1_backward_cycle() -> None:
    # A's first definition loops through B back to A; the second breaks out.
    data = parse("""A is +1,+0 from B
B is +1,+0 from A
A is between C and C
C is at 7,7
T is between A and B""")
    assert part1_backward(data, "T") == part1(data, "T") == "7,7"


def test_backward_fails() -> None:
    # The target cannot be located: the stream ends with it still unknown.
    data = parse("""T is +1,+1 from U
T is between T and T""")
    last = list(backward(data, "T"))[-1]
    assert last.goals is None and "T" not in last.known


def test_a_located_head_drops_its_other_definitions() -> None:
    # The `at` is tried first, though it comes second: X is located in one
    # Extend visit. The leftover Extend, with the `between`, is dropped in one
    # more. Y and W are never opened.
    data = parse("""X is between Y and W
X is at 0,0
Y is at 1,1
W is at 3,3""")
    *_steps, last = backward(data, "X")
    assert last.known == Map({"X": ZERO})
    assert last.cost == 2
    assert set(last.opened) == {"X"}


def test_a_located_name_is_never_checked_again() -> None:
    # T waits on J1 (J1 needs M, which needs T), then is located from J2.
    # T's waits are removed as soon as it is located, so when J1 is located
    # later, it checks nothing.
    data = parse("""T is +0,+0 from J1
T is +2,+0 from J2
J1 is between M and M
M is +0,+0 from T
Z is +0,+0 from T
J2 is at 5,5""")
    searches = list(backward(data, "T"))
    assert any("T" in search.waiting.get("J1", Map()) for search in searches)
    tops = [search.goals[0] for search in searches if search.goals is not None]
    stale = [
        top for search, top in zip(searches, tops) if isinstance(top, Check) and top.instruction.name in search.known
    ]
    assert stale == []
    assert dict(searches[-1].known) == {"T": Point(7, 5), "M": Point(7, 5), "J1": Point(7, 5)}


def test_between_opens_two_chains_first_input_on_top() -> None:
    # After the head's `between` is tried, each input starts a new chain, the
    # first on top, both below the head's own link.
    data = parse("""T is between P and Q
P is at 0,0
Q is at 2,2""")
    _first, second, *_rest = backward(data, "T")
    p, q, *_below = from_top(second.goals)
    assert isinstance(p, Extend) and isinstance(q, Extend)
    assert (p.link.name, p.link.head, p.link.offset) == ("P", "P", ZERO)
    assert (q.link.name, q.link.head, q.link.offset) == ("Q", "Q", ZERO)
    assert p.link.up is q.link.up and p.link.up is not None and p.link.up.name == "T"


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_backward_input() -> None:
    data = parse(INPUT_FILE.read())
    answer, cost = part1_backward_cost(data)
    assert answer == part1(data) == "18916,12073"
    # Goals visited: one Extend per definition tried, one Check per input
    # located for a waiting shortcut or fork, and the goals dropped because
    # nothing was left to do.
    assert cost == 305


def froms(prefix: str, length: int, start: str) -> list[str]:
    """`{prefix}1 is +1,+0 from start`, `{prefix}2 is +1,+0 from {prefix}1`, ..."""
    names = [start, *(f"{prefix}{i}" for i in range(1, length + 1))]
    return [f"{name} is +1,+0 from {origin}" for origin, name in zip(names, names[1:])]


def test_shared_dead_chain_is_dug_once() -> None:
    # Each of k names first tries D1, the top of one long dead chain, then the
    # next name. The chain is dug once: O(k), not O(k^2).
    k = 100
    lines = [line for i in range(k) for line in (f"P{i} is +1,+0 from D1", f"P{i} is +1,+0 from P{i + 1}")]
    data = parse("\n".join([*lines, f"P{k} is at 0,0", *(f"D{i} is +1,+0 from D{i + 1}" for i in range(1, k))]))
    answer, cost = part1_backward_cost(data, "P0")
    assert answer == part1(data, "P0")
    assert cost < 5 * len(data)


def tower(n: int) -> list[str]:
    """X0 defined twice from X1, X1 twice from X2, ..., down to X{n}, undefined."""
    return [line for i in range(n) for line in (f"X{i} is +1,+0 from X{i + 1}", f"X{i} is +0,+1 from X{i + 1}")]


def test_nested_two_definition_names_are_linear() -> None:
    # Every path through the tower dead-ends at X16: the old depth-first search tried all 2^16.
    # X0's way out comes last.
    data = parse("\n".join([*tower(16), "X0 is +1,+1 from A", "A is at 5,5"]))
    answer, cost = part1_backward_cost(data, "X0")
    assert answer == part1(data, "X0") == "6,6"
    assert cost < 5 * len(data)


def test_nested_two_definition_names_in_a_cycle_are_linear() -> None:
    # The same, with the bottom looping back to X0: every failure is inside the cycle.
    data = parse("\n".join([*tower(16), "X16 is +1,+1 from X0", "X0 is +1,+1 from A", "A is at 5,5"]))
    answer, cost = part1_backward_cost(data, "X0")
    assert answer == part1(data, "X0") == "6,6"
    assert cost < 5 * len(data)


def test_single_chain_costs_one_visit_per_name() -> None:
    # X{n} down to A: n froms, then A's `at`, one Extend each.
    n = 50
    data = parse("\n".join(["A is at 0,0", *froms("X", n, "A")]))
    assert part1_backward_cost(data, f"X{n}") == (f"{n},0", n + 1)


def test_cycle_and_sibling_is_cheap() -> None:
    # X is between Y and W, or at 0,0; Y is between Q and X; W tops a
    # long chain. X's `at` is tried first, so W's chain is never dug.
    m = 3200
    data = parse(
        "\n".join(
            [
                "X is between Y and W",
                "X is at 0,0",
                "Y is between Q and X",
                "QA is at 0,0",
                *froms("Q_", 80, "QA"),
                "Q is +0,+0 from Q_80",
                "WA is at 0,0",
                *froms("W_", m, "WA"),
                f"W is +0,+0 from W_{m}",
                *froms("T_", 40, "X"),
            ]
        )
    )
    answer, cost = part1_backward_cost(data, "T_40")
    assert answer == part1(data, "T_40") == "40,0"
    assert cost < 100

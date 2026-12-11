import sys

import pytest
from plumbum import local

HERE = local.path(__file__).dirname
sys.path.insert(0, str(HERE.dirname))  # the repo root, for the shared modules

from day07 import part1  # noqa: E402
from day07_backward import definitions_of, part1_backward_cost  # noqa: E402
from day07_forward import part1_worklist_cost  # noqa: E402
from day07_hybrid import hybrid, part1_hybrid, part1_hybrid_cost  # noqa: E402
from day07_rules import Instructions, dependencies, parse  # noqa: E402
from hypothesis import given  # noqa: E402
from test_day07_properties import Puzzle, puzzles, reachable  # noqa: E402

EXAMPLE = parse((HERE / "example.txt").read())
INPUT_FILE = HERE / "input.txt"  # gitignored: AoC asks that inputs not be shared


def chain(prefix: str, length: int, start: str) -> list[str]:
    """`{prefix}1 is +1,+0 from start`, `{prefix}2 is +1,+0 from {prefix}1`, ..."""
    names = [start, *(f"{prefix}{i}" for i in range(1, length + 1))]
    return [f"{name} is +1,+0 from {origin}" for origin, name in zip(names, names[1:])]


def closure_bound(data: Instructions, target: str) -> int:
    """bound_C: the number of names in the target's backward closure, plus, for
    each instruction that defines one of them, 1 + its number of dependencies."""
    definitions = definitions_of(data)
    # The target and every name it depends on, directly or not.
    closure = {target} | reachable(definitions, target)
    # Each name opened once, each definition tried once, each shortcut checked once per input.
    return len(closure) + sum(1 + len(dependencies(rule)) for name in closure for rule in definitions.get(name, ()))


def assert_within_bound(data: Instructions, target: str) -> int:
    """The hybrid agrees with part1, and costs at most twice the cheaper of
    the forward search and the closure bound. Returns the hybrid's cost."""
    answer, cost = part1_hybrid_cost(data, target)
    assert answer == part1(data, target)
    _answer, forward = part1_worklist_cost(data, target)
    assert cost <= 2 * min(forward, closure_bound(data, target))
    return cost


def test_hybrid_when_forward_is_bad() -> None:
    # T sits at the end of a long chain, beside many long unrelated chains:
    # the forward search walks them all, the backward one only T's.
    unrelated = [line for i in range(10) for line in [f"S{i} is at 0,0", *chain(f"W{i}_", 40, f"S{i}")]]
    data = parse("\n".join(["A is at 0,0", *chain("X", 40, "A"), "T is +0,+1 from X40", *unrelated]))
    _answer, forward = part1_worklist_cost(data, "T")
    _answer, backward_ = part1_backward_cost(data, "T")
    assert forward > 5 * backward_
    assert assert_within_bound(data, "T") < forward


def test_hybrid_when_backward_is_bad() -> None:
    # T's first definitions each dead-end at the bottom of a long chain; its
    # last is one step from an `at`. The backward search digs every chain.
    dead_ends = [line for i in range(10) for line in chain(f"D{i}_", 40, f"U{i}")]
    firsts = [f"T is +0,+1 from D{i}_40" for i in range(10)]
    data = parse("\n".join([*firsts, "T is +0,+1 from A", "A is at 0,0", *dead_ends]))
    _answer, forward = part1_worklist_cost(data, "T")
    _answer, backward_ = part1_backward_cost(data, "T")
    assert backward_ > 5 * forward
    assert assert_within_bound(data, "T") < backward_


def test_hybrid_meets_in_the_middle() -> None:
    # Five unrelated chains grow beside X's, so every generation checks six
    # instructions, and the backward search gets six goals a turn. The
    # backward search goes down from X40 (X39, X38, ...) while the forward
    # search climbs up (A, X1, ...). The backward search stops at the first
    # name the forward search hands it, so it never extends the bottom of X's
    # chain.
    unrelated = [line for i in range(5) for line in [f"S{i} is at 0,0", *chain(f"W{i}_", 40, f"S{i}")]]
    data = parse("\n".join(["A is at 0,0", *chain("X", 40, "A"), *unrelated]))
    met = next(turn for turn in hybrid(data, "X40") if "X40" in turn.search.known)
    assert "X40" not in met.generation.known
    assert met.search.cost == 36 < part1_backward_cost(data, "X40")[1] == 41
    assert met.cost == 36 + 30


def test_hybrid_when_a_seed_closes_a_cycle() -> None:
    # The counterexample from the big-O review. X is between Y and W, or else
    # between XA and XB. (The review used an `at`, but the backward search now
    # tries `at`s first.) Y is between Q and X. Q tops a short chain, W a long
    # one, and T40 is a chain of `from`s above X. 77 junk chains keep every
    # forward generation 80 wide. The plain backward search meets X on its own
    # path and digs all of W. The forward search locates X in its first
    # generation, while the backward search is still inside Q. Handing X over
    # must stop the backward search from digging W, and from going below X.
    lines = [
        "X is between Y and W",
        "X is between XA and XB",
        "XA is at 0,0",
        "XB is at 0,0",
        "Y is between Q and X",
        "QA is at 0,0",
        *chain("Q_", 80, "QA"),
        "Q is +0,+0 from Q_80",
        "WA is at 0,0",
        *chain("W_", 3200, "WA"),
        "W is +0,+0 from W_3200",
        *chain("T", 40, "X"),
        *(line for i in range(77) for line in [f"J{i} is at 0,0", *chain(f"J{i}_", 42, f"J{i}")]),
    ]
    data = parse("\n".join(lines))
    _answer, forward = part1_worklist_cost(data, "T40")
    _answer, backward_ = part1_backward_cost(data, "T40")
    assert 5 * assert_within_bound(data, "T40") < min(forward, backward_)


@given(puzzles())
def test_hybrid_stays_within_the_bound(puzzle: Puzzle) -> None:
    assert_within_bound(puzzle.instructions, puzzle.target)


def test_part1_hybrid_example() -> None:
    assert part1_hybrid(EXAMPLE) == part1(EXAMPLE) == "10185,13797"
    assert_within_bound(EXAMPLE, "SHOVEL")


@pytest.mark.skipif(not INPUT_FILE.exists(), reason="input.txt is not committed")
def test_part1_hybrid_input() -> None:
    data = parse(INPUT_FILE.read())
    assert part1_hybrid(data) == "18916,12073"
    assert_within_bound(data, "SHOVEL")

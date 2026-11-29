"""Item assertions are split on the host: the container evaluates the call, the expected result never enters it."""

from __future__ import annotations

import math
import sys

import pytest

from soup_eval import assertions as a


def test_eq_splits_the_call_from_the_expected_literal() -> None:
    check = a.parse_assertion("assert remove_Occ('hello','l') == 'heo'")
    assert (check.op, check.mode, check.expr, check.expected) == ("eq", "value", "remove_Occ('hello', 'l')", "heo")


def test_parenthesised_call_and_trailing_space() -> None:
    check = a.parse_assertion("assert (max_height(root)) == 3 ")
    assert (check.expr, check.expected) == ("max_height(root)", 3)


def test_expected_on_the_left_is_swapped() -> None:
    check = a.parse_assertion("assert 5 == f(2)")
    assert (check.op, check.expr, check.expected) == ("eq", "f(2)", 5)


def test_an_assert_message_is_ignored_because_it_cannot_change_pass_or_fail() -> None:
    """MBPP task 362 writes `assert f(x) == 1,0`: the condition is `f(x) == 1` and the message is 0."""
    check = a.parse_assertion("assert max_occurrences([1,2,6,7,0,1,0,1,0]) == 1,0")
    assert (check.op, check.expr, check.expected) == ("eq", "max_occurrences([1, 2, 6, 7, 0, 1, 0, 1, 0])", 1)
    assert a.parse_assertion("assert f(1) == 1, 'message'").expected == 1


def test_not_equal() -> None:
    check = a.parse_assertion("assert f(2) != 5")
    assert (check.op, check.expected) == ("ne", 5)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("assert f(1) == [1, 2, (3, 4)]", [1, 2, (3, 4)]),
        ("assert f(1) == {'a': 1, 'b': [2]}", {"a": 1, "b": [2]}),
        ("assert f(1) == {1, 2}", {1, 2}),
        ("assert f(1) == -3.5", -3.5),
        ("assert f(1) == 2**10", 1024),
        ("assert f(1) == 7 // 2 + 1", 4),
        ("assert f(1) == set([3, 1])", {1, 3}),
        ("assert f(1) == float('inf')", math.inf),
        ("assert f(1) == tuple([1, 2])", (1, 2)),
        ("assert f(1) == sorted([3, 1, 2])", [1, 2, 3]),
        ("assert f(1) == None", None),
        ("assert f(1) == True", True),
        ("assert f(1) == b'ab'", b"ab"),
        ("assert f(1) == math.pi", math.pi),
        ("assert f(1) == sys.getsizeof((1, 'a'))", sys.getsizeof((1, "a"))),
    ],
)
def test_the_expected_side_is_evaluated_on_the_host(source: str, expected: object) -> None:
    check = a.parse_assertion(source)
    assert check.expected == expected
    assert type(check.expected) is type(expected)


def test_nan_expected() -> None:
    check = a.parse_assertion("assert f(1) == float('nan')")
    assert check.expected != check.expected


def test_is_none_true_false() -> None:
    assert a.parse_assertion("assert f(1) is None").op == "is"
    assert a.parse_assertion("assert f(1) is True").expected is True
    assert a.parse_assertion("assert f(1) is not False").op == "isnot"


def test_bare_truthiness() -> None:
    check = a.parse_assertion("assert f(1)")
    assert (check.op, check.mode, check.expr) == ("truthy", "truth", "f(1)")
    check = a.parse_assertion("assert not f(1)")
    assert (check.op, check.mode, check.expr) == ("falsy", "truth", "f(1)")


@pytest.mark.parametrize(
    "source",
    [
        "assert f(1) == g(2)",  # no expected side
        "assert 3 == 3",  # no call to evaluate
        "assert f(1) == 1 and g(1) == 2",
        "assert f(1) < 3",
        "assert f(1) == 1 == g(2)",
        "assert math.isclose(f(1), 2.0)",
        "assert f(1) == __import__('os').getcwd()",
        "assert f(1) == open('x').read()",
        "assert f(1) == (lambda: 1)()",
        "assert f(1) == [x for x in range(3)]",
        "assert f(1) == y",
        "assert f(1) == 10**10**10",
        "assert f(1) == 'a' * 10**9",
        "x = f(1)",
        "assert f(1) == 1; assert f(2) == 2",
        "this is not python (",
    ],
)
def test_other_shapes_are_refused_not_guessed(source: str) -> None:
    with pytest.raises(a.UnsupportedAssertion):
        a.parse_assertion(source)


def test_parse_tests_keeps_order_and_names_the_failing_one() -> None:
    checks = a.parse_tests(["assert f(1) == 1", "assert f(2) == 2"])
    assert [c.expr for c in checks] == ["f(1)", "f(2)"]
    with pytest.raises(a.UnsupportedAssertion, match="test 2"):
        a.parse_tests(["assert f(1) == 1", "assert f(2) < 2"])
    with pytest.raises(a.UnsupportedAssertion, match="no test"):
        a.parse_tests([])


def test_the_container_never_receives_an_expected_value() -> None:
    checks = a.parse_tests(["assert f('x') == 'SENTINEL-EXPECTED-91827'"])
    payload = a.container_expressions(checks)
    assert payload == [{"expr": "f('x')", "mode": "value"}]
    assert "SENTINEL" not in repr(payload)


def test_compare_semantics_are_those_of_assert() -> None:
    eq = a.parse_assertion("assert f(1) == 1")
    assert a.holds(eq, True)  # True == 1, as in the original assert
    assert a.holds(eq, 1.0)
    assert not a.holds(eq, 2)
    assert not a.holds(a.parse_assertion("assert f(1) == [1, 2]"), (1, 2))  # a tuple is not a list
    assert not a.holds(a.parse_assertion("assert f(1) == float('nan')"), math.nan)
    assert a.holds(a.parse_assertion("assert f(1) != 1"), 2)
    assert a.holds(a.parse_assertion("assert f(1) is None"), None)
    assert not a.holds(a.parse_assertion("assert f(1) is True"), 1)
    assert a.holds(a.parse_assertion("assert f(1)"), True)
    assert a.holds(a.parse_assertion("assert not f(1)"), False)
    assert not a.holds(eq, a.Unencodable("MyClass"))


def test_an_unencodable_value_is_equal_to_nothing() -> None:
    value = a.Unencodable("MyClass")
    assert value.__eq__(5) is False
    assert value.__eq__(value) is False
    assert value.__eq__(a.Unencodable("MyClass")) is False


@pytest.mark.parametrize(
    "source",
    [
        "assert f(1) == 5",
        "assert f(1) != 5",
        "assert f(1) is not None",
        "assert f(1) is not True",
        "assert f(1)",
        "assert not f(1)",
    ],
)
def test_an_unencodable_value_satisfies_no_assertion(source: str) -> None:
    """A value the container could not encode (a user class, a generator) fails every form, even `!=` and `is not`."""
    assert not a.holds(a.parse_assertion(source), a.Unencodable("MyClass"))

"""Split the item's own assertions so that the expected result stays on the host (amendment A0.4).

MBPP gives each item a list of assertions. In nearly all of them, `assert <call> == <literal>`, the expected result is
written inside the assertion. Sending the assertion into the container would put the expected result next to the
candidate code. Instead the host takes each assertion apart:

- the container is given the EXPRESSION that calls the candidate (`f(1, 2)`) and returns its value, encoded;
- the host evaluates the expected side itself, from the dataset text, with a small interpreter that knows literals,
  a few pure builtins and `sys.getsizeof`, and compares the value the container returned with it.

Supported shapes: `assert A == B`, `assert A != B`, `assert A is [not] True|False|None` and `assert f(...)` or
`assert not f(...)`, where one side of the comparison is evaluable on the host and the other is not. Anything else
raises `UnsupportedAssertion`: the item cannot be scored without putting its expected result in the container, and
nothing is guessed. `soup_eval verify-items` reports every such item before a run.
"""

from __future__ import annotations

import ast
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

MAX_SEQUENCE = 100_000  # largest sequence or integer (in bits) the host interpreter builds
MAX_POW_BITS = 10_000


class UnsupportedAssertion(ValueError):
    """An assertion that cannot be split into a call and an expected result."""


class _NotHostEvaluable(Exception):
    pass


@dataclass(frozen=True)
class Unencodable:
    """What the container returns for a value it cannot encode (an instance of a user class, a generator...)."""

    type_name: str

    def __eq__(self, other: object) -> bool:
        return False

    def __hash__(self) -> int:
        return hash(("Unencodable", self.type_name))


@dataclass(frozen=True)
class Check:
    op: str  # eq, ne, is, isnot, truthy, falsy
    mode: str  # "value": the container returns the value; "truth": it returns bool(value)
    expr: str  # source of the expression the container evaluates
    expected: Any  # evaluated on the host; None for truthy and falsy


_PURE_CALLS: dict[str, Callable[..., Any]] = {
    "set": set, "frozenset": frozenset, "tuple": tuple, "list": list, "dict": dict, "sorted": sorted,
    "float": float, "int": int, "str": str, "abs": abs, "round": round, "len": len, "min": min, "max": max,
    "sum": sum, "complex": complex, "bool": bool,
}  # fmt: skip
_ATTRIBUTES: dict[tuple[str, str], Any] = {
    ("math", "pi"): math.pi, ("math", "e"): math.e, ("math", "inf"): math.inf, ("math", "nan"): math.nan,
    ("math", "tau"): math.tau,
}  # fmt: skip
_BINARY = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
}  # fmt: skip
_UNARY = {ast.USub: lambda a: -a, ast.UAdd: lambda a: +a, ast.Not: lambda a: not a, ast.Invert: lambda a: ~a}


def _guard_size(value: Any) -> Any:
    if isinstance(value, str | bytes | list | tuple | set | frozenset | dict) and len(value) > MAX_SEQUENCE:
        raise _NotHostEvaluable("sequence too long")
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > MAX_POW_BITS:
        raise _NotHostEvaluable("integer too large")
    return value


def host_eval(node: ast.expr) -> Any:
    """Evaluate the expected side of an assertion. Raises `_NotHostEvaluable` for anything beyond the whitelist."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str | bytes | int | float | complex | bool | type(None)):
            return node.value
        raise _NotHostEvaluable("constant")
    if isinstance(node, ast.Tuple):
        return tuple(host_eval(e) for e in node.elts)
    if isinstance(node, ast.List):
        return [host_eval(e) for e in node.elts]
    if isinstance(node, ast.Set):
        return {host_eval(e) for e in node.elts}
    if isinstance(node, ast.Dict):
        if any(k is None for k in node.keys):
            raise _NotHostEvaluable("dict unpacking")
        return {host_eval(k): host_eval(v) for k, v in zip(node.keys, node.values, strict=True) if k is not None}
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](host_eval(node.operand))
    if isinstance(node, ast.BinOp):
        left, right = host_eval(node.left), host_eval(node.right)
        if isinstance(node.op, ast.Pow):
            if not (isinstance(left, int | float) and isinstance(right, int | float)):
                raise _NotHostEvaluable("power of a non-number")
            if (
                isinstance(left, int)
                and isinstance(right, int)
                and abs(right) * max(left.bit_length(), 1) > MAX_POW_BITS
            ):
                raise _NotHostEvaluable("power too large")
            return _guard_size(left**right)
        if type(node.op) in _BINARY:
            repeated = isinstance(node.op, ast.Mult) and isinstance(left, str | bytes | list | tuple)
            if repeated and isinstance(right, int) and len(left) * max(right, 0) > MAX_SEQUENCE:
                raise _NotHostEvaluable("repetition too long")
            return _guard_size(_BINARY[type(node.op)](left, right))
        raise _NotHostEvaluable("operator")
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        key = (node.value.id, node.attr)
        if key in _ATTRIBUTES:
            return _ATTRIBUTES[key]
        raise _NotHostEvaluable("attribute")
    if isinstance(node, ast.Call) and not node.keywords:
        func = node.func
        args = [host_eval(arg) for arg in node.args]
        if isinstance(func, ast.Name) and func.id in _PURE_CALLS:
            return _guard_size(_PURE_CALLS[func.id](*args))
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and (func.value.id, func.attr)
            == (
                "sys",
                "getsizeof",
            )
        ):
            return sys.getsizeof(*args)
        raise _NotHostEvaluable("call")
    raise _NotHostEvaluable(type(node).__name__)


def _evaluable(node: ast.expr) -> tuple[bool, Any]:
    try:
        return True, host_eval(node)
    except (_NotHostEvaluable, TypeError, ValueError, ArithmeticError, RecursionError):
        return False, None


def _is_simple_call(node: ast.expr) -> bool:
    """A call to a plain name whose arguments hold no other call: `is_even(4)`, not `isclose(f(1), 2.0)`."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not any(
            isinstance(n, ast.Call) for arg in (*node.args, *(k.value for k in node.keywords)) for n in ast.walk(arg)
        )
    )


def _unparse(node: ast.expr) -> str:
    return ast.unparse(node)


def parse_assertion(source: str) -> Check:
    """Take one assertion apart. Raises `UnsupportedAssertion` when its shape is not one of the supported ones."""
    try:
        tree = ast.parse(source.strip())
    except SyntaxError as error:
        raise UnsupportedAssertion(f"not valid Python: {error.msg}") from error
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        raise UnsupportedAssertion("not one assert statement")
    test = tree.body[0].test  # the message of an assert (MBPP task 362 has one) does not change pass or fail
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op, left, right = test.ops[0], test.left, test.comparators[0]
        if isinstance(op, ast.Is | ast.IsNot):
            if isinstance(right, ast.Constant) and (right.value is None or isinstance(right.value, bool)):
                return Check("is" if isinstance(op, ast.Is) else "isnot", "value", _unparse(left), right.value)
            raise UnsupportedAssertion("`is` against something other than True, False or None")
        if isinstance(op, ast.Eq | ast.NotEq):
            name = "eq" if isinstance(op, ast.Eq) else "ne"
            right_ok, right_value = _evaluable(right)
            left_ok, left_value = _evaluable(left)
            if right_ok and not left_ok:
                return Check(name, "value", _unparse(left), right_value)
            if left_ok and not right_ok:
                return Check(name, "value", _unparse(right), left_value)
            raise UnsupportedAssertion(
                "both sides are evaluable on the host (nothing to run)"
                if right_ok
                else "no side is a host-evaluable result"
            )
        raise UnsupportedAssertion(f"comparison {type(op).__name__}")
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and _is_simple_call(test.operand):
        return Check("falsy", "truth", _unparse(test.operand), None)
    if _is_simple_call(test):
        return Check("truthy", "truth", _unparse(test), None)
    raise UnsupportedAssertion(f"shape {type(test).__name__}")


def parse_tests(tests: Sequence[str]) -> list[Check]:
    if not tests:
        raise UnsupportedAssertion("the item has no test")
    checks = []
    for number, source in enumerate(tests, 1):
        try:
            checks.append(parse_assertion(source))
        except UnsupportedAssertion as error:
            raise UnsupportedAssertion(f"test {number} ({source.strip()[:80]!r}): {error}") from error
    return checks


def container_expressions(checks: Sequence[Check]) -> list[dict[str, str]]:
    """The only thing about the tests that goes into the container: what to evaluate, and how to report it."""
    return [{"expr": c.expr, "mode": c.mode} for c in checks]


def holds(check: Check, got: Any) -> bool:
    """Does the value the container returned satisfy the assertion? The semantics are those of `assert`."""
    if isinstance(got, Unencodable):
        return False
    if check.op == "eq":
        return bool(got == check.expected)
    if check.op == "ne":
        return bool(got != check.expected)
    if check.op == "is":
        return got is check.expected
    if check.op == "isnot":
        return got is not check.expected
    if check.op == "truthy":
        return bool(got)
    if check.op == "falsy":
        return not got
    raise ValueError(f"unknown op {check.op!r}")

"""Check every number of `paper/draft.md` against `paper/numbers.json`: `python paper/check_numbers.py`.

Not runnable from this repository: it reads the working draft, its number map and the LaTeX sources, which are not
published (the tests run it on a synthetic workspace). `analysis/check_pdf_numbers.py` checks the PDF instead.

What it does.
1. Rebuilds the numbers from the result files (`paper_numbers.collect`) and refuses to go on when `numbers.json`
   differs: run `python paper/paper_numbers.py` first.
2. Extracts every number of the draft: integers, decimals, percents, numbers with a thousands comma (`2,048`),
   `1.3 million` and `1e-5`. Digits glued to letters (`26B`, `A3B`, `Qwen3.5-35B`) belong to a name and are not numbers.
3. Binds each number to a named value by the hand map `paper/number_map.toml`, and checks the value against the printed
   number at the printed precision (round half up on the last printed digit; a printed `%` compares 100 times a
   `_share` value; `1.3 million` compares the value divided by one million; `1e-5` compares the mantissa). A number that
   is not in
   the map is never accepted on a coincidence of value: it is UNCONFIRMED when some value would fit (the candidates are
   listed), UNMATCHED when none fits. Small integers fit many values, so a match by value alone would prove nothing.
4. Writes `paper/number_check.md`: the problems first, then a table of every number with its status, name, value and
   context, then the ignored numbers with their reason, then the words that state a number, listed with their values and
   never judged.

Statuses: MATCH; MISMATCH (the mapped value differs at the printed precision: the table shows the mapped value and the
closest other value of the same family and kind); UNMATCHED (declared in the map as having no source in the result
files, or not in the map and no value fits); UNCONFIRMED (not in the map, some value fits); IGNORED (a rule of the map,
with its reason).

Exit code: 1 on any MISMATCH, UNCONFIRMED, UNMATCHED that is not declared in the map, an error in the map (a context
that is not in the draft or is found twice, an ignore rule that matches nothing, a number bound twice, an unknown name,
and so on), a stale `numbers.json`. A declared UNMATCHED passes unless `--strict` is given.

The map (TOML):
    [[ignore]]   pattern = "<regex, one line>"   reason = "<why these digits are not a result>"
    [[map]]      context = "text with {87} braces around each number"
                 names = ["a.b", {name = "c.d_share", rel = "lt"}, {name = "e.f", also = ["g.h"]}]
    [[map]]      context = "leads in {16} of {20} cells"   none = "<why there is no source>"
    [[word]]     context = "{A quarter} of the pairs"   names = ["pairs.gemma.raw.ge02_share"]
`rel` is eq (default, rounding), lt, le, gt or ge: for "under 1%" the number is a bound, and the value must be below it.
`also` lists more names that the same printed number must fit ("0.002 on Qwen and Gemma").

Choices the protocol does not fix: the match rule above (round half up at the printed precision), the statuses, and the
rule that a number outside the map is never accepted.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tomllib
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import paper_numbers as pn

HERE = Path(__file__).resolve().parent
RELATIONS = ("eq", "lt", "le", "gt", "ge")
TOKEN = re.compile(
    r"""
    (?<![\w.,])
    (?P<num>\d+(?:\.\d+)?e-?\d+|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)
    (?P<pct>%)?
    (?P<scale>[ ]million)?
    (?!\w)
    """,
    re.VERBOSE,
)
BRACE = re.compile(r"\{([^{}]*)\}")


class CheckError(Exception):
    """The map or the draft cannot be checked as written."""


@dataclass(frozen=True)
class Token:
    line: int
    start: int
    end: int
    text: str
    value: float
    decimals: int
    percent: bool
    mantissa: Decimal = field(compare=False, default=Decimal(0))
    exp10: int = field(compare=False, default=0)
    scale: int = field(compare=False, default=1)


@dataclass
class Row:
    line: int
    printed: str
    status: str
    name: str
    value: float | None
    note: str
    context: str
    declared: bool = False
    start: int = 0


@dataclass
class Word:
    phrase: str
    names: list[str]
    values: list[float]
    line: int


@dataclass
class Report:
    rows: list[Row]
    words: list[Word]
    total_names: int = 0

    def count(self, status: str) -> int:
        return sum(1 for r in self.rows if r.status == status)

    def exit_code(self, strict: bool = False) -> int:
        for r in self.rows:
            if r.status in ("MISMATCH", "UNCONFIRMED"):
                return 1
            if r.status == "UNMATCHED" and (strict or not r.declared):
                return 1
        return 0

    def markdown(self) -> str:
        return render(self)


# ---- extraction ------------------------------------------------------------------------------------------------


def extract(text: str) -> list[Token]:
    tokens: list[Token] = []
    for number, line in enumerate(text.splitlines(), start=1):
        for m in TOKEN.finditer(line):
            raw = m.group("num")
            clean = raw.replace(",", "")
            exp10 = 0
            mantissa_text = clean
            if "e" in clean:
                mantissa_text, exp_text = clean.split("e")
                exp10 = int(exp_text)
            decimals = len(mantissa_text.split(".")[1]) if "." in mantissa_text else 0
            scale = 1_000_000 if m.group("scale") else 1
            value = float(Decimal(mantissa_text) * Decimal(10) ** exp10 * scale)
            tokens.append(
                Token(
                    number,
                    m.start(),
                    m.end(),
                    m.group(0),
                    value,
                    decimals,
                    bool(m.group("pct")),
                    Decimal(mantissa_text),
                    exp10,
                    scale,
                )
            )
    return tokens


# ---- the map ---------------------------------------------------------------------------------------------------


@dataclass
class MapData:
    maps: list[dict[str, Any]]
    ignores: list[dict[str, Any]]
    words: list[dict[str, Any]]


def parse_map(text: str) -> MapData:
    try:
        data = tomllib.loads(text) if text.strip() else {}
    except tomllib.TOMLDecodeError as exc:
        raise CheckError(f"the map is not valid TOML ({exc})") from exc
    for key in data:
        if key not in ("map", "ignore", "word"):
            raise CheckError(f"unknown table {key!r} in the map (expected map, ignore or word)")
    allowed = {"map": {"context", "names", "none"}, "ignore": {"pattern", "reason"}, "word": {"context", "names"}}
    for table, keys in allowed.items():
        for entry in data.get(table, []):
            for key in entry:
                if key not in keys:
                    raise CheckError(f"unknown key {key!r} in [[{table}]] entry {entry}")
    for entry in data.get("ignore", []):
        if "pattern" not in entry or not entry.get("reason"):
            raise CheckError(f"[[ignore]] entry {entry}: it needs a pattern and a reason")
    for entry in data.get("map", []):
        if "context" not in entry or ("names" in entry) == ("none" in entry):
            raise CheckError(f"[[map]] entry {entry}: it needs a context and either names or none, not both")
    for entry in data.get("word", []):
        if "context" not in entry or "names" not in entry:
            raise CheckError(f"[[word]] entry {entry}: it needs a context and names")
    return MapData(data.get("map", []), data.get("ignore", []), data.get("word", []))


def _normalize_names(entry: dict[str, Any]) -> list[tuple[list[str], str]]:
    """Each item of `names` is a name, or a table {name, rel, also}: `also` lists more names for the same printed
    number."""
    out: list[tuple[list[str], str]] = []
    for item in entry["names"]:
        if isinstance(item, str):
            out.append(([item], "eq"))
            continue
        extra = set(item) - {"name", "rel", "also"}
        if extra or "name" not in item:
            raise CheckError(
                f"context {entry['context']!r}: a name entry takes name, rel and also, found {sorted(item)}"
            )
        rel = item.get("rel", "eq")
        if rel not in RELATIONS:
            raise CheckError(f"context {entry['context']!r}: rel {rel!r} is not one of {', '.join(RELATIONS)}")
        out.append(([item["name"], *item.get("also", [])], rel))
    return out


def _locate(context: str, lines: list[str], kind: str) -> tuple[int, int, list[tuple[int, int, str]]]:
    """Find the context in the draft once: (line number, column of the context, [(start, end, text) of each brace])."""
    plain, spans, cursor = "", [], 0
    for m in BRACE.finditer(context):
        plain += context[cursor : m.start()]
        spans.append((len(plain), len(plain) + len(m.group(1)), m.group(1)))
        plain += m.group(1)
        cursor = m.end()
    plain += context[cursor:]
    if not spans:
        raise CheckError(f"{kind}context {context!r}: it has no {{number}} brace")
    hits = [(n, i) for n, line in enumerate(lines, start=1) for i in _all_positions(line, plain)]
    if not hits:
        raise CheckError(f"{kind}context {context!r}: not found in the draft")
    if len(hits) > 1:
        raise CheckError(f"{kind}context {context!r}: found {len(hits)} times in the draft")
    return hits[0][0], hits[0][1], spans


def _all_positions(line: str, needle: str) -> list[int]:
    out, i = [], line.find(needle)
    while i != -1:
        out.append(i)
        i = line.find(needle, i + 1)
    return out


# ---- matching --------------------------------------------------------------------------------------------------


def _printed_value(token: Token, value: float) -> Decimal:
    """The named value in the unit the draft prints it in, at the scale of the printed mantissa."""
    cand = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    if token.percent:
        cand *= 100
    return cand / (Decimal(10) ** token.exp10 * token.scale)


def _fits(token: Token, value: float, rel: str) -> bool:
    cand = _printed_value(token, value)
    if rel == "eq":
        return cand.quantize(Decimal(1).scaleb(-token.decimals), rounding=ROUND_HALF_UP) == token.mantissa
    got, want = float(cand), float(token.mantissa)
    close = math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12)
    return {
        "lt": got < want and not close,
        "le": got < want or close,
        "gt": got > want and not close,
        "ge": got > want or close,
    }[rel]


def _unit_ok(token: Token, name: str) -> str | None:
    is_share = name.endswith("_share")
    if token.percent and not is_share:
        return f"the draft prints a percent but {name} is not a share (a name ending in _share)"
    if not token.percent and is_share:
        return f"{name} is a share (a fraction) but the draft prints no percent"
    return None


def _kind(name: str) -> str:
    """The kind of a value: the last word of its name (`..._points`, `..._correct`, `members`)."""
    return name.split(".")[-1].split("_")[-1]


def _closest(token: Token, numbers: dict[str, float], name: str) -> str:
    """The value nearest to the printed number among the other names of the same family, of the same kind when any."""
    family = name.split(".")[0]
    pool = [
        (k, v) for k, v in numbers.items() if k != name and k.split(".")[0] == family and _unit_ok(token, k) is None
    ]
    same_kind = [(k, v) for k, v in pool if _kind(k) == _kind(name)]
    pool = same_kind or pool
    if not pool:
        return "no other value in the family"
    k, v = min(pool, key=lambda kv: (abs(float(_printed_value(token, kv[1])) - float(token.mantissa)), kv[0]))
    return f"closest other value: {k} = {_fmt(v)}"


def _fmt(value: float) -> str:
    return str(value) if isinstance(value, int) else f"{value:.6g}"


def _context(line: str, token: Token, width: int = 34) -> str:
    left, right = line[max(0, token.start - width) : token.start], line[token.end : token.end + width]
    return f"{left}**{token.text}**{right}".replace("|", "\\|")


def check(draft: str, mapping: MapData, numbers: dict[str, float]) -> Report:
    lines = draft.splitlines()
    tokens = extract(draft)
    by_start = {(t.line, t.start): t for t in tokens}

    # ignore rules
    ignored: dict[tuple[int, int], str] = {}
    for rule in mapping.ignores:
        regex = re.compile(rule["pattern"])
        used = False
        for n, line in enumerate(lines, start=1):
            for m in regex.finditer(line):
                used = True
                for t in tokens:
                    if t.line == n and t.start >= m.start() and t.end <= m.end():
                        ignored[(n, t.start)] = rule["reason"]
        if not used:
            raise CheckError(f"ignore rule {rule['pattern']!r}: matches nothing in the draft")

    # map entries
    bound: dict[tuple[int, int], tuple[list[str], str] | str] = {}  # token -> (names, rel) or the "none" reason
    for entry in mapping.maps:
        n, col, spans = _locate(entry["context"], lines, "")
        entries: list[tuple[list[str], str] | str]
        if "none" in entry:
            entries = [entry["none"]] * len(spans)
        else:
            names = _normalize_names(entry)
            if len(names) != len(spans):
                raise CheckError(f"context {entry['context']!r}: {len(spans)} numbers in braces but {len(names)} names")
            for group, _rel in names:
                for name in group:
                    if name not in numbers:
                        raise CheckError(f"context {entry['context']!r}: {name} is not in numbers.json")
            entries = list(names)
        for (start, _end, text), what in zip(spans, entries, strict=True):
            token = by_start.get((n, col + start))
            if token is None or token.text != text:
                raise CheckError(f"context {entry['context']!r}: {{{text}}} is not a number token of the draft")
            key = (n, token.start)
            if key in ignored:
                raise CheckError(f"context {entry['context']!r}: {text} is ignored and mapped")
            if key in bound:
                raise CheckError(f"context {entry['context']!r}: {text} is mapped twice")
            bound[key] = what

    rows: list[Row] = []

    def add(t: Token, status: str, name: str, value: float | None, note: str, ctx: str, declared: bool = False) -> None:
        rows.append(Row(t.line, t.text, status, name, value, note, ctx, declared, t.start))

    for t in tokens:
        key = (t.line, t.start)
        line = lines[t.line - 1]
        ctx = _context(line, t)
        if key in ignored:
            add(t, "IGNORED", "", None, ignored[key], ctx)
        elif key in bound:
            what = bound[key]
            if isinstance(what, str):
                add(t, "UNMATCHED", "", None, what, ctx, declared=True)
                continue
            group, rel = what
            problems = [f"{nm}: {p}" for nm in group if (p := _unit_ok(t, nm))]
            failing = [nm for nm in group if not _fits(t, numbers[nm], rel)]
            label = ", ".join(group)
            if not problems and not failing:
                shown = _printed_value(t, numbers[group[0]]).quantize(
                    Decimal(1).scaleb(-t.decimals), rounding=ROUND_HALF_UP
                )
                tail = f" ({rel} bound)" if rel != "eq" else f" (prints as {shown})"
                values = ", ".join(f"{nm} = {_fmt(numbers[nm])}" for nm in group)
                add(t, "MATCH", label, numbers[group[0]], f"{values}{tail}", ctx)
            else:
                reason = "; ".join(problems) or "; ".join(
                    f"{nm} = {_fmt(numbers[nm])} does not fit {t.text}" for nm in failing
                )
                add(t, "MISMATCH", label, numbers[group[0]], f"{reason}; {_closest(t, numbers, group[0])}", ctx)
        else:
            fits = sorted(k for k, v in numbers.items() if _unit_ok(t, k) is None and _fits(t, v, "eq"))
            if fits:
                add(t, "UNCONFIRMED", "", None, "not in the map; values that fit: " + ", ".join(fits[:6]), ctx)
            else:
                add(t, "UNMATCHED", "", None, "not in the map; no value fits", ctx)

    words: list[Word] = []
    for entry in mapping.words:
        n, _col, spans = _locate(entry["context"], lines, "word ")
        names = [name for group, _ in _normalize_names(entry) for name in group]
        for name in names:
            if name not in numbers:
                raise CheckError(f"word context {entry['context']!r}: {name} is not in numbers.json")
        words.append(Word(spans[0][2], names, [numbers[name] for name in names], n))
    return Report(rows, words, len(numbers))


# ---- report ----------------------------------------------------------------------------------------------------


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(rows: list[Row], columns: tuple[str, ...]) -> list[str]:
    head = "| " + " | ".join(columns) + " |"
    out = [head, "|" + "---|" * len(columns)]
    for r in rows:
        cells = {
            "line": r.line, "printed": r.printed, "status": r.status, "name": r.name or "-",
            "value": "-" if r.value is None else _fmt(r.value), "note": r.note, "context": r.context,
        }  # fmt: skip
        out.append("| " + " | ".join(_cell(cells[c]) if c != "context" else cells[c] for c in columns) + " |")
    return out


def render(report: Report) -> str:
    rows = sorted(report.rows, key=lambda r: (r.line, r.start))
    counts = {s: report.count(s) for s in ("MATCH", "MISMATCH", "UNMATCHED", "UNCONFIRMED", "IGNORED")}
    out = [
        "# Number check",
        "",
        f"{len(rows)} numbers in the draft: {counts['MATCH']} MATCH, {counts['MISMATCH']} MISMATCH, "
        f"{counts['UNMATCHED']} UNMATCHED, {counts['UNCONFIRMED']} UNCONFIRMED, {counts['IGNORED']} IGNORED. "
        f"{report.total_names} named values in numbers.json. Written by `paper/check_numbers.py`; do not edit.",
        "",
        "## Problems",
        "",
    ]
    problems = False
    for status, title in (
        ("MISMATCH", "MISMATCH: the mapped value differs from the printed number"),
        ("UNCONFIRMED", "UNCONFIRMED: not in the map, some value would fit"),
        ("UNMATCHED", "UNMATCHED: no source in the result files, or not in the map"),
    ):
        part = [r for r in rows if r.status == status]
        if part:
            problems = True
            out += [
                f"### {title} ({len(part)})",
                "",
                *_table(part, ("line", "printed", "name", "value", "note", "context")),
                "",
            ]
    if not problems:
        out += ["None.", ""]
    out += [
        "## Every number of the draft",
        "",
        *_table(rows, ("line", "printed", "status", "name", "value", "context")),
        "",
    ]
    ignored = [r for r in rows if r.status == "IGNORED"]
    out += ["## Ignored numbers", ""]
    out += _table(ignored, ("line", "printed", "note", "context")) if ignored else ["None."]
    out += ["", "## Words that state a number (values shown, not judged)", ""]
    if report.words:
        out += ["| line | phrase | names | values |", "|---|---|---|---|"]
        for w in sorted(report.words, key=lambda w: (w.line, w.phrase)):
            out.append(
                f"| {w.line} | {_cell(w.phrase)} | {_cell(', '.join(w.names))} | "
                f"{_cell(', '.join(_fmt(v) for v in w.values))} |"
            )
    else:
        out.append("None.")
    return "\n".join(out) + "\n"


# ---- command line ----------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check every number of the draft against numbers.json.")
    parser.add_argument("--root", type=Path, default=pn.DATA, help="result files, to rebuild the numbers")
    parser.add_argument("--draft", type=Path, default=HERE / "draft.md")
    parser.add_argument("--map", type=Path, default=HERE / "number_map.toml")
    parser.add_argument("--numbers", type=Path, default=HERE / "numbers.json")
    parser.add_argument("--out", type=Path, default=HERE / "number_check.md")
    parser.add_argument("--strict", action="store_true", help="also fail on a number declared UNMATCHED in the map")
    args = parser.parse_args(argv)
    try:
        if not args.numbers.is_file():
            raise CheckError(f"{args.numbers}: file not found; run paper/paper_numbers.py")
        stored = json.loads(args.numbers.read_text())
        fresh = pn.collect(args.root)
        stale = sorted(k for k in set(stored) | set(fresh) if stored.get(k) != fresh.get(k))
        if stale:
            raise CheckError(
                f"{args.numbers} is stale ({len(stale)} values differ, first: {stale[0]}); run paper/paper_numbers.py"
            )
        for path in (args.draft, args.map):
            if not path.is_file():
                raise CheckError(f"{path}: file not found")
        report = check(args.draft.read_text(), parse_map(args.map.read_text()), stored)
    except (CheckError, pn.NumbersError) as exc:
        print(f"check_numbers: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(report.markdown())
    code = report.exit_code(args.strict)
    counts = {s: report.count(s) for s in ("MATCH", "MISMATCH", "UNMATCHED", "UNCONFIRMED", "IGNORED")}
    print(f"check_numbers: {counts}; report in {args.out}", file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

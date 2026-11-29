"""Check the numbers of the LaTeX version against the draft: `python paper/check_tex_numbers.py`.

Not runnable from this repository: it reads the working draft, its number map and the LaTeX sources, which are not
published (the tests run it on a synthetic workspace). `analysis/check_pdf_numbers.py` checks the PDF instead.

Two directions, both on numbers extracted by the rules of `paper/check_numbers.py` (integers, decimals, percents,
`2,048`, `1.3 million`, `1e-5`; digits glued to letters belong to a name):
1. Every number in the prose of `paper/tex/*.tex` (commands, labels, references, citations, URLs, the preamble and the
   bibliography skipped) occurs in `paper/draft.md`, `paper/tables.md`, `paper/related_work.md` (the text of section 9),
   or fits a value of `paper/numbers.json` at the printed precision (a percent prints 100 times a share). The
   generated files `paper/tex/gen/*.tex` are checked the same way, with the files they were read from added as sources
   (`paper/tex/gen/sources.json`: `PROTOCOL.md`, parity and recheck files, model and data cards).
2. Every number of `paper/draft.md` that `paper/number_map.toml` does not ignore (header, section numbers,
   `Step N`, list markers, model names) occurs in the prose or the generated tables of the LaTeX version.
Exit code 1 on any difference. The report is `paper/tex/number_check.md`.

Choices the protocol does not fix: a number is the same when its value is the same (a percent sign is not compared); the
year of the cover date (2026) is accepted as a design fact; a number is checked by presence, not by count, and the
counts of the draft against the LaTeX version are listed as information.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import check_numbers as cn

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TEX = HERE / "tex"
PROSE_FILES = ("paper.tex", "abstract.tex", "appendix.tex", "related.tex")
DESIGN_FACTS = {
    2026.0: "the year of the cover date",
    720000.0: "terms of the float32 sum behind the accumulation limit, stated by the author (appendix B)",
}

# commands whose braced arguments are not text
SKIP_COMMANDS = (
    "cref|Cref|ref|label|citep|citet|cite|url|input|includegraphics|bibliography|bibliographystyle|hypersetup|"
    "setlength|vspace|needspace|usepackage|crefalias|IfFileExists|figorbox|newcommand|renewcommand|pdftitle|"
    "pdfauthor|hspace|addtolength|setcounter|setlist"
)
SKIP_COMMAND = re.compile(rf"\\(?:{SKIP_COMMANDS})\*?")
ENV_WITH_ARGS = re.compile(r"\\begin\{(?:tabular|longtable|minipage|tabular\*)\}")


@dataclass(frozen=True)
class Found:
    file: str
    line: int
    printed: str
    context: str


def _skip_group(text: str, i: int) -> int:
    """Index after the balanced `{...}` group that starts at `i`, or `i` when there is none."""
    if i >= len(text) or text[i] != "{":
        return i
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(text)


def _skip_options(text: str, i: int) -> int:
    if i < len(text) and text[i] == "[":
        j = text.find("]", i)
        return j + 1 if j != -1 else i
    return i


def _blank(text: str, start: int, end: int) -> str:
    """Replace [start, end) by spaces, keeping the line structure."""
    return text[:start] + "".join(c if c == "\n" else " " for c in text[start:end]) + text[end:]


def strip_tex(text: str, *, body_only: bool = True) -> str:
    """The prose of a TeX source, with the same line numbers: comments, preamble and non-text commands blanked."""
    text = re.sub(r"(?<!\\)%[^\n]*", "", text)
    if body_only and "\\begin{document}" in text:
        cut = text.index("\\begin{document}")
        text = _blank(text, 0, cut)
    for pattern in (SKIP_COMMAND, ENV_WITH_ARGS):
        while True:
            m = pattern.search(text)
            if not m:
                break
            i = _skip_options(text, m.end())
            while True:
                j = _skip_group(text, i)
                if j == i:
                    break
                i = _skip_options(text, j) if pattern is SKIP_COMMAND else j
                if pattern is ENV_WITH_ARGS:
                    break
            text = _blank(text, m.start(), i)
    text = re.sub(r"\\(?:begin|end)\{[^}]*\}(\[[^\]]*\])?", " ", text)
    text = text.replace("\\%", "%").replace("\\&", "&").replace("\\$", " ").replace("\\#", " ").replace("\\_", " ")
    text = re.sub(r"\$[^$\n]*\$", " ", text)
    text = re.sub(r"\\[A-Za-z]+\*?", " ", text)
    text = re.sub(r"\\[,;:!@ ]", " ", text)
    text = text.replace("\\\\", "\n").replace("~", " ").replace("{", " ").replace("}", " ")
    return text


def tokens_of(text: str) -> list[cn.Token]:
    return cn.extract(text)


def context(line: str, token: cn.Token, width: int = 40) -> str:
    return line[max(0, token.start - width) : token.end + width].strip()


# ---- sources ---------------------------------------------------------------------------------------------------


def number_values(numbers: dict[str, float]) -> list[float]:
    return sorted(set(numbers.values()))


def fits_numbers(token: cn.Token, values: Iterable[float]) -> bool:
    return any(cn._fits(token, v, "eq") for v in values)


def source_values(texts: Iterable[str]) -> set[float]:
    out: set[float] = set()
    for text in texts:
        out.update(t.value for t in cn.extract(text))
    return out


def draft_ignored(draft: str, map_text: str) -> set[tuple[int, int]]:
    """(line, start) of the draft tokens that a rule of the number map ignores."""
    mapping = cn.parse_map(map_text)
    lines = draft.splitlines()
    tokens = cn.extract(draft)
    ignored: set[tuple[int, int]] = set()
    for rule in mapping.ignores:
        regex = re.compile(rule["pattern"])
        for n, line in enumerate(lines, start=1):
            for m in regex.finditer(line):
                for t in tokens:
                    if t.line == n and t.start >= m.start() and t.end <= m.end():
                        ignored.add((n, t.start))
    return ignored


# ---- the check -------------------------------------------------------------------------------------------------


@dataclass
class Result:
    unknown: list[Found]
    missing: list[Found]
    tex_count: int
    draft_count: int
    ignored: int
    generated_count: int
    count_notes: list[str]

    @property
    def ok(self) -> bool:
        return not self.unknown and not self.missing


def check(
    tex_files: dict[str, str],
    generated_files: dict[str, str],
    draft: str,
    map_text: str,
    source_texts: list[str],
    extra_texts: list[str],
    numbers: dict[str, float],
) -> Result:
    base = source_values([draft, *source_texts])
    extended = base | source_values(extra_texts)
    values = number_values(numbers)
    unknown: list[Found] = []
    tex_tokens: list[cn.Token] = []
    tex_value_counts: Counter[float] = Counter()
    count = 0
    for kind, files in (("prose", tex_files), ("generated", generated_files)):
        known = base if kind == "prose" else extended
        for name, raw in files.items():
            prose = strip_tex(raw, body_only=kind == "prose")
            lines = prose.splitlines()
            for t in tokens_of(prose):
                count += 1
                tex_tokens.append(t)
                tex_value_counts[t.value] += 1
                if t.value in known or t.value in DESIGN_FACTS or fits_numbers(t, values):
                    continue
                unknown.append(Found(name, t.line, t.text, context(lines[t.line - 1], t)))
    draft_tokens = cn.extract(draft)
    ignored = draft_ignored(draft, map_text)
    tex_values = set(tex_value_counts)
    missing: list[Found] = []
    lines = draft.splitlines()
    kept = 0
    draft_value_counts: Counter[float] = Counter()
    for t in draft_tokens:
        if (t.line, t.start) in ignored:
            continue
        kept += 1
        draft_value_counts[t.value] += 1
        if t.value not in tex_values:
            missing.append(Found("draft.md", t.line, t.text, context(lines[t.line - 1], t)))
    notes = [
        f"{v:g}: {draft_value_counts[v]} in the draft, {tex_value_counts.get(v, 0)} in the LaTeX version"
        for v in sorted(draft_value_counts)
        if tex_value_counts.get(v, 0) < draft_value_counts[v]
    ]
    return Result(unknown, missing, len(tex_tokens), kept, len(ignored), count, notes)


def render(result: Result) -> str:
    out = [
        "# Number check of the LaTeX version",
        "",
        f"{result.tex_count} numbers in the LaTeX version (prose and generated tables): {len(result.unknown)} not found in "  # noqa: E501
        f"the draft, the tables, the related work, the result files or the sources of the generated tables. "
        f"{result.draft_count} numbers of the draft (after {result.ignored} ignored by the number map): "
        f"{len(result.missing)} not found in the LaTeX version. Written by `paper/check_tex_numbers.py`; do not edit.",
        "",
        "## In the LaTeX version, not in any source",
        "",
    ]
    out += [f'- {f.file}:{f.line}: `{f.printed}` in "{f.context}"' for f in result.unknown] or ["None."]
    out += ["", "## In the draft, not in the LaTeX version", ""]
    out += [f'- draft.md:{f.line}: `{f.printed}` in "{f.context}"' for f in result.missing] or ["None."]
    out += ["", "## Information: numbers that occur less often in the LaTeX version than in the draft", ""]
    out += [f"- {n}" for n in result.count_notes] or ["None."]
    return "\n".join(out) + "\n"


def _read(path: Path) -> str:
    return path.read_text() if path.is_file() else ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the numbers of paper/tex with those of the draft.")
    parser.add_argument("--tex", type=Path, default=TEX)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    tex_dir: Path = args.tex
    gen = tex_dir / "gen"
    tex_files = {n: _read(tex_dir / n) for n in PROSE_FILES}
    for name, text in tex_files.items():
        if not text:
            print(f"check_tex_numbers: {tex_dir / name}: not found", file=sys.stderr)
            return 1
    generated = {p.name: p.read_text() for p in sorted(gen.glob("*.tex"))}
    extra: list[str] = [_read(REPO / "PROTOCOL.md")]
    sources_file = gen / "sources.json"
    if sources_file.is_file():
        for rel in json.loads(sources_file.read_text()):
            p = Path(rel) if Path(rel).is_absolute() else REPO / rel
            if p.is_dir():
                extra += [_read(q / "README.md") for q in p.glob("snapshots/*")]
            elif p.is_file():
                extra.append(p.read_text())
    numbers = json.loads((HERE / "numbers.json").read_text())
    result = check(
        tex_files,
        generated,
        (HERE / "draft.md").read_text(),
        (HERE / "number_map.toml").read_text(),
        [(HERE / "tables.md").read_text(), (HERE / "related_work.md").read_text()],
        extra,
        numbers,
    )
    out = args.out or (tex_dir / "number_check.md")
    out.write_text(render(result))
    print(
        f"check_tex_numbers: {len(result.unknown)} not in a source, {len(result.missing)} of the draft missing; "
        f"report in {out}"
    )
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())

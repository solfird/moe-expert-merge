"""Check every number printed in the report against the files of this repository.

Run `python analysis/check_pdf_numbers.py`.

`check_numbers.py` and `check_tex_numbers.py` compare the text with the draft and the LaTeX sources, which are not
published. This script reads the text of the PDF instead (`pdftotext`) and extracts numbers by the rules of
`check_numbers.py` (integers, decimals, percents, `2,048`, `1.3 million`, `1e-5`; digits glued to letters belong to a
name). A number is found when its value is a value of `results/numbers.json` at the printed precision (a percent prints
100 times a share), or occurs in `PROTOCOL.md`, `CHECKS.md`, `results/tables.md` or `results/tables/*.tex`.

The related work (section 9) and the references quote numbers from other papers, and their years and page numbers. Those
numbers are listed with their line and are not an error. Every other number must be found: a number that is not found
sets exit code 1.

Writes `results/pdf_number_check.md`. Needs `pdftotext` (poppler).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import check_numbers as cn
import check_tex_numbers as ct

REPO = Path(__file__).resolve().parent.parent
RELATED = re.compile(r"^9\s+Related work\s*$", re.M)
APPENDIX = re.compile(r"^A\s+Checks\s*$", re.M)


class PdfCheckError(Exception):
    """The PDF cannot be read or its sections cannot be found."""


@dataclass(frozen=True)
class Found:
    line: int
    printed: str
    context: str


@dataclass
class Result:
    total: int
    unknown: list[Found]  # not found, outside the related work: an error
    quoted: list[Found]  # not found, inside the related work and the references: numbers of other papers

    @property
    def ok(self) -> bool:
        return not self.unknown


def pdf_text(pdf: Path) -> str:
    try:
        done = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise PdfCheckError(f"{pdf}: pdftotext failed ({error})") from error
    return done.stdout


def related_span(lines: list[str]) -> tuple[int, int]:
    """First and last line (1-based, inclusive) of the related work and the references: the heading of section 9
    after the table of contents, up to the heading of appendix A after the table of contents."""
    text = "\n".join(lines)
    starts = [text.count("\n", 0, m.start()) + 1 for m in RELATED.finditer(text)]
    ends = [text.count("\n", 0, m.start()) + 1 for m in APPENDIX.finditer(text)]
    if len(starts) < 2 or len(ends) < 2:
        raise PdfCheckError("the headings of section 9 and of appendix A were not found after the contents")
    return starts[1], ends[1] - 1


def check(text: str, numbers: dict[str, float], sources: list[str]) -> Result:
    lines = text.splitlines()
    first, last = related_span(lines)
    known = ct.source_values(sources)
    values = ct.number_values(numbers)
    unknown: list[Found] = []
    quoted: list[Found] = []
    tokens = cn.extract(text)
    for t in tokens:
        if t.value in known or t.value in ct.DESIGN_FACTS or ct.fits_numbers(t, values):
            continue
        found = Found(t.line, t.text, ct.context(lines[t.line - 1], t))
        (quoted if first <= t.line <= last else unknown).append(found)
    return Result(len(tokens), unknown, quoted)


def render(result: Result) -> str:
    out = [
        "# Number check of the PDF",
        "",
        f"{result.total} numbers in the text of the PDF. {len(result.unknown)} not found in the result files, the "
        f"protocol or the tables outside the related work; {len(result.quoted)} in the related work and the references "
        "that quote other papers (listed, not checked). Written by `analysis/check_pdf_numbers.py`; do not edit.",
        "",
        "## Not found",
        "",
    ]
    out += [f'- line {f.line}: `{f.printed}` in "{f.context}"' for f in result.unknown] or ["None."]
    out += ["", "## Quoted from other papers (related work and references)", ""]
    out += [f'- line {f.line}: `{f.printed}` in "{f.context}"' for f in result.quoted] or ["None."]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the numbers of the PDF against the files of this repository.")
    parser.add_argument("--pdf", type=Path, default=REPO / "moe-expert-merge.pdf")
    parser.add_argument("--numbers", type=Path, default=REPO / "results" / "numbers.json")
    parser.add_argument("--out", type=Path, default=REPO / "results" / "pdf_number_check.md")
    args = parser.parse_args(argv)
    try:
        numbers = json.loads(args.numbers.read_text())
        paths = [REPO / "PROTOCOL.md", REPO / "CHECKS.md", REPO / "results" / "tables.md"]
        paths += sorted((REPO / "results" / "tables").glob("*.tex"))
        result = check(pdf_text(args.pdf), numbers, [p.read_text() for p in paths])
    except (OSError, PdfCheckError) as error:
        print(f"check_pdf_numbers: {error}", file=sys.stderr)
        return 2
    args.out.write_text(render(result))
    print(
        f"check_pdf_numbers: {result.total} numbers, {len(result.unknown)} not found, "
        f"{len(result.quoted)} quoted from other papers; report in {args.out}"
    )
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

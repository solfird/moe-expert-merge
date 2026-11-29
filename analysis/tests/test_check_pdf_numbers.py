import check_pdf_numbers as cp
import pytest

SECTION = "section 9"  # the heading number of the related work, a number like any other
CONTENTS = "Contents\n\n9\n\nRelated work\n\nA\n\nChecks\n\n"


def document(body: str, related: str = "") -> str:
    return f"{CONTENTS}{body}\n\n9\n\nRelated work\n\n{related}\n\nA\n\nChecks\n\n"


def test_a_number_found_in_a_source_or_in_numbers_json_passes() -> None:
    result = cp.check(document("The design has 250 items and 12.5% fail."), {"x.share": 0.125}, ["250 items", SECTION])
    assert result.ok and result.total == 4


def test_a_number_that_is_nowhere_stops_the_check() -> None:
    result = cp.check(document("The design has 251 items."), {}, ["250 items", SECTION])
    assert [f.printed for f in result.unknown] == ["251"]
    assert not result.ok


def test_numbers_of_other_papers_in_the_related_work_are_listed_not_failed() -> None:
    result = cp.check(document("Nothing here.", related="REAP scores 72.13 on code."), {}, [SECTION])
    assert [f.printed for f in result.quoted] == ["72.13"]
    assert result.ok


def test_missing_headings_are_an_error() -> None:
    with pytest.raises(cp.PdfCheckError):
        cp.check("no headings 12", {}, [])

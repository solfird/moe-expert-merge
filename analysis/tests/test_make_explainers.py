"""Tests of make_explainers.py: files exist, same bytes twice, no stamp, refusal without the palette file."""

import hashlib
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

import make_explainers as me

NAMES = ("explain_overview", "explain_build", "explain_align", "explain_token")


def matplotlib_rgb(color: str) -> tuple[float, float, float]:
    from matplotlib.colors import to_rgb

    return to_rgb(color)


def digests(out: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}


def test_main_writes_the_four_figures_in_both_formats(tmp_path: Path) -> None:
    assert me.main(["--out", str(tmp_path)]) == 0
    for name in NAMES:
        for ext in ("pdf", "png"):
            assert (tmp_path / f"{name}.{ext}").stat().st_size > 1000


def test_two_runs_give_identical_bytes(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    assert me.main(["--out", str(a)]) == 0
    assert me.main(["--out", str(b)]) == 0
    assert digests(a) == digests(b)
    assert len(digests(a)) == 8


def test_files_carry_no_date_and_no_software_stamp(tmp_path: Path) -> None:
    assert me.main(["--out", str(tmp_path)]) == 0
    for name in NAMES:
        pdf, png = (tmp_path / f"{name}.pdf").read_bytes(), (tmp_path / f"{name}.png").read_bytes()
        assert b"/CreationDate" not in pdf and b"/Producer" not in pdf and b"/Creator" not in pdf
        assert b"Software" not in png


def test_main_refuses_a_missing_palette_file_and_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "figures"
    assert me.main(["--palette", str(tmp_path / "none.py"), "--out", str(out)]) == 1
    assert not out.exists()


def test_main_refuses_a_palette_file_without_the_colors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("BLUE = '#000000'\n")
    assert me.main(["--palette", str(bad), "--out", str(tmp_path / "figures")]) == 1


def test_figures_are_one_column_wide_and_have_no_title() -> None:
    pal = me.load_palette(me.PALETTE_FILE)
    for build in (me.fig_build, me.fig_align, me.fig_token):
        fig = build(pal)
        assert fig.get_size_inches()[0] == pytest.approx(0.085 / 0.0254, abs=0.02)
        assert fig._suptitle is None  # type: ignore[attr-defined]
        assert all(not ax.get_title() for ax in fig.axes)


def test_overview_is_text_width_has_no_title_and_names_the_three_treatments() -> None:
    pal = me.load_palette(me.PALETTE_FILE)
    fig = me.fig_overview(pal)
    assert fig.get_size_inches()[0] == pytest.approx(me.WIDE, abs=0.01)
    assert pytest.approx(6.5) == me.WIDE
    assert fig._suptitle is None  # type: ignore[attr-defined]
    assert all(not ax.get_title() for ax in fig.axes)
    words = " ".join(text.get_text() for text in fig.axes[0].texts)
    for name in ("Pruning", "Merging", "Soup"):
        assert name in words


def test_overview_keeps_eight_experts_in_pruning_and_in_the_soup() -> None:
    pal = me.load_palette(me.PALETTE_FILE)
    ax = me.fig_overview(pal).axes[0]
    kept = [p for p in ax.patches if p.get_facecolor()[:3] == matplotlib_rgb(pal.BLUE)]
    # before row of pruning and soup: 8 kept each; after row: 8 kept in each; one legend swatch
    assert len(kept) == 8 + 8 + 8 + 8 + 1


def test_no_text_uses_an_em_dash_or_an_ellipsis() -> None:
    pal = me.load_palette(me.PALETTE_FILE)
    for build in (me.fig_overview, me.fig_build, me.fig_align, me.fig_token):
        for text in build(pal).axes[0].texts:
            assert "—" not in text.get_text() and "…" not in text.get_text()
            assert text.get_fontsize() >= 5.4

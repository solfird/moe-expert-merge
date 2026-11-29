"""Tests of make_figures.py: the data of each panel, the palette, the refusal of a missing number, same bytes twice."""

from pathlib import Path

import pytest
import tree

pytest.importorskip("matplotlib")

import matplotlib

matplotlib.use("Agg")

import make_figures as mf
import paper_numbers as pn


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, float], dict]:
    root = tmp_path_factory.mktemp("repo")
    tree.build_tree(root)
    return pn.collect(root), pn.pair_distributions(root)


def bar_heights(ax: object) -> list[float]:
    return [p.get_height() for p in ax.patches]  # type: ignore[attr-defined]


# ---- palette and style -----------------------------------------------------------------------------------------


def test_palette_is_the_one_of_the_house_style() -> None:
    assert (mf.BLUE, mf.ORANGE, mf.AQUA, mf.YELLOW) == ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
    assert (mf.MUTED, mf.GRID, mf.GREY) == ("#52514e", "#d9d8d4", "#8d8c87")


def test_style_uses_the_stix_font() -> None:
    mf.set_style()
    assert matplotlib.rcParams["font.family"] == ["STIXGeneral"]
    assert matplotlib.rcParams["pdf.fonttype"] == 42


# ---- teaser ----------------------------------------------------------------------------------------------------


def test_teaser_has_three_panels_with_the_numbers_of_the_study(data: tuple[dict[str, float], dict]) -> None:
    numbers, _ = data
    fig = mf.fig_teaser(numbers)
    axes = fig.axes
    assert len(axes) == 3
    # panel 1: share of pairs at 0.2 or more, raw, in percent, models in the order Qwen, Nemotron, Gemma
    raw = [100 * numbers[f"pairs.{m}.raw.ge02_share"] for m in ("qwen", "nemotron", "gemma")]
    assert bar_heights(axes[0]) == pytest.approx(raw)
    # panel 2: averaged row then its members, per model
    new_row = [100 * numbers[f"selection.{m}.s1avg.new_row_share"] for m in ("qwen", "nemotron", "gemma")]
    members = [100 * numbers[f"selection.{m}.s1avg.members_share"] for m in ("qwen", "nemotron", "gemma")]
    assert sorted(bar_heights(axes[1])) == pytest.approx(sorted(new_row + members))


def test_teaser_third_panel_plots_the_difference_to_the_control_in_points(data: tuple[dict[str, float], dict]) -> None:
    numbers, _ = data
    ax = mf.fig_teaser(numbers).axes[2]
    plotted = sorted(float(y) for c in ax.collections for _, y in c.get_offsets())
    qwen = [numbers[f"qwen.r50.pair.bsoup4align_vs_bzero.{f}_points"] for f in mf.FAMILIES]
    nemotron = [numbers[f"nemotron.r50.pair.bsoup4align_vs_bzero.{f}_points"] for f in mf.FAMILIES]
    gemma = [numbers[f"gemma.r50.d1.pair.s1avg_vs_s1zero.{f}_points"] for f in mf.FAMILIES]
    assert plotted == pytest.approx(sorted(qwen + nemotron + gemma))


def test_teaser_third_panel_has_four_dots_per_model_in_its_color_and_no_empty_model(
    data: tuple[dict[str, float], dict],
) -> None:
    numbers, _ = data
    ax = mf.fig_teaser(numbers).axes[2]
    by_x: dict[int, list[float]] = {0: [], 1: [], 2: []}
    for c in ax.collections:
        for x, y in c.get_offsets():
            by_x[round(float(x))].append(float(y))
    assert [len(by_x[i]) for i in range(3)] == [4, 4, 4]  # Qwen, Nemotron, Gemma
    assert sorted(by_x[1]) == pytest.approx(
        sorted(numbers[f"nemotron.r50.pair.bsoup4align_vs_bzero.{f}_points"] for f in mf.FAMILIES)
    )
    assert not any("no answers" in t.get_text() for t in ax.texts)
    nemotron_colors = {
        matplotlib.colors.to_hex(c.get_facecolor()[0])
        for c in ax.collections
        if round(float(c.get_offsets()[0][0])) == 1
    }
    assert nemotron_colors == {mf.AQUA}


def test_missing_number_is_refused_with_its_name(data: tuple[dict[str, float], dict]) -> None:
    numbers = dict(data[0])
    del numbers["gemma.r50.d1.pair.s1avg_vs_s1zero.code_points"]
    with pytest.raises(mf.FigureError, match=r"gemma\.r50\.d1\.pair\.s1avg_vs_s1zero\.code_points"):
        mf.fig_teaser(numbers)


# ---- pair distributions ----------------------------------------------------------------------------------------


def test_pairs_figure_has_raw_and_centered_rows_for_three_models(data: tuple[dict[str, float], dict]) -> None:
    numbers, series = data
    fig = mf.fig_pairs(numbers, series)
    assert len(fig.axes) == 6
    # the median line of the raw Gemma panel is the series of medians, layer by layer
    gemma_raw = fig.axes[2]
    medians = [r["q50"] for r in series["gemma"]["raw"]]
    lines = [ln for ln in gemma_raw.get_lines() if list(ln.get_ydata()) == pytest.approx(medians)]
    assert len(lines) == 1
    assert list(lines[0].get_xdata()) == [r["layer"] for r in series["gemma"]["raw"]]


def test_pairs_figure_draws_the_two_thresholds(data: tuple[dict[str, float], dict]) -> None:
    numbers, series = data
    ax = mf.fig_pairs(numbers, series).axes[0]
    levels = sorted(
        float(ln.get_ydata()[0]) for ln in ax.get_lines() if len(set(ln.get_ydata())) == 1 and len(ln.get_ydata()) == 2
    )
    assert numbers["pairs.threshold.ge02"] in levels and numbers["pairs.threshold.ge05"] in levels


# ---- Gemma strip plot --------------------------------------------------------------------------------------------


def test_gemma_figure_has_a_row_per_rate_and_a_column_per_family(data: tuple[dict[str, float], dict]) -> None:
    numbers, _ = data
    fig = mf.fig_gemma(numbers)
    assert len(fig.axes) == 8
    titles = [ax.get_title() for ax in fig.axes[:4]]
    assert titles == ["math", "code", "short QA", "classification"]


def test_gemma_points_are_the_scores_of_each_arm_and_draw(data: tuple[dict[str, float], dict]) -> None:
    numbers, _ = data
    ax = mf.fig_gemma(numbers).axes[3]  # 50% removed, classification
    ys = sorted(float(y) for c in ax.collections for _, y in c.get_offsets())
    expected = sorted(
        numbers[f"gemma.r50.d{d}.{arm}.classification_points"]
        for arm, d in (
            ("preap", 1), ("bzero", 1), ("bzero", 2), ("bsoup1", 1), ("bsoup4align", 1), ("bsoup4align", 2),
            ("s1avg", 1), ("s1rep", 1), ("s1zero", 1),
        )
    )  # fmt: skip
    assert ys == pytest.approx(expected)


def test_gemma_75_row_has_only_the_four_arms_that_were_run(data: tuple[dict[str, float], dict]) -> None:
    numbers, _ = data
    ax = mf.fig_gemma(numbers).axes[7]  # 75% removed, classification
    assert sum(len(c.get_offsets()) for c in ax.collections) == 6  # preap 1, bzero 2, bsoup1 1, bsoup4align 2


def test_gemma_figure_marks_the_full_model(data: tuple[dict[str, float], dict]) -> None:
    numbers, _ = data
    ax = mf.fig_gemma(numbers).axes[0]
    levels = [
        float(ln.get_ydata()[0])
        for ln in ax.get_lines()
        if len(ln.get_ydata()) == 2 and ln.get_ydata()[0] == ln.get_ydata()[1]
    ]
    assert numbers["gemma.full.math_points"] in levels


# ---- output ----------------------------------------------------------------------------------------------------


def test_save_writes_pdf_and_png(data: tuple[dict[str, float], dict], tmp_path: Path) -> None:
    numbers, _ = data
    mf.save(mf.fig_teaser(numbers), "teaser", tmp_path)
    assert (tmp_path / "teaser.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "teaser.png").read_bytes().startswith(b"\x89PNG")


def test_files_carry_no_date_and_no_software_stamp(data: tuple[dict[str, float], dict], tmp_path: Path) -> None:
    numbers, _ = data
    mf.save(mf.fig_teaser(numbers), "teaser", tmp_path)
    pdf, png = (tmp_path / "teaser.pdf").read_bytes(), (tmp_path / "teaser.png").read_bytes()
    assert b"/CreationDate" not in pdf and b"/Producer" not in pdf and b"/Creator" not in pdf
    assert b"Software" not in png


def test_output_is_byte_identical_between_two_runs(data: tuple[dict[str, float], dict], tmp_path: Path) -> None:
    numbers, series = data
    for name, build in (
        ("teaser", lambda: mf.fig_teaser(numbers)),
        ("pairs", lambda: mf.fig_pairs(numbers, series)),
        ("gemma", lambda: mf.fig_gemma(numbers)),
    ):
        a, b = tmp_path / "a", tmp_path / "b"
        a.mkdir(exist_ok=True)
        b.mkdir(exist_ok=True)
        mf.save(build(), name, a)
        mf.save(build(), name, b)
        for ext in ("pdf", "png"):
            assert (a / f"{name}.{ext}").read_bytes() == (b / f"{name}.{ext}").read_bytes(), f"{name}.{ext}"


def test_main_writes_the_three_figures(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    tree.build_tree(repo)
    numbers = tmp_path / "numbers.json"
    pn.write(repo, numbers)
    out = tmp_path / "figures"
    assert mf.main(["--root", str(repo), "--numbers", str(numbers), "--out", str(out)]) == 0
    for name in ("teaser", "pairs", "gemma"):
        assert (out / f"{name}.pdf").exists() and (out / f"{name}.png").exists()


def test_main_refuses_a_missing_numbers_file(tmp_path: Path) -> None:
    assert mf.main(["--numbers", str(tmp_path / "none.json"), "--out", str(tmp_path)]) == 1


def test_main_refuses_stale_numbers(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    tree.build_tree(repo)
    numbers = tmp_path / "numbers.json"
    pn.write(repo, numbers)
    pairs = repo / "feasibility/level2/pairs.json"
    pairs.write_text(pairs.read_text().replace('"probe_tokens": 2048', '"probe_tokens": 4096'))
    assert mf.main(["--root", str(repo), "--numbers", str(numbers), "--out", str(tmp_path / "f")]) == 1

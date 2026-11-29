"""The data figures of the draft, from `results/numbers.json` and the per-layer series of the result files; PDF and PNG.

Run (matplotlib is not a dependency of the study, so the pinned versions come from `uv`):
    uv run --no-project --python 3.12 --with-requirements analysis/requirements-figures.txt \
        python analysis/make_figures.py
Add `--offline` when the wheels are cached. The tests of this file also need pytest==9.2.0, which the study's own
environment has.

Figures (the list of `paper/OUTLINE.md`, data figures only; the method, alignment and one-token figures are drawings and
are not made here):
- `teaser`: per model, the share of expert pairs whose outputs are alike, the share of probe tokens that pick the
  averaged router row against its members, and what the merged soup adds to its control in points of a family score.
- `pairs`: per model, raw and with the mean output removed, the distribution of the cosine between the outputs of two
  experts, layer by layer.
- `gemma`: Gemma 4 scores per arm, rate and draw, as a strip plot (draw 1 filled, draw 2 open).
Output: `figures/<name>.pdf` and `.png`, byte for byte the same on two runs (no date, no software stamp in the
files).

Style: the house palette and font of `lab-paper-writing` (blue, orange, aqua, yellow; greys; grid; STIX; PDF fonts
embedded as TrueType).

Choices the protocol does not fix:
- The histograms of the pair cosines were not stored: only the 5th, 25th, 50th, 75th and 95th percentile, the mean, the
  99.9th percentile and the maximum of each layer. `pairs` therefore draws those, layer by layer (median, two bands,
  the 99.9th percentile, the maximum), with the two cut-offs 0.2 and 0.5 of the protocol as dashed lines.
- The third panel of `teaser` compares the merged soup with the control that the study ran for that model: on Qwen and
  on Nemotron, four aligned soups against answer nothing (50% removed; A0.27, A0.36); on Gemma, the merged soup behind
  its own row against a zero expert behind the same row (A0.33). The two controls are not the same arm; the caption
  must say so.
- The model colors (Qwen blue, Nemotron aqua, Gemma orange) and the arm colors of `gemma` are mine; the arm labels
  are on the axis.
- `gemma` plots the score of each family in percent of its items (the `_points` values), 100 items for math, 50 for
  the others. The last three arms of the 50% row (merged soup, real expert, zero expert) sit behind the soup's own
  router row; the caption of the figure must say so.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import paper_numbers as pn
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRID, MUTED, GREY = "#d9d8d4", "#52514e", "#8d8c87"
GREY_LIGHT = "#9a9993"
FAMILIES = ("math", "code", "short_qa", "classification")
FAMILY_LABEL = {"math": "math", "code": "code", "short_qa": "short QA", "classification": "classification"}
FAMILY_MARKER = {"math": "o", "code": "s", "short_qa": "^", "classification": "D"}
MODELS = (("qwen", "Qwen", BLUE), ("nemotron", "Nemotron", AQUA), ("gemma", "Gemma", ORANGE))
MODEL_TITLE = {"qwen": "Qwen3.5-35B-A3B", "nemotron": "Nemotron 3.5 Lightning", "gemma": "Gemma 4"}
# (label, key in numbers, color, marker) of the Gemma arms; draws as in the draft
GEMMA_ARMS = (
    ("Standard\npruning", "preap", BLUE),
    ("Answer\nnothing", "bzero", MUTED),
    ("One\nsoup", "bsoup1", YELLOW),
    ("Aligned\nsoups", "bsoup4align", ORANGE),
    ("Merged\nsoup", "s1avg", AQUA),
    ("Real\nexpert", "s1rep", GREY),
    ("Zero\nexpert", "s1zero", GREY_LIGHT),
)
GEMMA_DRAWS = {"bzero": (1, 2), "bsoup4align": (1, 2)}


class FigureError(Exception):
    """A number a figure needs is not in numbers.json."""


def need(numbers: Mapping[str, float], name: str) -> float:
    if name not in numbers:
        raise FigureError(f"{name}: not in numbers.json")
    return numbers[name]


def set_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )


def _grid(ax: Any) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ---- teaser ----------------------------------------------------------------------------------------------------


def fig_teaser(numbers: Mapping[str, float]) -> Figure:
    set_style()
    fig, axes = plt.subplots(
        1, 3, figsize=(6.5, 2.8), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.1, 1.1]}
    )
    labels = [label for _, label, _ in MODELS]
    # panel 1: are the outputs alike?
    ax = axes[0]
    _grid(ax)
    raw = [100 * need(numbers, f"pairs.{m}.raw.ge02_share") for m, _, _ in MODELS]
    centered = [100 * need(numbers, f"pairs.{m}.centered.ge02_share") for m, _, _ in MODELS]
    for i, ((_, _, color), value) in enumerate(zip(MODELS, raw, strict=True)):
        ax.bar(i, value, width=0.55, color=color)
        ax.text(i, value + 0.8, f"{value:.2f}" if value < 1 else f"{value:.0f}", ha="center", fontsize=7.5, color=MUTED)
    ax.scatter(range(3), centered, marker="D", s=22, facecolor="white", edgecolor=MUTED, linewidth=0.9, zorder=3)
    ax.set_xticks(range(3), labels, fontsize=7.5)
    ax.set_ylim(0, 33)
    ax.set_ylabel(f"Pairs at {need(numbers, 'pairs.threshold.ge02'):g} or more (%)")
    ax.set_title("Outputs alike?", fontsize=9, color=MUTED)
    ax.legend(
        handles=[
            Line2D(
                [], [], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=MUTED,
                label="mean output removed",
            )
        ],
        frameon=False, fontsize=6.5, loc="upper left",
    )  # fmt: skip
    # panel 2: does the averaged row get tokens?
    ax = axes[1]
    _grid(ax)
    for i, (m, _, color) in enumerate(MODELS):
        row = 100 * need(numbers, f"selection.{m}.s1avg.new_row_share")
        members = 100 * need(numbers, f"selection.{m}.s1avg.members_share")
        ax.bar(i - 0.2, row, width=0.36, color=color)
        ax.bar(i + 0.2, members, width=0.36, color=GREY_LIGHT)
        ax.text(i - 0.2, row + 2, f"{row:.2f}" if row < 1 else f"{row:.0f}", ha="center", fontsize=7, color=MUTED)
        ax.text(i + 0.2, members + 2, f"{members:.0f}", ha="center", fontsize=7, color=MUTED)
    ax.set_xticks(range(3), labels, fontsize=7.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Probe tokens that pick it (%)")
    ax.set_title("Averaged router row", fontsize=9, color=MUTED)
    ax.legend(
        handles=[
            Patch(facecolor="white", edgecolor=MUTED, label="averaged row (model color)"),
            Patch(facecolor=GREY_LIGHT, label="its members"),
        ],
        frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 1.0),
    )  # fmt: skip
    # panel 3: what the merge adds to its control, in points of a family score
    ax = axes[2]
    _grid(ax)
    resolution = need(numbers, "protocol.resolution_points")
    ax.axhspan(-resolution, resolution, color=GRID, alpha=0.55, linewidth=0)
    ax.axhline(0, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    spec = {
        "qwen": [need(numbers, f"qwen.r50.pair.bsoup4align_vs_bzero.{f}_points") for f in FAMILIES],
        "nemotron": [need(numbers, f"nemotron.r50.pair.bsoup4align_vs_bzero.{f}_points") for f in FAMILIES],
        "gemma": [need(numbers, f"gemma.r50.d1.pair.s1avg_vs_s1zero.{f}_points") for f in FAMILIES],
    }
    for i, (m, _, color) in enumerate(MODELS):
        for j, (family, value) in enumerate(zip(FAMILIES, spec[m], strict=True)):
            ax.scatter(
                i + (j - 1.5) * 0.14,
                value,
                marker=FAMILY_MARKER[family],
                s=24,
                color=color,
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
    ax.set_xticks(range(3), labels, fontsize=7.5)
    ax.set_ylim(-12, 12)
    ax.set_ylabel("Points of the family score")
    ax.set_title("Merged soup minus its control", fontsize=9, color=MUTED)
    ax.legend(
        handles=[
            Line2D([], [], marker=FAMILY_MARKER[f], linestyle="none", color=GREY, markersize=4.5, label=FAMILY_LABEL[f])
            for f in FAMILIES
        ],
        frameon=False, fontsize=6.5, loc="upper left", ncol=2,
    )  # fmt: skip
    return fig


# ---- pair distributions ------------------------------------------------------------------------------------------


def fig_pairs(numbers: Mapping[str, float], series: Mapping[str, Mapping[str, list[dict[str, float]]]]) -> Figure:
    set_style()
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.9), sharey=True, constrained_layout=True)
    low, high = need(numbers, "pairs.threshold.ge02"), need(numbers, "pairs.threshold.ge05")
    for col, (m, _, color) in enumerate(MODELS):
        for row, kind in enumerate(("raw", "centered")):
            ax = axes[row][col]
            _grid(ax)
            rows = series[m][kind]
            x = [r["layer"] for r in rows]
            ax.fill_between(x, [r["q05"] for r in rows], [r["q95"] for r in rows], color=color, alpha=0.13, linewidth=0)
            ax.fill_between(x, [r["q25"] for r in rows], [r["q75"] for r in rows], color=color, alpha=0.3, linewidth=0)
            ax.plot(x, [r["q50"] for r in rows], color=color, linewidth=1.4)
            ax.plot(x, [r["p99_9"] for r in rows], color=color, linewidth=0.9, linestyle=":")
            ax.scatter(x, [r["max"] for r in rows], s=5, color=color, zorder=3, linewidth=0)
            for level in (low, high):
                ax.axhline(level, color=MUTED, linewidth=0.7, linestyle=(0, (4, 3)))
            if col == 1:  # the labels of the two cut-offs sit where no pair is drawn
                ax.text(x[-1], low + 0.012, f"{low:g}", ha="right", fontsize=6.5, color=MUTED)
                ax.text(x[-1], high + 0.012, f"{high:g}", ha="right", fontsize=6.5, color=MUTED)
            if row == 0:
                ax.set_title(MODEL_TITLE[m], fontsize=8.5, color=MUTED)
            if row == 1:
                ax.set_xlabel("Layer")
            if col == 0:
                ax.set_ylabel("Cosine of two outputs" if row == 0 else "Cosine, mean output removed", fontsize=8)
    axes[0][0].set_ylim(-0.12, 0.62)
    handles = [
        Line2D([], [], color=GREY, linewidth=1.4, label="median"),
        Patch(facecolor=GREY, alpha=0.3, label="25th to 75th percentile"),
        Patch(facecolor=GREY, alpha=0.13, label="5th to 95th percentile"),
        Line2D([], [], color=GREY, linewidth=0.9, linestyle=":", label="99.9th percentile"),
        Line2D([], [], color=GREY, marker="o", markersize=2.5, linestyle="none", label="largest pair"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    return fig


# ---- Gemma strip plot --------------------------------------------------------------------------------------------


def fig_gemma(numbers: Mapping[str, float]) -> Figure:
    set_style()
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 5.6), sharey=True, constrained_layout=True)
    for row, rate in enumerate((50, 75)):
        arms = GEMMA_ARMS if rate == 50 else GEMMA_ARMS[:4]
        for col, family in enumerate(FAMILIES):
            ax = axes[row][col]
            _grid(ax)
            ax.axhline(
                need(numbers, f"gemma.full.{family}_points"),
                color=MUTED,
                linewidth=0.8,
                linestyle=(0, (4, 3)),
                zorder=1,
            )
            for i, (_, key, color) in enumerate(arms):
                ys: list[float] = []
                for draw in GEMMA_DRAWS.get(key, (1,)):
                    y = need(numbers, f"gemma.r{rate}.d{draw}.{key}.{family}_points")
                    ys.append(y)
                    dx = (-0.14, 0.14)[draw - 1] if len(GEMMA_DRAWS.get(key, (1,))) == 2 else 0.0
                    face = color if draw == 1 else "white"
                    marker = "o" if draw == 1 else "s"
                    ax.scatter(i + dx, y, s=20, marker=marker, facecolor=face, edgecolor=color, linewidth=1.0, zorder=3)
                if len(ys) == 2:
                    ax.plot([i - 0.14, i + 0.14], ys, color=color, linewidth=0.7, zorder=2)
            ax.set_xlim(-0.6, len(arms) - 0.4)
            ax.set_ylim(-5, 105)
            if row == 0:
                ax.set_title(FAMILY_LABEL[family], fontsize=8.5, color=MUTED)
            ax.set_xticks(range(len(arms)), [a[0] for a in arms], rotation=65, ha="right", fontsize=5.8)
            if col == 0:
                ax.set_ylabel(f"{rate}% removed\nCorrect (% of items)", fontsize=8)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=GREY, markeredgecolor=GREY, markersize=4.5,
               label="draw 1"),
        Line2D([], [], marker="s", linestyle="none", markerfacecolor="white", markeredgecolor=GREY, markersize=4.5,
               label="draw 2"),
        Line2D([], [], color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), label="full model"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    return fig


# ---- output ----------------------------------------------------------------------------------------------------


def save(fig: Figure, name: str, out: Path) -> None:
    """PDF and PNG, with no date and no software stamp, so that two runs give the same bytes."""
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(out / f"{name}.png", dpi=200, metadata={"Software": None})
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make the data figures of the draft.")
    parser.add_argument("--root", type=Path, default=pn.DATA, help="result files, for the per-layer series")
    parser.add_argument("--numbers", type=Path, default=HERE.parent / "results" / "numbers.json")
    parser.add_argument("--out", type=Path, default=HERE.parent / "figures")
    args = parser.parse_args(argv)
    try:
        if not args.numbers.is_file():
            raise FigureError(f"{args.numbers}: file not found; run analysis/paper_numbers.py")
        numbers = json.loads(args.numbers.read_text())
        if numbers != json.loads(json.dumps(pn.collect(args.root))):
            raise FigureError(f"{args.numbers} is stale; run analysis/paper_numbers.py")
        series = pn.pair_distributions(args.root)
        save(fig_teaser(numbers), "teaser", args.out)
        save(fig_pairs(numbers, series), "pairs", args.out)
        save(fig_gemma(numbers), "gemma", args.out)
    except (FigureError, pn.NumbersError) as exc:
        print(f"make_figures: {exc}", file=sys.stderr)
        return 1
    print(f"figures written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

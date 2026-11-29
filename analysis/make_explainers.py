"""The four explanatory figures of the draft (drawings, no data), in code; PDF and PNG.

Run (matplotlib is not a dependency of the study, so the pinned versions come from `uv`):
    uv run --offline --no-project --python 3.12 --with-requirements analysis/requirements-figures.txt \
        python analysis/make_explainers.py

Figures (the list of `paper/OUTLINE.md`, plus the overview of the introduction):
- `explain_overview`: pruning, merging and the soup side by side on sixteen experts, at the text width (6.5 in).
- `explain_build`: how four aligned soups are built in one layer at 50% removed.
- `explain_align`: why alignment matters, with a toy expert of three hidden units, and the nesting from model to
  hidden unit.
- `explain_token`: one token routed to a removed expert in each of the four arms.
Output: `figures/<name>.pdf` and `.png`, byte for byte the same on two runs (no date, no software stamp).

Style: the palette, font and output conventions of `analysis/make_figures.py`, which is read as the palette file; the
script refuses to write when that file is missing. Every figure is drawn at the width of one 85 mm column (3.35 in),
in inches, with text of 6 points or more. A fifth color (violet) is added for the fourth group of removed experts.
Group sizes and gate shares are illustrative and the figures say so. The figures carry no title: the caption is in the
paper.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
PALETTE_FILE = HERE / "make_figures.py"
WIDTH = 3.35  # 85 mm
WIDE = 6.5  # the text width of the paper
VIOLET = "#7a5bbf"
PAPER = "#ffffff"
INK_DARK = "#1f1e1c"
SMALL, TEXT = 6.0, 6.8


class ExplainerError(Exception):
    """The palette file cannot be read."""


def load_palette(path: Path) -> ModuleType:
    """The house palette, read from the file of the data figures."""
    if not path.is_file():
        raise ExplainerError(f"{path}: palette file not found")
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("palette_source", path)
        if spec is None or spec.loader is None:
            raise ExplainerError(f"{path}: cannot be loaded")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    for name in ("BLUE", "ORANGE", "AQUA", "YELLOW", "GRID", "MUTED", "GREY", "GREY_LIGHT", "set_style"):
        if not hasattr(module, name):
            raise ExplainerError(f"{path}: no {name}")
    return module


# ---- drawing helpers (coordinates are inches, origin at the bottom left) ----------------------------------------


class Canvas:
    def __init__(self, pal: ModuleType, height: float, width: float = WIDTH) -> None:
        pal.set_style()
        self.pal = pal
        self.height = height
        self.fig: Figure = plt.figure(figsize=(width, height))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")

    def y(self, top: float) -> float:
        """A distance from the top edge as a y coordinate."""
        return self.height - top

    def ink(self, fill: str) -> str:
        return (
            INK_DARK if fill in (self.pal.YELLOW, self.pal.AQUA, self.pal.GRID, self.pal.GREY_LIGHT, PAPER) else PAPER
        )

    def rect(
        self, x: float, top: float, w: float, h: float, fill: str = PAPER, edge: str | None = None, lw: float = 0.6,
        ls: str = "-", hatch: str | None = None, z: int = 2,
    ) -> None:  # fmt: skip
        self.ax.add_patch(
            Rectangle(
                (x, self.y(top) - h), w, h, facecolor=fill, edgecolor=edge or "none", linewidth=lw, linestyle=ls,
                hatch=hatch, zorder=z,
            )
        )  # fmt: skip

    def text(
        self, x: float, top: float, s: str, size: float = TEXT, ha: str = "center", va: str = "center",
        color: str | None = None, weight: str = "normal", z: int = 5, ls: float = 1.1,
    ) -> None:  # fmt: skip
        self.ax.text(
            x, self.y(top), s, fontsize=size, ha=ha, va=va, color=color or self.pal.MUTED, fontweight=weight,
            zorder=z, linespacing=ls,
        )  # fmt: skip

    def arrow(self, x0: float, top0: float, x1: float, top1: float, color: str | None = None, lw: float = 0.8) -> None:
        self.ax.add_patch(
            FancyArrowPatch(
                (x0, self.y(top0)), (x1, self.y(top1)), arrowstyle="-|>", mutation_scale=6,
                color=color or self.pal.MUTED, linewidth=lw, shrinkA=0, shrinkB=0, zorder=4,
            )
        )  # fmt: skip

    def line(self, x0: float, top0: float, x1: float, top1: float, color: str | None = None, lw: float = 0.7) -> None:
        self.ax.plot([x0, x1], [self.y(top0), self.y(top1)], color=color or self.pal.GREY, linewidth=lw, zorder=3)

    def labeled(self, x: float, top: float, w: float, h: float, fill: str, s: str, size: float = TEXT) -> None:
        self.rect(x, top, w, h, fill)
        self.text(x + w / 2, top + h / 2, s, size=size, color=self.ink(fill))

    def cells(
        self, x: float, top: float, count: int, per_row: int, pitch: float, fill: str, edge: str | None = None
    ) -> tuple[float, float]:
        """A block of small squares; returns its width and height."""
        rows = -(-count // per_row)
        size = pitch * 0.78
        for i in range(count):
            r, c = divmod(i, per_row)
            self.rect(x + c * pitch, top + r * pitch, size, size, fill, edge, lw=0.4)
        return min(count, per_row) * pitch - (pitch - size), rows * pitch - (pitch - size)


def group_colors(pal: ModuleType) -> tuple[str, str, str, str]:
    return (pal.ORANGE, pal.AQUA, pal.YELLOW, VIOLET)


# ---- figure 0: pruning, merging and the soup side by side ---------------------------------------------------------


def fig_overview(pal: ModuleType) -> Figure:
    """Sixteen experts of one layer, treated three ways; the text-width figure of the introduction."""
    cv = Canvas(pal, 2.8, WIDE)
    merged = pal.MUTED
    kept_at = {0, 2, 3, 5, 8, 10, 11, 14}  # illustrative: which eight REAP keeps
    panels = (
        ("Pruning", "delete the removed experts", "delete 8", "8 experts,\nas they were"),
        ("Merging", "merge experts into fewer ones", "merge each pair", "8 merged experts,\nnone as it was"),
        ("Soup", "keep the kept experts,\nmerge the removed ones into one", "merge into 1", "8 experts as they were,\nplus 1 soup"),  # noqa: E501
    )  # fmt: skip
    pw, gap, pitch, cell = 2.05, 0.175, 0.2, 0.165
    for k, (name, rule, step, after) in enumerate(panels):
        x = 0.05 + k * (pw + gap)
        mid = x + pw / 2
        cv.text(mid, 0.13, name, size=10.5, weight="bold", color=INK_DARK)
        cv.text(mid, 0.45, rule, size=8.2)

        # before: sixteen experts in two rows of eight
        left = mid - (8 * pitch - (pitch - cell)) / 2
        for i in range(16):
            r, c = divmod(i, 8)
            fill = pal.GRID if k == 1 else pal.BLUE if i in kept_at else pal.GREY
            cv.rect(left + c * pitch, 0.78 + r * pitch, cell, cell, fill, lw=0.4)
        if k == 1:  # pairs, each merged into one
            for r in range(2):
                for c in range(0, 8, 2):
                    cv.rect(
                        left + c * pitch - 0.012, 0.78 + r * pitch - 0.012, 2 * pitch - (pitch - cell) + 0.024,
                        cell + 0.024, PAPER, pal.MUTED, lw=0.6, z=1,
                    )  # fmt: skip

        # the step
        cv.arrow(mid, 1.28, mid, 1.62)
        cv.text(mid + 0.1, 1.45, step, size=7.8, ha="left")

        # after: one row
        n_after = 9 if k == 2 else 8
        left_after = mid - (n_after * pitch - (pitch - cell)) / 2
        for i in range(n_after):
            fill = pal.BLUE if (k == 0 or (k == 2 and i < 8)) else merged
            cv.rect(left_after + i * pitch, 1.74, cell, cell, fill, lw=0.4)
        cv.text(mid, 2.14, after, size=7.8, ls=1.15)

    # legend
    items = ((pal.BLUE, "kept expert, unchanged"), (pal.GREY, "removed expert"), (merged, "merged expert"))
    lx = 0.35
    for fill, label in items:
        cv.rect(lx, 2.52, cell, cell, fill, lw=0.4)
        cv.text(lx + cell + 0.07, 2.52 + cell / 2, label, size=7.8, ha="left")
        lx += 2.0
    return cv.fig


# ---- figure 1: how four aligned soups are built ------------------------------------------------------------------


def fig_build(pal: ModuleType) -> Figure:
    cv = Canvas(pal, 5.75)
    groups = group_colors(pal)
    sizes = (24, 18, 14, 8)  # illustrative, sum 64
    centers = (0.47, 1.31, 2.15, 2.99)

    # 128 experts and the router
    cv.text(0.05, 0.12, "128 experts in one layer", ha="left", weight="bold")
    cv.cells(0.05, 0.28, 128, 16, 0.085, pal.GREY_LIGHT)
    cv.labeled(2.2, 0.42, 1.1, 0.42, pal.GRID, "Router\n(unchanged)")
    cv.arrow(2.2, 0.63, 1.5, 0.63)

    # REAP ranks, 64 kept and 64 removed
    cv.arrow(0.7, 1.02, 0.7, 1.42)
    cv.text(0.82, 1.22, "REAP ranks the experts, half are removed", ha="left")
    cv.labeled(0.05, 1.5, 1.45, 0.6, pal.BLUE, "64 kept experts,\nuntouched")
    cv.cells(1.8, 1.5, 64, 16, 0.0925, pal.GREY)
    cv.text(1.8, 2.22, "64 removed experts", ha="left")
    cv.text(0.05, 2.22, "solid block: not modified", ha="left", size=SMALL)

    # four groups
    cv.arrow(2.0, 2.32, 2.0, 2.62)
    cv.text(2.1, 2.47, "split by similar\noutputs", ha="left")
    for cx, n, color in zip(centers, sizes, groups, strict=True):
        cv.cells(cx - 0.2, 2.72, n, 4, 0.1, color)
    for i, cx in enumerate(centers, start=1):
        cv.text(cx, 3.5, f"group {i}", color=pal.MUTED)
    cv.text(WIDTH / 2, 3.68, "illustrative sizes", size=SMALL, color=pal.GREY)

    # inside each group: reorder, then average
    cv.line(0.1, 3.82, WIDTH - 0.1, 3.82)
    cv.text(
        WIDTH / 2, 4.07,
        "Inside each group: the hidden units of every member are reordered\n"
        "to match the group's reference member, then averaged",
        size=SMALL + 0.3,
    )  # fmt: skip
    for i, (cx, color) in enumerate(zip(centers, groups, strict=True), start=1):
        cv.arrow(cx, 4.32, cx, 4.6, color=color)
        cv.labeled(cx - 0.31, 4.62, 0.62, 0.3, color, f"soup {i}")

    # result
    cv.line(0.1, 5.04, WIDTH - 0.1, 5.04)
    cv.text(0.05, 5.19, "The layer after", ha="left", weight="bold")
    cv.labeled(0.05, 5.32, 1.0, 0.32, pal.BLUE, "64 kept experts")
    for i, color in enumerate(groups):
        cv.labeled(1.12 + i * 0.28, 5.32, 0.24, 0.32, color, "")
    cv.text(1.12 + 4 * 0.28 + 0.02, 5.48, "4 soups", ha="left")
    cv.labeled(2.75, 5.32, 0.55, 0.32, pal.GRID, "Router", size=SMALL)
    return cv.fig


# ---- figure 2: why alignment matters ------------------------------------------------------------------------------


def fig_align(pal: ModuleType) -> Figure:
    cv = Canvas(pal, 4.85)
    jobs = {"numbers": pal.BLUE, "names": pal.ORANGE, "dates": pal.AQUA}
    bw, bh, gap = 0.64, 0.25, 0.07
    xs = (0.05, 0.84, 1.78, 2.64)  # expert X, expert Y, Y reordered, average

    # nesting strip
    cv.text(0.05, 0.1, "Where a hidden unit sits", ha="left", weight="bold")
    names = ("model", "layer", "MoE\nblock", "expert", "hidden\nunit")
    bwid = 0.56
    for i, name in enumerate(names):
        x = 0.05 + i * 0.665
        fill = pal.GREY if i == 4 else pal.GRID
        cv.labeled(x, 0.22, bwid, 0.34, fill, name, size=SMALL)
        if i < 4:
            cv.arrow(x + bwid + 0.005, 0.39, x + 0.665 - 0.005, 0.39, lw=0.6)
    cv.text(
        0.05, 0.8,
        "One hidden unit is one row of the gate weights, one row of the up weights\n"
        "and one column of the down weights.",
        ha="left", size=SMALL,
    )  # fmt: skip

    def expert(x: float, top: float, order: tuple[str, ...], mixed: dict[int, tuple[str, str]] | None = None) -> None:
        for i, job in enumerate(order):
            t = top + i * (bh + gap)
            if mixed and i in mixed:
                a, b = mixed[i]
                cv.rect(x, t, bw / 2, bh, jobs[a])
                cv.rect(x + bw / 2, t, bw / 2, bh, jobs[b])
                cv.rect(x + 0.08, t + 0.03, bw - 0.16, bh - 0.06, PAPER, z=4)
                cv.text(x + bw / 2, t + bh / 2, f"{a} +\n{b}", size=5.6, color=INK_DARK, ls=0.95)
            else:
                cv.labeled(x, t, bw, bh, jobs[job], job, size=SMALL + 0.4)

    x_order = ("numbers", "names", "dates")
    y_order = ("dates", "numbers", "names")
    blurred = {0: ("numbers", "dates"), 1: ("names", "numbers"), 2: ("dates", "names")}

    # top row: plain average
    cv.text(0.05, 1.05, "Plain average, unit by unit", ha="left", weight="bold")
    for x, label in zip(xs, ("Expert X", "Expert Y", "", "Average"), strict=True):
        if label:
            cv.text(x + bw / 2, 1.27, label, size=SMALL + 0.3)
    expert(xs[0], 1.4, x_order)
    expert(xs[1], 1.4, y_order)
    expert(xs[3], 1.4, x_order, blurred)
    mid = 1.4 + 1.5 * (bh + gap)
    cv.arrow(xs[1] + bw + 0.1, mid, xs[3] - 0.06, mid)
    cv.text(xs[1] + bw + 0.5, mid - 0.14, "average", size=SMALL)
    cv.text(WIDTH / 2, 2.4, "Each unit mixes two jobs and does none well.", size=SMALL, color=pal.MUTED)

    # bottom row: aligned
    cv.line(0.1, 2.6, WIDTH - 0.1, 2.6)
    cv.text(0.05, 2.8, "Reorder first, then average", ha="left", weight="bold")
    for x, label in zip(xs, ("Expert X", "Expert Y", "Y reordered", "Average"), strict=True):
        cv.text(x + bw / 2, 3.02, label, size=SMALL + 0.3)
    top = 3.15
    expert(xs[0], top, x_order)
    expert(xs[1], top, y_order)
    expert(xs[2], top, x_order)
    expert(xs[3], top, x_order)
    # matching arrows: unit i of Y goes to the unit of X with the same job
    for i, job in enumerate(y_order):
        j = x_order.index(job)
        cv.arrow(xs[1] + bw + 0.01, top + i * (bh + gap) + bh / 2, xs[2] - 0.01, top + j * (bh + gap) + bh / 2, lw=0.7)
    cv.text(xs[1] + bw + (xs[2] - xs[1] - bw) / 2, top + 3 * (bh + gap) - 0.02, "match", size=SMALL)
    cv.text(xs[2] + bw + 0.12, top + 1.5 * (bh + gap) - 0.04, "=", size=9)
    cv.text(
        WIDTH / 2, 4.55,
        "The match comes from calibration tokens: units that fire on the same tokens\n"
        "are paired, then averaged.",
        size=SMALL,
    )  # fmt: skip
    return cv.fig


# ---- figure 3: one token, four arms ------------------------------------------------------------------------------


def fig_token(pal: ModuleType) -> Figure:
    cv = Canvas(pal, 4.6)
    g1, g3 = pal.ORANGE, VIOLET
    soup_one = pal.MUTED
    repick = "#8db4ec"  # light blue, a kept expert picked instead

    # the token's eight picks
    cv.text(0.05, 0.1, "One token picks 8 experts, two of them removed", ha="left", weight="bold")
    removed_at = {2: g1, 5: g3}
    for i in range(8):
        x = 0.05 + i * 0.4
        if i in removed_at:
            cv.labeled(x, 0.24, 0.33, 0.3, removed_at[i], "")
        else:
            cv.labeled(x, 0.24, 0.33, 0.3, pal.BLUE, "")
    cv.text(0.05 + 2 * 0.4 + 0.165, 0.7, "group 1", size=SMALL)
    cv.text(0.05 + 5 * 0.4 + 0.165, 0.7, "group 3", size=SMALL)
    cv.text(WIDTH / 2, 0.95, "Height of a piece below: its gate share of the output (illustrative).", size=SMALL)

    # four arms, one column each
    arms = (
        ("Standard\npruning", "The router picks\nagain among the\n64 kept experts"),
        ("Answer\nnothing", "Their share of\nthe output is\ndropped"),
        ("One\nsoup", "Both go to the\nsame single soup,\nsame share"),
        ("Four aligned\nsoups", "Each goes to the\nsoup of its own\ngroup"),
    )
    w, pitch, x0 = 0.7, 0.83, 0.06
    top, kept_h, h1, h3 = 1.55, 1.35, 0.5, 0.32
    for k, (name, note) in enumerate(arms):
        x = x0 + k * pitch
        cv.text(x + w / 2, 1.28, name, weight="bold", size=SMALL + 0.4)
        # output bar: removed pieces on top, kept below
        if k == 0:
            cv.labeled(x, top, w, h1 + h3, repick, "2 more\nkept experts", size=SMALL)
        elif k == 1:
            cv.rect(x, top, w, h1 + h3, PAPER, pal.GREY, lw=0.7, ls=(0, (3, 2)))  # type: ignore[arg-type]
            cv.text(x + w / 2, top + (h1 + h3) / 2, "dropped", size=SMALL, color=pal.MUTED)
        elif k == 2:
            cv.labeled(x, top, w, h1 + h3, soup_one, "one soup", size=SMALL)
        else:
            cv.labeled(x, top, w, h1, g1, "soup of\ngroup 1", size=SMALL)
            cv.labeled(x, top + h1, w, h3, g3, "soup of group 3", size=5.4)
        cv.labeled(x, top + h1 + h3, w, kept_h, pal.BLUE, "6 kept experts,\nunchanged", size=SMALL)
        cv.text(x + w / 2, top + h1 + h3 + kept_h + 0.3, note, size=SMALL, va="center")
    cv.text(
        WIDTH / 2, 4.38,
        "Redirect format: the soups keep the router as it is and get exactly the traffic\nof the experts they replace.",
        size=SMALL,
    )  # fmt: skip
    return cv.fig


# ---- output ----------------------------------------------------------------------------------------------------


def save(fig: Figure, name: str, out: Path) -> None:
    """PDF and PNG, with no date and no software stamp, so that two runs give the same bytes."""
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(out / f"{name}.png", dpi=300, metadata={"Software": None})
    plt.close(fig)


def build_all(pal: ModuleType) -> dict[str, Any]:
    return {
        "explain_overview": fig_overview,
        "explain_build": fig_build,
        "explain_align": fig_align,
        "explain_token": fig_token,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make the explanatory figures of the draft.")
    parser.add_argument("--palette", type=Path, default=PALETTE_FILE, help="file that holds the house palette")
    parser.add_argument("--out", type=Path, default=HERE.parent / "figures")
    args = parser.parse_args(argv)
    try:
        pal = load_palette(args.palette)
        for name, build in build_all(pal).items():
            save(build(pal), name, args.out)
    except ExplainerError as exc:
        print(f"make_explainers: {exc}", file=sys.stderr)
        return 1
    print(f"figures written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

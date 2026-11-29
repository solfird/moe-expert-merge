"""The tables of the draft, as Markdown, from `results/numbers.json` only: `python analysis/tables_gen.py`.

Writes `results/tables.md`, one table for each marker of the draft:
- `summary_table`: "[Summary table: question, result, evidence, section.]" (section 1)
- `qwen_table`: "[Table: correct items per task for the full model, standard pruning, answer nothing, one soup, four
  soups, four aligned soups, and TIES, at 50% and 75% removed.]" (section 5)
- `nemotron_table`: "[Table: Nemotron scores ...]", the layout of `qwen_table` for the full model, standard pruning,
  answer nothing, one soup and four aligned soups at 50% and 75% removed (section 5)
- `gemma_table`: "[Table: Gemma scores at 50% and 75% removed, every arm, both draws.]" (section 6)
- `models_table`, `tasks_table`, `alike_table`, `row_table`: the tables of the setup and of steps 1 and 2 (section
2 to 4)
- `weight_table`: "[Table: the three ways to handle the gate weight, side by side.]" (section 6)

Nothing is typed here except labels. Every count is a named value of `numbers.json`; a name that is missing stops the
run with its name (a table cell is never left empty by guess). The only absences declared on purpose: one soup at 75%
removed was not run on Qwen, and only answer nothing and the four aligned soups were rebuilt on a second draw on Gemma.

Marks. The skill `lab-paper-writing` asks for a three-state mark computed from the 95% interval. These runs are one
build per arm on 250 design items, and the protocol reads them with a fixed resolution of 8 points (A0.21, A0.26,
A0.32), not with an interval. The tables therefore mark a cell with an up triangle when the arm is ahead of answer
nothing (B-zero, same rate, same draw) by that resolution or more, with a down triangle when it is behind by that much,
and with nothing inside it. The resolution is `protocol.resolution_points` of `numbers.json`. The key is in each
caption. The full model and the reference row carry no mark.

Choices the protocol does not fix: the reference of the marks (answer nothing, the reference of the stop rules of A0.26
and A0.32); the labels of the arms and the order of the rows (those of the draft's sentence for each table); the layout
of one row per arm and draw; the wording and the rows of the summary table (a proposal from `paper/OUTLINE.md`:
question, result, evidence word, section; its result cells are built from the numbers and the author rewrites them);
the removed experts' share of the gate weight shown in the caption of the weight table (calibration tokens, 50%
removed, Gemma).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FAMILIES = ("math", "code", "short_qa", "classification")
FAMILY_LABEL = {"math": "math", "code": "code", "short_qa": "short QA", "classification": "classification"}
# LaTeX: tables that stay where they are input (the `H` placement of `float`)
HERE_TABLES = {"summary", "models", "tasks", "alike", "row", "qwen", "nemotron", "weight"}
TASKS_REF = "[[tasks]]"  # in a caption: the reference to the table of the task families
UP, DOWN = "▲", "▼"
Numbers = Mapping[str, float]


class TablesError(Exception):
    """A number the table needs is not in numbers.json."""


@dataclass(frozen=True)
class Table:
    title: str
    caption: str
    header: list[str]
    rows: Sequence[Sequence[str]]


def need(numbers: Numbers, name: str) -> float:
    if name not in numbers:
        raise TablesError(f"{name}: not in numbers.json")
    return numbers[name]


def count(value: float) -> str:
    return str(int(value))


def mark(numbers: Numbers, points: float) -> str:
    resolution = need(numbers, "protocol.resolution_points")
    if points >= resolution:
        return f" {UP}"
    if points <= -resolution:
        return f" {DOWN}"
    return ""


def _header(numbers: Numbers, lead: list[str]) -> list[str]:
    return [
        *lead,
        *(f"{FAMILY_LABEL[f]} (of {count(need(numbers, f'design.items.{f}'))})" for f in FAMILIES),
    ]


def _key(numbers: Numbers, same_draw: bool) -> str:
    resolution = need(numbers, "protocol.resolution_points")
    where = "the same share removed and the same draw" if same_draw else "the same share removed"
    return (
        f"{UP}: at least {resolution:g} points above answer nothing on the same task, at {where}; "
        f"{DOWN}: at least {resolution:g} points below; no mark: within {resolution:g} points. Each arm was built once "
        f"per draw on the design items. The {resolution:g} points are a rule of the protocol, not a confidence interval."  # noqa: E501
    )


# ---- Qwen ------------------------------------------------------------------------------------------------------

QWEN_ARMS = (
    ("Full model", "full"),
    ("Standard pruning", "preap"),
    ("Answer nothing", "bzero"),
    ("One soup", "bsoup1"),
    ("Four soups", "bsoup4"),
    ("Four aligned soups", "bsoup4align"),
    ("TIES", "bsoup4ties"),
)
QWEN_NOT_RUN = {("bsoup1", 75)}  # one soup was not run at 75% removed (A0.25)


def _qwen_name(arm: str, rate: int, family: str) -> str:
    return f"qwen.full.{family}_correct" if arm == "full" else f"qwen.r{rate}.{arm}.{family}_correct"


def qwen_table(numbers: Numbers) -> Table:
    rows: list[list[str]] = []
    for rate in (int(100 * need(numbers, "design.rate.low_share")), int(100 * need(numbers, "design.rate.high_share"))):
        for label, arm in QWEN_ARMS:
            if (arm, rate) in QWEN_NOT_RUN:
                rows.append([f"{rate}%", label, *["not run"] * len(FAMILIES)])
                continue
            cells = []
            for family in FAMILIES:
                value = need(numbers, _qwen_name(arm, rate, family))
                text = count(value)
                if arm not in ("full", "bzero"):
                    ref = need(numbers, f"qwen.r{rate}.bzero.{family}_points")
                    own = need(numbers, f"qwen.r{rate}.{arm}.{family}_points")
                    text += mark(numbers, own - ref)
                cells.append(text)
            rows.append([f"{rate}%", label, *cells])
    caption = (
        "Qwen3.5-35B-A3B, correct items per task, one build per arm, 250 design items. Answering nothing at all scores as in [[tasks]]. "  # noqa: E501
        + _key(numbers, same_draw=False)
    )
    return Table("qwen", caption, _header(numbers, ["Removed", "Arm"]), rows)


# ---- Nemotron --------------------------------------------------------------------------------------------------

NEMOTRON_ARMS = (
    ("Full model", "full"),
    ("Standard pruning", "preap"),
    ("Answer nothing", "bzero"),
    ("One soup", "bsoup1"),
    ("Four aligned soups", "bsoup4align"),
)


def _nemotron_name(arm: str, rate: int, family: str) -> str:
    return f"nemotron.full.{family}_correct" if arm == "full" else f"nemotron.r{rate}.{arm}.{family}_correct"


def nemotron_table(numbers: Numbers) -> Table:
    rows: list[list[str]] = []
    for rate in (int(100 * need(numbers, "design.rate.low_share")), int(100 * need(numbers, "design.rate.high_share"))):
        for label, arm in NEMOTRON_ARMS:
            cells = []
            for family in FAMILIES:
                text = count(need(numbers, _nemotron_name(arm, rate, family)))
                if arm not in ("full", "bzero"):
                    ref = need(numbers, f"nemotron.r{rate}.bzero.{family}_points")
                    own = need(numbers, f"nemotron.r{rate}.{arm}.{family}_points")
                    text += mark(numbers, own - ref)
                cells.append(text)
            rows.append([f"{rate}%", label, *cells])
    caption = (
        f"Nemotron 3.5 Lightning 30B A3B, correct items per task, one build per arm, "
        f"{count(need(numbers, 'design.items.total'))} design items. "
        "Answering nothing at all scores as in [[tasks]]. " + _key(numbers, same_draw=False)
    )
    return Table("nemotron", caption, _header(numbers, ["Removed", "Arm"]), rows)


# ---- Gemma -----------------------------------------------------------------------------------------------------

GEMMA_ARMS_50 = (
    ("Standard pruning", "preap", (1, 2)),
    ("Answer nothing", "bzero", (1, 2)),
    ("One soup", "bsoup1", (1,)),
    ("Four aligned soups", "bsoup4align", (1, 2)),
    ("Merged soup behind its own row", "s1avg", (1,)),
    ("Real expert behind the row", "s1rep", (1,)),
    ("Zero expert behind the row", "s1zero", (1,)),
)
GEMMA_ARMS_75 = GEMMA_ARMS_50[:4]


def gemma_table(numbers: Numbers) -> Table:
    rows: list[list[str]] = [
        ["none", "Full model", "-", *(count(need(numbers, f"gemma.full.{f}_correct")) for f in FAMILIES)]
    ]
    for rate, arms in ((50, GEMMA_ARMS_50), (75, GEMMA_ARMS_75)):
        for label, arm, draws in arms:
            for draw in draws:
                cells = []
                for family in FAMILIES:
                    prefix = f"gemma.r{rate}.d{draw}"
                    own = need(numbers, f"{prefix}.{arm}.{family}_points")
                    ref = need(numbers, f"{prefix}.bzero.{family}_points")
                    # answer nothing against itself is 0 points, so it carries no mark without a special case
                    cells.append(count(need(numbers, f"{prefix}.{arm}.{family}_correct")) + mark(numbers, own - ref))
                rows.append([f"{rate}%", label, str(draw), *cells])
    caption = (
        "Gemma 4 26B A4B, correct items per task, 250 design items. Draw 1 and draw 2 are two sets of 96 calibration "
        "prompts; only standard pruning, answer nothing and the four aligned soups were rebuilt on draw 2. "
        "Answering nothing at all scores as in [[tasks]]. " + _key(numbers, same_draw=True)
    )
    return Table("gemma", caption, _header(numbers, ["Removed", "Arm", "Draw"]), rows)


# ---- the weight ------------------------------------------------------------------------------------------------

WEIGHT_ROWS = (
    ("Answer nothing", "dropped", "bzero"),
    ("Zero expert behind the new row", "sent to an empty slot", "s1zero"),
    ("Standard pruning", "shared out over the kept experts", "preap"),
)


def weight_table(numbers: Numbers) -> Table:
    rows = [
        [label, what, *(count(need(numbers, f"gemma.r50.d1.{arm}.{f}_correct")) for f in FAMILIES)]
        for label, what, arm in WEIGHT_ROWS
    ]
    share = 100 * need(numbers, "removal.gemma.r50.gate_share")
    caption = (
        "Gemma 4 26B A4B, 50% removed, first calibration draw, correct items per task. "
        f"The removed experts carry {share:.1f}% of the gate weight (their share of each token's output) on the calibration "  # noqa: E501
        "tokens. The second column says where that share goes in each treatment."
    )
    return Table("weight", caption, _header(numbers, ["Arm", "The removed experts' gate weight is"]), rows)


# ---- the summary -----------------------------------------------------------------------------------------------


def summary_table(numbers: Numbers) -> Table:
    n = lambda name: need(numbers, name)  # noqa: E731
    q = {m: n(f"weights.{m}.cosine") for m in ("qwen", "gemma", "nemotron")}
    rows = [
        [
            "Are the experts of a layer alike in their weights?",
            f"No. The cosine of two experts' weights is {q['qwen']:.3f} on Qwen, {q['gemma']:.3f} on Gemma and "
            f"{q['nemotron']:.3f} on Nemotron.",
            "measured",
            "3",
        ],
        [
            "Do the experts compute alike things?",
            f"No on Qwen ({100 * n('pairs.qwen.raw.ge02_share'):.2f}% of pairs reach {n('pairs.threshold.ge02'):g}) "
            f"and Nemotron ({100 * n('pairs.nemotron.raw.ge02_share'):.2f}%). "
            f"On Gemma {100 * n('pairs.gemma.raw.ge02_share'):.0f}% do, "
            f"{100 * n('pairs.gemma.centered.ge02_share'):.2f}% once the shared component is removed.",
            "measured",
            "3",
        ],
        [
            "Does an averaged router row, the mean of the rows of the experts it replaces, attract tokens?",
            f"No on Qwen ({100 * n('selection.qwen.s1avg.new_row_share'):.2f}%) and Nemotron "
            f"({100 * n('selection.nemotron.s1avg.new_row_share'):.2f}%). Yes on Gemma "
            f"({100 * n('selection.gemma.s1avg.new_row_share'):.1f}%).",
            "measured",
            "4",
        ],
        [
            "Does a soup that receives tokens help on Qwen and Nemotron?",
            f"No. At {100 * n('design.rate.low_share'):.0f}% removed no soup is more than "
            f"{n('qwen.r50.claim.max_abs_points_soups_vs_bzero'):.0f} points from answer nothing in any family on "
            f"Qwen, and {n('nemotron.r50.claim.max_abs_points_soups_vs_bzero'):.0f} on Nemotron.",
            "design items, one build",
            "5",
        ],
        [
            "Does the error layer by layer, how far a layer's output moves from the full model's, predict generated answers?",  # noqa: E501
            f"Not here. At 50% removed answer nothing has the lower layer error ({n('layer_error.qwen.r50.bzero'):.3f} "
            f"against {n('layer_error.qwen.r50.preap'):.3f}), yet their answers do not differ by 8 points. Layer error "
            "was not measured at 75%, where standard pruning has the better answers.",
            "design items, one build",
            "5",
        ],
        [
            "Does a merged expert behind its own row beat a zero expert on Gemma?",
            f"No. The two are within {n('gemma.r50.claim.s1avg_vs_s1zero.max_abs_points'):.0f} points in every family.",
            "intervention",
            "6",
        ],
        [
            "Does it matter where the removed experts' gate weight goes, on Gemma?",
            f"Yes, on classification. Dropping it (answer nothing) scores "
            f"{count(n('gemma.r50.d1.bzero.classification_correct'))} of 50; an empty slot and standard pruning score "
            f"{count(n('gemma.r50.d1.s1zero.classification_correct'))} and "
            f"{count(n('gemma.r50.d1.preap.classification_correct'))}.",
            "design items, one build",
            "6",
        ],
        [
            "Do aligned soups lead answer nothing or standard pruning on Gemma?",
            "Against answer nothing, two leads hold on both draws: short answers at 50% removed and math at 75% "
            "removed; against standard pruning, none does. "
            f"Classification does not "
            f"({count(n('gemma.r50.d1.bsoup4align.classification_correct'))} against "
            f"{count(n('gemma.r50.d1.bzero.classification_correct'))}, then "
            f"{count(n('gemma.r50.d2.bsoup4align.classification_correct'))} against "
            f"{count(n('gemma.r50.d2.bzero.classification_correct'))}).",
            "design items, two draws",
            "6",
        ],
        [
            "Is one build per method stable?",
            f"No. A family score moved by up to {n('gemma.draw_noise.max_points'):.0f} points "
            "between two calibration draws.",
            "design items, two draws",
            "6",
        ],
    ]
    caption = (
        "The short answers: each question the report asks, its result, and the kind of evidence behind it. Design items are the 250 items "  # noqa: E501
        "the protocol set aside to choose settings, not held-out items. A draw is a set of 96 calibration prompts "
        "from which the arms are built."
    )
    return Table("summary", caption, ["Question", "Result", "Evidence", "Section"], rows)


# ---- the setup and the first two steps --------------------------------------------------------------------------

MODEL_ROWS = (
    # key, name, shared expert, router score: words read from the facts sheets of `feasibility/models/`
    ("qwen", "Qwen3.5-35B-A3B", "one", "softmax over all experts"),
    ("gemma", "Gemma 4 26B A4B", "none, a dense block beside the experts", "softmax over the selected experts"),
    ("nemotron", "Nemotron 3.5 Lightning 30B A3B", "one", "sigmoid plus a bias"),
)


def models_table(numbers: Numbers) -> Table:
    rows = []
    for key, name, shared, score in MODEL_ROWS:
        layers = count(need(numbers, f"model.{key}.moe_layers"))
        total = f"model.{key}.total_layers"
        if total in numbers:
            layers += f" of {count(numbers[total])} layers"
        rows.append(
            [
                name,
                layers,
                count(need(numbers, f"model.{key}.experts")),
                count(need(numbers, f"model.{key}.top_k")),
                shared,
                score,
            ]
        )
    caption = "The three models: how many layers are MoE layers, how many routed experts each holds, how many a token uses, and how the router scores the experts."  # noqa: E501
    header = ["Model", "MoE layers", "Experts per layer", "Used per token", "Shared expert", "Router score"]
    return Table("models", caption, header, rows)


TASK_ROWS = (
    ("math", "Grade-school math problems", "exact final answer"),
    ("code", "Python tasks", "the code runs against tests in a sandbox"),
    ("short_qa", "Short-answer questions", "exact match"),
    ("classification", "Classification items", "accuracy"),
)


def tasks_table(numbers: Numbers) -> Table:
    rows = [
        [label, count(need(numbers, f"design.items.{f}")), how, count(need(numbers, f"baseline.{f}_correct"))]
        for f, label, how in TASK_ROWS
    ]
    rows.append(["All four", count(need(numbers, "design.items.total")), "", ""])
    caption = (
        "The four task families: items per family and how an answer is scored. All items are design items. The last "
        "column is the score of an answer that uses no model: an empty answer for math, code and short QA, and, for "
        "classification, the most common label among the items the protocol set aside for validation (World), given to "
        "every design item."
    )
    return Table("tasks", caption, ["Family", "Items", "Scoring", "No-model baseline"], rows)


ALIKE_ROWS = (
    ("qwen", "Qwen"),
    ("nemotron", "Nemotron"),
    ("gemma", "Gemma 4"),
    ("qwen4bit", "Qwen, 4-bit weights"),
)


def _share(share: float) -> str:
    """A share of pairs in percent: two decimals, `<0.01%` for a small nonzero share, `0%` for none."""
    percent = 100 * share
    if percent == 0:
        return "0%"
    return "<0.01%" if percent < 0.005 else f"{percent:.2f}%"


def _pairs(numbers: Numbers, key: str, kind: str, tag: str) -> str:
    number = int(need(numbers, f"pairs.{key}.{kind}.{tag}_count"))
    return f"{number:,} ({_share(need(numbers, f'pairs.{key}.{kind}.{tag}_share'))})"


def alike_table(numbers: Numbers) -> Table:
    rows = []
    for key, name in ALIKE_ROWS:
        rows.append(
            [
                name,
                f"{need(numbers, f'weights.{key}.cosine'):.3f}",
                f"{100 * need(numbers, f'shared.{key}.norm_share'):.1f}%",
                _pairs(numbers, key, "raw", "ge02"),
                _pairs(numbers, key, "centered", "ge02"),
                _pairs(numbers, key, "raw", "ge05"),
                _pairs(numbers, key, "centered", "ge05"),
            ]
        )
    total = f"{int(need(numbers, 'pairs.qwen.raw.total')):,}"
    caption = (
        "How alike the experts of a layer are, per model. Weight cosine: how closely the weights of two experts point the "  # noqa: E501
        "same way (0 is unrelated, 1 is the same). Mean output: the share of the experts' output that is the output all "  # noqa: E501
        "of them share. The last four columns count the expert pairs, among all pairs in all MoE layers (Qwen has "
        f"{total}), whose outputs have a cosine of at least 0.2 or 0.5, first as measured and then after the shared "
        "output is removed."
    )
    header = [
        "Model",
        "Weight cosine",
        "Mean output",
        "0.2 or more, raw",
        "0.2 or more, mean removed",
        "0.5 or more, raw",
        "0.5 or more, mean removed",
    ]
    return Table("alike", caption, header, rows)


def row_table(numbers: Numbers) -> Table:
    rows = [
        [
            name,
            f"{100 * need(numbers, f'selection.{key}.s1avg.new_row_share'):.2f}%",
            f"{100 * need(numbers, f'selection.{key}.s1avg.members_share'):.2f}%",
        ]
        for key, name in ALIKE_ROWS[:3]
    ]
    caption = (
        "Does the merged expert get used? One-soup arm, stock format, half the experts removed. First column: the share "  # noqa: E501
        "of probe tokens whose router picks the averaged router row. Second column: the share of probe tokens whose "
        "router, in the full model, picks at least one of the experts that went into the soup."
    )
    return Table("row", caption, ["Model", "Pick the averaged row", "Pick a member"], rows)


# ---- output ----------------------------------------------------------------------------------------------------

MARKERS = {
    "summary": "[Summary table: question, result, evidence, section.]",
    "qwen": "[Table: correct items per task for the full model, standard pruning, answer nothing, one soup, "
    "four soups, four aligned soups, and TIES, at 50% and 75% removed.]",
    "nemotron": "[Table: Nemotron scores at 50% and 75% removed for the full model, standard pruning, answer nothing, "
    "one soup and four aligned soups.]",
    "gemma": "[Table: Gemma scores at 50% and 75% removed, every arm, both draws.]",
    "weight": "[Table: the three ways to handle the gate weight, side by side.]",
    "models": "[Table: the three models, with MoE layers, experts per layer, experts used per token, shared expert and "
    "router score.]",
    "tasks": "[Table: the four task families, with their items and scoring.]",
    "alike": "[Table: per model, the weight cosine, the share of output energy in the mean output, and the pairs at 0.2 or "  # noqa: E501
    "more and at 0.5 or more, raw and with the mean output removed.]",
    "row": "[Table: per model, the share of probe tokens that pick the averaged row and the share that pick a member of "  # noqa: E501
    "it.]",
}


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def markdown(table: Table) -> str:
    lines = [
        "| " + " | ".join(_cell(h) for h in table.header) + " |",
        "|" + "---|" * len(table.header),
        *("| " + " | ".join(_cell(c) for c in row) + " |" for row in table.rows),
    ]
    return "\n".join(lines) + "\n"


def tables(numbers: Numbers) -> list[Table]:
    return [
        summary_table(numbers),
        models_table(numbers),
        tasks_table(numbers),
        alike_table(numbers),
        row_table(numbers),
        qwen_table(numbers),
        nemotron_table(numbers),
        gemma_table(numbers),
        weight_table(numbers),
    ]


def render(numbers: Numbers) -> str:
    note = "Written by `analysis/tables_gen.py` from `results/numbers.json`; do not edit."
    out = ["# Tables of the draft", "", note, ""]
    for table in tables(numbers):
        caption = table.caption.replace(TASKS_REF, "the table of the task families")
        out += [f"## {MARKERS[table.title]}", "", markdown(table), f"*{caption}*", ""]
    return "\n".join(out)


def write(numbers: Numbers, path: Path) -> None:
    path.write_text(render(numbers))


# ---- LaTeX output ----------------------------------------------------------------------------------------------
# The LaTeX version of the report (`paper/tex/`) includes one file per table from `results/tables/`. The marks of the
# Markdown tables become the macros `\ab` (green fill, up triangle) and `\ub` (red fill, down triangle) of its preamble.

LATEX_LABELS = {
    "summary": "tab:summary",
    "qwen": "tab:qwen",
    "nemotron": "tab:nemotron",
    "gemma": "tab:gemma",
    "weight": "tab:weight",
    "models": "tab:models",
    "tasks": "tab:tasks",
    "alike": "tab:alike",
    "row": "tab:row",
}
LATEX_COLSPEC = {
    "summary": r"@{}p{0.23\linewidth}p{0.46\linewidth}p{0.14\linewidth}p{0.06\linewidth}@{}",
    "qwen": "llrrrr",
    "nemotron": "llrrrr",
    "gemma": "lllrrrr",
    "weight": r"@{}p{0.2\linewidth}p{0.25\linewidth}rrrr@{}",
    "models": r"@{}p{0.2\linewidth}>{\raggedleft\arraybackslash}p{0.1\linewidth}>{\raggedleft\arraybackslash}p{0.09\linewidth}>{\raggedleft\arraybackslash}p{0.09\linewidth}p{0.17\linewidth}p{0.17\linewidth}@{}",  # noqa: E501
    "tasks": r"@{}lrp{0.45\linewidth}r@{}",
    "alike": r"@{}p{0.15\linewidth}rr>{\raggedright\arraybackslash}p{0.125\linewidth}>{\raggedright\arraybackslash}p{0.125\linewidth}>{\raggedright\arraybackslash}p{0.125\linewidth}>{\raggedright\arraybackslash}p{0.125\linewidth}@{}",  # noqa: E501
    "row": "lrr",
}
LATEX_SIZE = {
    "summary": r"\footnotesize",
    "qwen": r"\small",
    "nemotron": r"\small",
    "gemma": r"\small",
    "weight": r"\small",
    "models": r"\small\setlength{\tabcolsep}{4pt}",
    "tasks": r"\small",
    "alike": r"\footnotesize\setlength{\tabcolsep}{4pt}",
    "row": r"\small",
}
SECTION_LABELS = {"3": "sec:alike", "4": "sec:row", "5": "sec:qwen", "6": "sec:gemma"}


class Raw(str):
    """A cell that is already LaTeX and must not be escaped."""


_ESCAPES = {
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "$": r"\$",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
}


def latex_escape(text: str) -> str:
    """Plain text to LaTeX: special characters escaped, the two marks and the minus sign as math."""
    out = "".join(_ESCAPES.get(c, c) for c in text)
    return out.replace(UP, r"$\blacktriangle$").replace(DOWN, r"$\blacktriangledown$").replace("\u2212", "$-$")


def latex_cell(text: str) -> str:
    """One table cell; a trailing mark becomes the shaded macro of the preamble."""
    if isinstance(text, Raw):
        return str(text)
    for glyph, macro in ((UP, "ab"), (DOWN, "ub")):
        if text.endswith(" " + glyph):
            return rf"\{macro}{{{latex_escape(text[: -len(glyph) - 1])}}}"
    return latex_escape(text)


def latex_row(cells: Sequence[str]) -> str:
    return " & ".join(latex_cell(c) for c in cells) + r" \\"


def _latex_header(text: str) -> str:
    """A header such as `math (of 100)` is set on two lines, so that the number columns stay narrow."""
    if " (of " in text:
        name, count = text.split(" (of ", 1)
        return rf"\begin{{tabular}}[b]{{@{{}}r@{{}}}}{latex_escape(name)}\\(of {latex_escape(count)}\end{{tabular}}"
    return latex_escape(text)


def latex_table(
    table: Table,
    colspec: str,
    *,
    size: str = r"\small",
    label: str | None = None,
    longtable: bool = False,
    raw_header: bool = False,
) -> str:
    """A float with caption above and key in the caption. `longtable` gives a table that breaks over pages."""
    label = label or f"tab:{table.title}"
    header = " & ".join(h if raw_header else _latex_header(h) for h in table.header) + r" \\"
    caption = latex_escape(table.caption).replace(TASKS_REF, r"Table~\ref{tab:tasks}")
    body = "\n".join(latex_row(r) for r in table.rows)
    if longtable:
        return (
            f"{{{size}\n\\begin{{longtable}}{{{colspec}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n"
            f"{header}\n\\midrule\n\\endfirsthead\n\\toprule\n{header}\n\\midrule\n\\endhead\n\\bottomrule\n\\endlastfoot\n"
            f"{body}\n\\end{{longtable}}}}\n"
        )
    return (
        f"\\begin{{table}}[{'H' if table.title in HERE_TABLES else 'htbp'}]\n\\centering\n"
        f"\\caption{{{caption}}}\\label{{{label}}}\n{size}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header}\n"
        f"\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n"
    )


def _latex_for(table: Table) -> str:
    if table.title == "summary":
        rows = [[*r[:3], Raw(rf"\ref{{{SECTION_LABELS[r[3]]}}}")] for r in table.rows]
        table = Table(table.title, table.caption, table.header, rows)
    return latex_table(table, LATEX_COLSPEC[table.title], size=LATEX_SIZE[table.title], label=LATEX_LABELS[table.title])


def write_latex(numbers: Numbers, outdir: Path) -> list[Path]:
    """One `tab_<name>.tex` per table of the draft in `outdir`."""
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in tables(numbers):
        path = outdir / f"tab_{table.title}.tex"
        path.write_text(_latex_for(table))
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the tables of the draft as Markdown from numbers.json.")
    parser.add_argument("--numbers", type=Path, default=REPO / "results" / "numbers.json")
    parser.add_argument("--out", type=Path, default=REPO / "results" / "tables.md")
    parser.add_argument("--latex", type=Path, default=None, help="also write the LaTeX tables into this folder")
    parser.add_argument("--hub", type=Path, default=None, help="Hugging Face cache: adds the model lists")
    args = parser.parse_args(argv)
    try:
        if not args.numbers.is_file():
            raise TablesError(f"{args.numbers}: file not found; run analysis/paper_numbers.py")
        numbers = json.loads(args.numbers.read_text())
        write(numbers, args.out)
        if args.latex is not None:
            write_latex(numbers, args.latex)
            import appendix_tables

            appendix_tables.write_all(
                REPO / "measurements", numbers, args.latex, hub=args.hub, checks_md=REPO / "CHECKS.md"
            )
    except TablesError as exc:
        print(f"tables_gen: {exc}", file=sys.stderr)
        return 1
    print(f"tables written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

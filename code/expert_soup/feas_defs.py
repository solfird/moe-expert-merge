"""Definitions of the feasibility look (amendment A0.17): one sentence per statistic, the arms, the controls.

The sentences are the single source of the definitions. `expert_soup/feasibility.py` repeats them word for word in its
module docstring (a test compares the two) and `expert_soup/feas_render.py` prints them in the header of each summary,
so that a reader of the summary knows what each column means without the code.
"""

from __future__ import annotations


class FeasibilityError(ValueError):
    """An input or a request of the feasibility look that cannot be used as it is. The message names the item."""


QUANTILES = (5, 25, 50, 75, 95)
ENTROPY_GUIDELINE = 0.85  # the soft guideline of arXiv 2609.04453 (notes/2609.04453-mesa-over-dispersed-routing.md)
SPEARMAN_AMAZON = 0.988  # PROTOCOL section 1, R1 (a): Amazon, pooled over layers, Qwen3.5-122B
LAYER_GROUP_SIZE = 8  # "first 8" and "last 8" layers of the summaries

LEVEL0_DEFINITIONS: dict[str, str] = {
    "distribution": (
        "Every distribution is shown as its 5th, 25th, 50th, 75th and 95th percentiles (linear interpolation "
        "between order statistics) and its mean."
    ),
    "ratio": (
        "Difference ratio (A0.9 a): for one expert of a layer, the norm of its weights minus the mean of the layer's "
        "experts, divided by the norm of its own weights, with norms taken over all entries of gate_up_proj, of "
        "down_proj, or of both together, in float32."
    ),
    "agreement": (
        "Sign agreement (A0.9 b): for two experts of a layer, the share of weight entries where their two "
        "differences from the layer mean have the same sign, over all pairs of experts of the layer and over the "
        "entries of gate_up_proj, of down_proj, or of both; an entry where both differences are exactly zero counts "
        "as agreement and an entry where only one of them is zero counts as disagreement."
    ),
    "cosine": (
        "Weight cosine: the cosine between the flattened weights of two experts of a layer, over all pairs of "
        "experts of the layer and over the entries of gate_up_proj, of down_proj, or of both."
    ),
    "mean_expert": (
        "Mean-expert ratio: the norm of the layer's mean expert divided by the mean of the norms of the layer's "
        "experts, where a value far below 1 means that the experts cancel in the mean."
    ),
    "alignment": (
        "Weight-matched alignment (not the probe alignment of A0.3): the hidden units of each expert are permuted "
        "by the Hungarian assignment that maximizes the summed Pearson correlation, between those units and the "
        "units of the reference expert, of the unit's input weights (its gate row followed by its up row, 2 x "
        "hidden size entries), after which the difference ratio, the sign agreement and the weight cosine are "
        "recomputed with the mean taken over the permuted experts."
    ),
    "matched_correlation": (
        "Matched correlation: for one expert, the mean over its hidden units of the Pearson correlation between a "
        "unit and the reference-expert unit it is paired with, before matching (unit u with unit u) and after "
        "matching."
    ),
}

LEVEL1_DEFINITIONS: dict[str, str] = {
    "distribution": LEVEL0_DEFINITIONS["distribution"],
    "layer_error": (
        "Layer error: for one layer, one arm and one rate, the mean over probe tokens of the norm of the difference "
        "between the arm's routed output and the full layer's routed output, divided by the norm of the full "
        "layer's routed output, in float32 on the hidden states that the full model feeds to that layer."
    ),
    "layer_cosine": (
        "Layer cosine: the mean over probe tokens of the cosine between the arm's routed output and the full "
        "layer's routed output, taken as 0 for a token on which the arm's routed output is the zero vector."
    ),
    "gate_share": (
        "Removed gate share: the sum over probe tokens of the top-8 gates that the original router gives to the "
        "experts removed at that rate by the REAP kept set, divided by the sum of all top-8 gates (one per probe "
        "token)."
    ),
    "selection_share": (
        "Removed selection share: the number of top-8 selections of the probe tokens that go to the removed "
        "experts, divided by the number of selections (8 times the number of probe tokens)."
    ),
    "pair_cosine": (
        "Expert-output cosine (A0.9 d): the cosine between the outputs of two experts of a layer on the probe "
        "hidden states, averaged over probe tokens (the A0.3 similarity), shown as a distribution over pairs; "
        "within counts the pairs of removed experts in the same soup group of S4-avg or of B-soup4, across counts "
        "the pairs of removed experts in different groups."
    ),
    "spearman": (
        "Spearman agreement (R1 a): the Spearman rank correlation, with average ranks for ties, between the REAP "
        "score of each expert and the diagonal of HOPE's F matrix, over the experts of one layer, and pooled over "
        "all experts of all layers taken together."
    ),
    "entropy_ratio": (
        "Routing entropy ratio (arXiv 2609.04453): the mean over probe tokens of the Shannon entropy, in bits, of "
        "the router's softmax over all experts, divided by log2 of the number of experts."
    ),
    "beats": (
        "Beats count: the number of layers in which the layer error of a soup arm is lower than the layer error of "
        "P-REAP, and lower than the layer error of its control arm or arms."
    ),
}

# Column order of the Level 1 tables (A0.17 item ii).
ARMS_LEVEL1 = (
    "P-REAP", "B-zero", "B-const", "B-rep4", "B-soup1", "B-soup4", "S1-avg", "S1-rep", "S4-avg", "S4-rep", "S4-align",
)  # fmt: skip
STOCK_ARMS = ("P-REAP", "S1-avg", "S1-rep", "S4-avg", "S4-rep", "S4-align")
REDIRECT_ARMS = ("B-zero", "B-const", "B-rep4", "B-soup1", "B-soup4")
SOUP_ARMS = ("S1-avg", "S4-avg", "S4-align", "B-soup1", "B-soup4")

# The control arms of each soup arm. A0.2 names S1-rep and S4-rep as the controls of the stock soups ("a win that
# comes from routing"); section 11 names B-const against B-soup ("do merged weights add anything over a constant");
# A0.2 has B-rep4 as the best member of a group, unchanged. The protocol assigns no control to S4-align and none to
# B-soup1 beyond these readings, so the mapping is a choice of this tool, recorded in the Level 1 file.
CONTROLS: dict[str, tuple[str, ...]] = {
    "S1-avg": ("S1-rep",),
    "S4-avg": ("S4-rep",),
    "S4-align": ("S4-rep",),
    "B-soup1": ("B-const",),
    "B-soup4": ("B-rep4", "B-const"),
}

ARM_DEFINITIONS: dict[str, str] = {
    "P-REAP": (
        "the N experts with the best REAP score stay and the others are deleted; stock format, so the router "
        "keeps N rows, and the top-8 of the softmax over those rows gets its gates divided by their sum"
    ),
    "S1-avg": (
        "N-1 experts by REAP score plus one soup, the uniform average of all removed experts, behind one new "
        "router row; stock format"
    ),
    "S1-rep": ("as S1-avg with the best-REAP removed expert, unchanged, in place of the soup; same new router row"),
    "S4-avg": (
        "N-4 experts by REAP score plus four soups, one per group of removed experts (average-linkage clustering "
        "of the probe similarity), uniform average, each behind a new router row; stock format"
    ),
    "S4-rep": "as S4-avg with the best-REAP member of each group, unchanged; same new router rows",
    "S4-align": (
        "as S4-avg after the hidden units of each member are matched to those of the group's best member on the "
        "probe (Hungarian assignment of activation correlations)"
    ),
    "B-zero": (
        "the P-REAP kept set with the original router over all rows: a selected removed expert adds nothing and "
        "the gates are not renormalized"
    ),
    "B-const": (
        "as B-zero, and a selected removed expert adds its gate times its constant, its mean output over the "
        "calibration tokens that selected it"
    ),
    "B-rep4": (
        "as B-zero, and a selected removed expert is answered by the best-REAP member of its group (four groups "
        "of the removed set), unchanged, with the sum of the gates that point to the group"
    ),
    "B-soup1": (
        "as B-zero, and all removed experts are answered by one soup, the uniform average of the removed experts, "
        "with the sum of the selected gates"
    ),
    "B-soup4": "as B-rep4 with the uniform-average soup of the group in place of its best member",
}

READING_RULE = (
    'Level 1 measures a surrogate. A lower layer error for soups than for pruning is called "encouraging". '
    'A higher one is called "discouraging". Neither is called a result. (A0.17)'
)
CAVEAT = (
    "The probe hidden states come from the full model, so the error is measured one layer at a time with correct "
    "inputs; the accumulation of error across layers is not measured."
)

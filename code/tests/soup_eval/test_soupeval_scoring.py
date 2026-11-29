"""Scoring per family (PROTOCOL section 4, A0.6) with the normalization of the earlier study, and format failures."""

from __future__ import annotations

from typing import ClassVar

import pytest

from soup_eval import formats, scoring


class TestMath:
    def test_exact_match_on_the_final_number(self) -> None:
        assert scoring.score_math("so 3 + 4 = 7. The answer is 7.", "7").score == 1
        assert scoring.score_math("The answer is 8.", "7").score == 0

    def test_the_last_number_of_the_text_is_the_answer(self) -> None:
        assert scoring.gsm_answer("first 12, then 15, finally 20") == "20"
        assert scoring.score_math("it is 7, no wait 9", "7").score == 0

    def test_commas_dollar_signs_and_trailing_dots(self) -> None:
        assert scoring.gsm_answer("The answer is $1,250.") == "1250"
        assert scoring.gsm_answer("so 3.50 dollars.") == "3.50"
        assert scoring.score_math("The answer is $1,250.", "1250").score == 1

    def test_numeric_equality_not_string_equality(self) -> None:
        assert scoring.score_math("The answer is 7.0.", "7").score == 1
        assert scoring.score_math("The answer is 18.50", "18.5").score == 1

    def test_negative_numbers(self) -> None:
        assert scoring.gsm_answer("the change is -4") == "-4"
        assert scoring.score_math("The answer is -4.", "-4").score == 1

    def test_gold_is_the_number_after_the_hash_marks(self) -> None:
        assert scoring.gsm_gold("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 1,072") == "1072"

    def test_no_number_is_unparseable_and_scores_zero(self) -> None:
        got = scoring.score_math("I do not know.", "7")
        assert (got.score, got.unparseable) == (0, True)
        assert scoring.score_math("The answer is 7.", "7").unparseable is False


class TestShortQA:
    def test_normalization_drops_case_punctuation_articles(self) -> None:
        assert scoring.norm("The  Denver Broncos!") == "denver broncos"
        assert scoring.norm("An apple, a day") == "apple day"

    def test_exact_match_and_f1(self) -> None:
        got = scoring.score_short_qa("Denver Broncos", ["Denver Broncos", "Broncos"])
        assert (got.score, got.aux) == (1, {"em": 1, "f1": 1.0})

    def test_best_over_the_references(self) -> None:
        got = scoring.score_short_qa("Broncos", ["Denver Broncos", "Broncos"])
        assert got.aux == {"em": 1, "f1": 1.0}

    def test_partial_overlap_gives_f1_but_no_em(self) -> None:
        got = scoring.score_short_qa("Denver", ["Denver Broncos"])
        assert got.score == 0
        assert got.aux["em"] == 0
        assert got.aux["f1"] == pytest.approx(2 * 1.0 * 0.5 / 1.5)

    def test_no_overlap_is_zero(self) -> None:
        got = scoring.score_short_qa("Paris", ["Denver Broncos"])
        assert (got.score, got.aux) == (0, {"em": 0, "f1": 0.0})

    def test_score_equals_em(self) -> None:
        for out in ("Denver Broncos", "Denver", "x"):
            got = scoring.score_short_qa(out, ["Denver Broncos"])
            assert got.score == got.aux["em"]

    def test_short_qa_is_never_unparseable(self) -> None:
        assert scoring.score_short_qa("anything", ["x"]).unparseable is False

    def test_f1_of_an_empty_prediction_is_zero(self) -> None:
        assert scoring.f1("", "Denver Broncos") == 0.0


class TestClassification:
    @pytest.mark.parametrize(
        ("text", "label"),
        [("Sports", 1), ("World", 0), ("business", 2), ("Sci/Tech", 3), ("It is about technology", 3), ("science", 3)],
    )
    def test_label_parser_and_accuracy(self, text: str, label: int) -> None:
        assert scoring.score_classification(text, label).score == 1

    def test_wrong_label(self) -> None:
        assert scoring.score_classification("Sports", 0).score == 0

    @pytest.mark.parametrize("text", ["", "I cannot tell.", "World or Sports", "Business and Sci/Tech news"])
    def test_zero_or_several_labels_is_unparseable(self, text: str) -> None:
        got = scoring.score_classification(text, 0)
        assert (got.score, got.unparseable) == (0, True)

    def test_label_names(self) -> None:
        assert scoring.LABELS == ["World", "Sports", "Business", "Sci/Tech"]
        assert scoring.label_of("Sports") == "Sports"
        assert scoring.label_of("nothing here") is None


class TestSummary:
    def test_pending_until_the_jury_votes(self) -> None:
        got = scoring.score_summary()
        assert (got.score, got.aux, got.unparseable) == (None, {}, False)


class TestFinalize:
    """A0.15: an empty or unparseable answer scores 0; a cut or repeated answer keeps the score its metric gives."""

    NO: ClassVar[dict[str, bool]] = {"empty": False, "cut": False, "repeat": False, "unparseable": False}

    @pytest.mark.parametrize("flag", ["empty", "unparseable"])
    @pytest.mark.parametrize("family", ["math", "code", "classification"])
    def test_empty_and_unparseable_zero_the_score(self, family: str, flag: str) -> None:
        score, aux = scoring.finalize(family, scoring.Scored(1, {}, False), {**self.NO, flag: True})
        assert (score, aux) == (0, {})

    @pytest.mark.parametrize("flag", ["cut", "repeat"])
    @pytest.mark.parametrize("family", ["math", "code", "classification"])
    def test_cut_and_repeat_keep_the_score_the_metric_gives(self, family: str, flag: str) -> None:
        assert scoring.finalize(family, scoring.Scored(1, {}, False), {**self.NO, flag: True}) == (1, {})
        assert scoring.finalize(family, scoring.Scored(0, {}, False), {**self.NO, flag: True}) == (0, {})

    def test_cut_and_repeat_together_still_keep_it(self) -> None:
        flags = {**self.NO, "cut": True, "repeat": True}
        assert scoring.finalize("math", scoring.Scored(1, {}, False), flags) == (1, {})

    @pytest.mark.parametrize("flag", ["empty", "unparseable"])
    def test_an_empty_summary_is_zero_not_pending(self, flag: str) -> None:
        assert scoring.finalize("summary", scoring.score_summary(), {**self.NO, flag: True}) == (0, {})

    @pytest.mark.parametrize("flag", ["cut", "repeat"])
    def test_a_cut_or_repeated_summary_waits_for_the_jury(self, flag: str) -> None:
        assert scoring.finalize("summary", scoring.score_summary(), {**self.NO, flag: True}) == (None, {})

    def test_a_clean_summary_stays_pending(self) -> None:
        assert scoring.finalize("summary", scoring.score_summary(), self.NO) == (None, {})

    @pytest.mark.parametrize("flag", ["empty", "unparseable"])
    def test_short_qa_zeroes_both_em_and_f1_only_for_an_empty_answer(self, flag: str) -> None:
        raw = scoring.Scored(1, {"em": 1, "f1": 1.0}, False)
        assert scoring.finalize("short_qa", raw, {**self.NO, flag: True}) == (0, {"em": 0, "f1": 0.0})

    @pytest.mark.parametrize("flag", ["cut", "repeat"])
    def test_short_qa_keeps_em_and_f1_for_a_cut_or_repeated_answer(self, flag: str) -> None:
        raw = scoring.Scored(0, {"em": 0, "f1": 0.5}, False)
        assert scoring.finalize("short_qa", raw, {**self.NO, flag: True}) == (0, {"em": 0, "f1": 0.5})

    def test_a_clean_answer_keeps_its_score(self) -> None:
        raw = scoring.Scored(1, {"em": 1, "f1": 1.0}, False)
        assert scoring.finalize("short_qa", raw, self.NO) == (1, {"em": 1, "f1": 1.0})
        assert scoring.finalize("math", scoring.Scored(1, {}, False), self.NO) == (1, {})
        assert scoring.finalize("math", scoring.Scored(0, {}, False), self.NO) == (0, {})

    def test_the_rule_covers_all_five_families_and_two_flags(self) -> None:
        assert scoring.ZERO_ON_FORMAT_FAILURE == ("summary", "math", "code", "short_qa", "classification")
        assert scoring.ZEROING_FLAGS == ("empty", "unparseable")


class TestFormatFlags:
    def test_clean_answer(self) -> None:
        flags = formats.format_flags(output="The answer is 4.", token_ids=list(range(9)), limit=512, unparseable=False)
        assert flags == {"empty": False, "cut": False, "repeat": False, "unparseable": False}

    def test_empty_answer(self) -> None:
        assert formats.format_flags(output="", token_ids=[], limit=8, unparseable=False)["empty"] is True

    def test_blank_text_is_empty(self) -> None:
        assert formats.format_flags(output=" \n\t ", token_ids=[5, 6], limit=8, unparseable=False)["empty"] is True

    def test_tokens_with_text_are_not_empty(self) -> None:
        assert formats.format_flags(output="x", token_ids=[5], limit=8, unparseable=False)["empty"] is False

    def test_text_without_tokens_is_not_empty(self) -> None:
        """The No-model baselines have an answer and no generated token."""
        assert formats.format_flags(output="Sports", token_ids=[], limit=8, unparseable=False)["empty"] is False

    def test_cut_means_the_limit_was_reached(self) -> None:
        ids = list(range(32))
        assert formats.format_flags(output="x", token_ids=ids, limit=32, unparseable=False)["cut"] is True
        assert formats.format_flags(output="x", token_ids=ids, limit=33, unparseable=False)["cut"] is False
        assert formats.format_flags(output="x", token_ids=ids[:31], limit=32, unparseable=False)["cut"] is False

    def test_unparseable_is_passed_through(self) -> None:
        assert formats.format_flags(output="x", token_ids=[1], limit=8, unparseable=True)["unparseable"] is True

    def test_the_four_keys(self) -> None:
        flags = formats.format_flags(output="x", token_ids=[1], limit=8, unparseable=False)
        assert tuple(flags) == ("empty", "cut", "repeat", "unparseable")


class TestRepeat:
    """The earlier rule (failures.py, is_loop): the last 24 tokens are one block of at most 12 tokens, repeated."""

    def test_constants(self) -> None:
        assert (formats.TAIL, formats.MAX_BLOCK) == (24, 12)

    def test_one_token_repeated(self) -> None:
        assert formats.is_loop([7] * 24) is True

    def test_a_block_of_twelve_repeated(self) -> None:
        block = list(range(100, 112))
        assert formats.is_loop(block * 2) is True

    def test_a_block_of_thirteen_is_not_found(self) -> None:
        assert formats.is_loop(list(range(13)) * 2) is False

    def test_the_loop_may_start_after_a_normal_beginning(self) -> None:
        assert formats.is_loop(list(range(50)) + [3, 4, 5] * 8) is True

    def test_fewer_than_24_tokens_never_loop(self) -> None:
        assert formats.is_loop([7] * 23) is False

    def test_a_loop_ending_one_token_early_is_not_a_loop(self) -> None:
        assert formats.is_loop([3, 4, 5] * 8 + [9]) is False

    def test_ordinary_text_is_not_a_loop(self) -> None:
        assert formats.is_loop(list(range(200))) is False

    def test_flag_uses_the_token_ids(self) -> None:
        flags = formats.format_flags(output="a a a", token_ids=[9] * 40, limit=512, unparseable=False)
        assert flags["repeat"] is True

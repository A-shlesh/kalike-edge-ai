"""Validator tests on passage 01 (photosynthesis)."""
from pathlib import Path

import pytest

from kalike.parse import Question
from kalike.validate import grounding_score, reminder_for, validate_quiz, validate_summary

PASSAGES = Path(__file__).resolve().parent.parent / "data" / "passages"
PASSAGE = (PASSAGES / "01.txt").read_text()

GOOD_SUMMARY = ("Plants make their own food. They need sunlight, water and carbon dioxide. "
                "Leaves turn these into a sugar called glucose. Oxygen goes out into the air.")
GOOD_QUIZ = [
    Question("recall", "What is the green pigment in leaves called?", "chlorophyll"),
    Question("fill_blank", "Carbon dioxide from the air enters the leaves through tiny pores called ____.", "stomata"),
    Question("true_false", "Plants are called producers because they make food.", "True"),
]


# ---------- summary ----------

def test_good_summary_passes():
    r = validate_summary(GOOD_SUMMARY, PASSAGE)
    assert r.passed, r.issues


def test_empty_summary():
    assert validate_summary("  ", PASSAGE).codes == ["empty"]


def test_too_few_and_too_many_sentences():
    assert "sentence_count" in validate_summary("Plants make food.", PASSAGE).codes
    assert "sentence_count" in validate_summary(" ".join(["Plants make food."] * 7), PASSAGE).codes


def test_long_sentence():
    long = "Plants " + "really " * 30 + "make food. Leaves are green."
    assert "long_sentence" in validate_summary(long, PASSAGE).codes


def test_copied_summary_fails():
    copied = ("Green plants make their own food. This process is called photosynthesis. "
              "Plants also need water and carbon dioxide.")
    r = validate_summary(copied, PASSAGE)
    assert "copied" in r.codes


def test_one_copied_sentence_is_allowed():
    s = "Green plants make their own food. They use sunlight. Leaves make glucose."
    assert validate_summary(s, PASSAGE).passed


# ---------- quiz ----------

def test_good_quiz_passes_with_high_grounding():
    r = validate_quiz(GOOD_QUIZ, PASSAGE)
    assert r.passed, r.issues
    assert len(r.grounding) == 3 and all(g >= 90 for g in r.grounding)


def test_wrong_count():
    assert "count" in validate_quiz(GOOD_QUIZ[:2], PASSAGE).codes


def test_single_type():
    qs = [Question("recall", f"What is fact number {i} here?", "chlorophyll") for i in range(3)]
    assert "types" in validate_quiz(qs, PASSAGE).codes


def test_missing_answer():
    qs = [GOOD_QUIZ[0], GOOD_QUIZ[1], Question("recall", "What do roots absorb from soil?", "")]
    assert "missing" in validate_quiz(qs, PASSAGE).codes


def test_question_too_short():
    qs = [GOOD_QUIZ[0], GOOD_QUIZ[1], Question("true_false", "True", "True")]
    assert "question_length" in validate_quiz(qs, PASSAGE).codes


def test_fill_blank_without_blank():
    qs = [GOOD_QUIZ[0], Question("fill_blank", "Leaves contain a green pigment called chlorophyll.", "chlorophyll"), GOOD_QUIZ[2]]
    assert "no_blank" in validate_quiz(qs, PASSAGE).codes


def test_whole_sentence_answer_too_long():
    ans = "Carbon dioxide from the air enters the leaves through tiny pores called stomata"
    qs = [Question("recall", "How does carbon dioxide get in?", ans), GOOD_QUIZ[1], GOOD_QUIZ[2]]
    assert "long_answer" in validate_quiz(qs, PASSAGE).codes


def test_duplicate_questions():
    qs = [GOOD_QUIZ[0], Question("recall", "What is the green pigment in leaves called??", "chlorophyll"), GOOD_QUIZ[2]]
    assert "duplicate" in validate_quiz(qs, PASSAGE).codes


def test_ungrounded_answer():
    qs = [Question("recall", "How long does the Moon take to go around the Earth?", "about 27 days"), GOOD_QUIZ[1], GOOD_QUIZ[2]]
    r = validate_quiz(qs, PASSAGE)
    assert "ungrounded" in r.codes and r.grounding[0] < 80


@pytest.mark.parametrize("answer,ok", [("stomata", True), ("Stomata.", True), ("roots", False), ("leaves", False)])
def test_fill_blank_answer_must_be_the_missing_word(answer, ok):
    # "roots" appears elsewhere in the passage and "leaves" elsewhere in the same sentence: both wrong.
    q = Question("fill_blank", "Carbon dioxide from the air enters the leaves through tiny pores called ____.", answer)
    assert (grounding_score(q, PASSAGE) >= 80) is ok


def test_fill_blank_phrase_answer():
    q = Question("fill_blank", "Plants use the energy of sunlight to make a simple sugar called ____.", "glucose")
    assert grounding_score(q, PASSAGE) >= 80


def test_false_statement_flagged_not_grounding_checked():
    qs = [GOOD_QUIZ[0], GOOD_QUIZ[1], Question("true_false", "Plants get their food from animals.", "False")]
    r = validate_quiz(qs, PASSAGE)
    assert "false_statement" in r.codes and "ungrounded" not in r.codes


def test_thresholds_from_config_are_used():
    qs = [Question("recall", "What do potatoes store a lot of?", "stored starch here"), GOOD_QUIZ[1], GOOD_QUIZ[2]]
    assert validate_quiz(qs, PASSAGE, {"grounding": 99.9}).passed is False
    assert validate_quiz(qs, PASSAGE, {"grounding": 50}).passed is True


def test_summary_sentence_with_invented_facts_is_unsupported():
    s = GOOD_SUMMARY + " Scientists in Europe won prizes for studying it last century."
    r = validate_summary(s, PASSAGE)
    assert "unsupported" in r.codes


def test_recall_must_be_a_question():
    qs = [Question("recall", "Leaves contain a green pigment called chlorophyll.", "chlorophyll"), GOOD_QUIZ[1], GOOD_QUIZ[2]]
    assert "question_form" in validate_quiz(qs, PASSAGE).codes


def test_pool_assembles_quiz_from_two_partial_attempts():
    from kalike.validate import QuestionPool
    bad = Question("recall", "How long does the Moon take to go around the Earth?", "about 27 days")
    pool = QuestionPool(PASSAGE)
    assert pool.add([GOOD_QUIZ[0], bad, Question("true_false", "Plants eat rocks.", "False")]) == 1
    assert pool.assemble() is None
    assert pool.add([GOOD_QUIZ[0], GOOD_QUIZ[1], GOOD_QUIZ[2]]) == 2   # the duplicate recall is not re-added
    quiz = pool.assemble()
    assert quiz == GOOD_QUIZ and validate_quiz(quiz, PASSAGE).passed and pool.batches == 2


def test_fill_blank_with_two_blanks_rejected():
    two = Question("fill_blank", "The word comes from two Greek words: ____ means light and ____ means putting together.",
                   "photo synthesis")
    assert "no_blank" in validate_quiz([GOOD_QUIZ[0], two, GOOD_QUIZ[2]], PASSAGE).codes


def test_same_answer_same_type_is_a_duplicate():
    a = Question("fill_blank", "Carbon dioxide enters through tiny pores called ____.", "stomata")
    b = Question("fill_blank", "Carbon dioxide from the air enters the leaves through tiny pores called ____.", "stomata")
    assert "duplicate" in validate_quiz([GOOD_QUIZ[0], a, b], PASSAGE).codes


def test_answer_that_repeats_the_question_is_rejected():
    # Real Llama output (passage 01): the answer should have been "photosynthesis".
    bad = Question("recall", "What is the process that plants make their own food?", "Green plants make their own food")
    assert "answer_in_question" in validate_quiz([bad, GOOD_QUIZ[1], GOOD_QUIZ[2]], PASSAGE).codes
    ok = Question("recall", "What is the process by which plants make their own food?", "photosynthesis")
    assert validate_quiz([ok, GOOD_QUIZ[1], GOOD_QUIZ[2]], PASSAGE).passed


def test_same_date_tested_twice_is_a_duplicate():
    p06 = (Path(__file__).resolve().parent.parent / "data" / "passages" / "06.txt").read_text()
    qs = [Question("recall", "What does a constitution describe?", "the powers of the government"),
          Question("true_false", "India became independent on 15 August 1947.", "True"),
          Question("recall", "What year did India become independent?", "1947")]
    assert "duplicate" in validate_quiz(qs, p06).codes


TORTURE = Path(__file__).resolve().parent / "torture"


@pytest.mark.parametrize("answer,ok", [("On 12 March 1930", False), ("8 August 1942", True)])
def test_recall_answer_must_come_from_the_sentences_the_question_is_about(answer, ok):
    # Real Qwen3-1.7B output (Phase 9): the Salt March date given for the Quit India Movement.
    p = (TORTURE / "t3_numbers_dates.txt").read_text()
    q = Question("recall", "When was the Quit India Movement launched?", answer)
    assert (grounding_score(q, p) >= 80) is ok


@pytest.mark.parametrize("passage,q,answer", [
    ("06", "What is the name of the group that was given the task of drafting the Constitution of India?",
     "Constituent Assembly"),
    ("t4", "What is one way to kill most germs in water?", "Boiling the water for at least one minute."),
    ("t8", "What is the price of rice at the market?", "52 a kilogram"),
])
def test_correct_recall_answers_still_pass(passage, q, answer):
    # These were wrongly rejected by the first version of the rule (found by scripts/compare_question_rules.py).
    path = (PASSAGES / f"{passage}.txt") if passage.isdigit() else next(TORTURE.glob(f"{passage}_*.txt"))
    assert grounding_score(Question("recall", q, answer), path.read_text()) >= 80


def test_true_false_must_be_a_statement():
    q = Question("true_false", "Does water help carry nutrients around the body?", "True")
    assert "statement_form" in validate_quiz([GOOD_QUIZ[0], GOOD_QUIZ[1], q], PASSAGE).codes


def test_true_false_with_a_blank_is_rejected():
    q = Question("true_false", "Plants are called ____ because they make food.", "True")
    assert "statement_form" in validate_quiz([GOOD_QUIZ[0], GOOD_QUIZ[1], q], PASSAGE).codes


def test_trivial_answer_rejected():
    q = Question("recall", "What is the first word of the passage?", "The")
    assert "trivial_answer" in validate_quiz([q, GOOD_QUIZ[1], GOOD_QUIZ[2]], PASSAGE).codes


@pytest.mark.parametrize("before,after", [
    (Question("fill_blank", "Carbon dioxide enters through tiny pores called stomata.", "stomata"),
     Question("fill_blank", "Carbon dioxide enters through tiny pores called ____.", "stomata")),
    (Question("recall", "What is the green pigment in leaves called", "chlorophyll"),
     Question("recall", "What is the green pigment in leaves called?", "chlorophyll")),
    (Question("recall", "Leaves contain chlorophyll.", "chlorophyll"),          # a statement: not repaired
     Question("recall", "Leaves contain chlorophyll.", "chlorophyll")),
    (Question("fill_blank", "Leaves are green.", "chlorophyll"),                 # answer not in text: not repaired
     Question("fill_blank", "Leaves are green.", "chlorophyll")),
    (Question("true_false", "Plants are called producers because they make food. ____", "True"),  # real Pi 5 case
     Question("true_false", "Plants are called producers because they make food.", "True")),
    (Question("true_false", "Plants are called ____ because they make food.", "True"),   # mid-sentence: not repaired
     Question("true_false", "Plants are called ____ because they make food.", "True")),
])
def test_repair_question(before, after):
    from kalike.validate import repair_question
    assert repair_question(before) == after


def test_pool_needs_two_types():
    from kalike.validate import QuestionPool
    pool = QuestionPool(PASSAGE)
    pool.add([Question("recall", "What is the green pigment in leaves called?", "chlorophyll"),
              Question("recall", "What do plants make that is called glucose?", "a simple sugar"),
              Question("recall", "What turns blue-black when starch is present?", "the iodine")])
    assert pool.assemble() is None


@pytest.mark.parametrize("codes,needle", [(["ungrounded"], "word for word"), (["long_sentence", "copied"], "15 words")])
def test_reminder_built_from_codes(codes, needle):
    from kalike.validate import ValidationReport
    r = ValidationReport(passed=False)
    for c in codes:
        r.add(c, c)
    assert needle in reminder_for(r)

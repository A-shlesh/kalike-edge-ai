"""Parser tests built from the kinds of broken output small models really produce."""
import json

import pytest

from kalike.parse import Question, clean_question, extract_json, parse_quiz
from kalike.prompts import EXAMPLE_QUIZ

GOOD = {
    "questions": [
        {"type": "recall", "q": "What do leaves contain?", "answer": "chlorophyll"},
        {"type": "fill_blank", "q": "Carbon dioxide enters through tiny pores called ____.", "answer": "stomata"},
        {"type": "true_false", "q": "Plants are called producers.", "answer": "True"},
    ]
}
GOOD_JSON = json.dumps(GOOD)
EXPECTED = [
    Question("recall", "What do leaves contain?", "chlorophyll"),
    Question("fill_blank", "Carbon dioxide enters through tiny pores called ____.", "stomata"),
    Question("true_false", "Plants are called producers.", "True"),
]


def qs(text):
    res = parse_quiz(text)
    assert res.error is None, res.error
    return res.questions


# 1
def test_clean_json():
    assert qs(GOOD_JSON) == EXPECTED


# 2
def test_code_fence_with_language():
    assert qs(f"```json\n{GOOD_JSON}\n```") == EXPECTED


# 3
def test_code_fence_without_language_and_chatter():
    assert qs(f"Sure! Here is your quiz:\n```\n{GOOD_JSON}\n```\nHope this helps!") == EXPECTED


# 4
def test_leading_chatter_no_fence():
    assert qs(f"Here is the quiz in JSON format:\n\n{GOOD_JSON}") == EXPECTED


# 5
def test_trailing_text_after_json():
    assert qs(f"{GOOD_JSON}\n\nNote: all answers are taken from the passage.") == EXPECTED


# 6
def test_single_quotes():
    text = (
        "{'questions': [{'type': 'recall', 'q': 'What do leaves contain?', 'answer': 'chlorophyll'}, "
        "{'type': 'fill_blank', 'q': 'Carbon dioxide enters through tiny pores called ____.', 'answer': 'stomata'}, "
        "{'type': 'true_false', 'q': 'Plants are called producers.', 'answer': 'True'}]}"
    )
    assert qs(text) == EXPECTED


# 7
def test_trailing_commas():
    text = GOOD_JSON.replace('"chlorophyll"}', '"chlorophyll",}').replace('"True"}]', '"True"},]')
    assert qs(text) == EXPECTED


# 8
def test_smart_quotes():
    text = GOOD_JSON.replace('"', "“", 1).replace('"', "”", 1)
    assert qs(text) == EXPECTED


# 9
def test_python_true_literal():
    text = "{'questions': [{'type': 'true_false', 'q': 'Plants are called producers.', 'answer': True}]}"
    assert qs(text) == [Question("true_false", "Plants are called producers.", "True")]


# 10
def test_json_boolean_answer():
    text = '{"questions": [{"type": "true_false", "q": "Roots absorb water.", "answer": false}]}'
    assert qs(text) == [Question("true_false", "Roots absorb water.", "False")]


# 11
def test_truncated_mid_question_keeps_complete_ones():
    cut = GOOD_JSON[: GOOD_JSON.index('{"type": "true_false"') + 30]  # stops inside the 3rd question
    assert qs(cut) == EXPECTED[:2]


# 12
def test_truncated_missing_closing_brackets():
    assert qs(GOOD_JSON[:-2]) == EXPECTED


# 13
def test_bare_list():
    assert qs(json.dumps(GOOD["questions"])) == EXPECTED


# 14
def test_other_key_names():
    text = json.dumps({"quiz": [{"question": "What do leaves contain?", "correct_answer": "chlorophyll",
                                 "question_type": "short answer"}]})
    assert qs(text) == [Question("recall", "What do leaves contain?", "chlorophyll")]


# 15
def test_numbering_stripped():
    text = json.dumps({"questions": [
        {"type": "recall", "q": "1. What do leaves contain?", "answer": "chlorophyll"},
        {"type": "recall", "q": "Q2: Where is chlorophyll?", "answer": "leaves"},
        {"type": "recall", "q": "Question 3) What is glucose?", "answer": "a sugar"},
    ]})
    assert [q.q for q in qs(text)] == ["What do leaves contain?", "Where is chlorophyll?", "What is glucose?"]


# 16
@pytest.mark.parametrize("raw,expected", [
    ("Fill in the blank", "fill_blank"), ("fill-in-the-blank", "fill_blank"), ("True/False", "true_false"),
    ("true or false", "true_false"), ("Short Answer", "recall"), ("RECALL", "recall"),
])
def test_type_variants(raw, expected):
    text = json.dumps({"questions": [{"type": raw, "q": "Plants make food.", "answer": "x"}]})
    assert qs(text)[0].type == expected


# 17
def test_missing_type_is_inferred():
    text = json.dumps({"questions": [
        {"q": "Leaves contain ____.", "answer": "chlorophyll"},
        {"q": "Plants are producers.", "answer": "true"},
        {"q": "What do roots absorb?", "answer": "water"},
    ]})
    assert [q.type for q in qs(text)] == ["fill_blank", "true_false", "recall"]


# 18
def test_true_false_answer_words_normalised():
    text = json.dumps({"questions": [
        {"type": "true_false", "q": "A.", "answer": "Yes"}, {"type": "true_false", "q": "B.", "answer": "false."},
    ]})
    assert [q.answer for q in qs(text)] == ["True", "False"]


# 19
def test_long_blanks_normalised():
    text = json.dumps({"questions": [{"type": "fill_blank", "q": "Leaves contain _______.", "answer": "chlorophyll"}]})
    assert qs(text)[0].q == "Leaves contain ____."


# 20
def test_prefers_object_with_questions_key():
    text = '{"note": "quiz below"}\n' + GOOD_JSON
    assert qs(text) == EXPECTED


# 21
def test_braces_and_apostrophes_inside_strings():
    text = json.dumps({"questions": [{"type": "recall", "q": "What is the Earth's {outer} layer?", "answer": "crust"}]})
    assert qs(text)[0].q == "What is the Earth's {outer} layer?"


# 22
def test_no_json_gives_error():
    res = parse_quiz("1. What do leaves contain? Answer: chlorophyll")
    assert res.questions == [] and "No JSON" in res.error


# 23
def test_json_without_questions_gives_error():
    res = parse_quiz('{"summary": "Plants make food."}')
    assert res.questions == [] and "no \"questions\" list" in res.error


# 24
def test_empty_question_text_dropped():
    text = json.dumps({"questions": [{"type": "recall", "q": "", "answer": "x"},
                                     {"type": "recall", "q": "What?", "answer": "y"}]})
    assert qs(text) == [Question("recall", "What?", "y")]


# 25
def test_never_evaluates_code():
    res = parse_quiz("{'questions': [__import__('os').system('echo hacked')]}")
    assert res.questions == []


# 26
def test_mismatched_closer_after_answer():
    # Real Qwen3-1.7B output (bench, passage 02): `]` where `}` belongs, after the first answer.
    text = ('{"questions": [{"type": "recall", "q": "What do leaves contain?", "answer": "chlorophyll"], '
            '{"type": "true_false", "q": "Plants are called producers.", "answer": "True"}]}')
    assert [q.answer for q in qs(text)] == ["chlorophyll", "True"]


# 27
def test_wrong_final_closers():
    # Real Llama 3.2 1B output shape (Phase 3): `}}` instead of `}]}` at the end.
    text = GOOD_JSON[:-2] + "}}"
    assert qs(text) == EXPECTED


# 28
def test_objects_opened_with_square_bracket():
    # Real Qwen3-1.7B output (5-question prompt, passage 08): later objects start with "[" not "{".
    text = ('{"questions":[{"type":"recall","q":"Where was Meena?","answer":"the children\'s ward"],'
            '["type":"recall","q":"What was Meena\'s leg in?","answer":"a white plaster cast"],'
            '["type":"true_false","q":"Mr Joseph visited twice a week.","answer":"True"]}]}')
    assert [q.answer for q in qs(text)] == ["the children's ward", "a white plaster cast", "True"]


def test_prompt_example_round_trips():
    assert [q.type for q in qs(json.dumps(EXAMPLE_QUIZ))] == ["recall", "recall", "fill_blank", "fill_blank", "true_false"]


def test_extract_json_none_for_plain_text():
    assert extract_json("no braces at all") is None


def test_clean_question_keeps_plain_numbers_in_text():
    assert clean_question("1947 was the year of independence.") == "1947 was the year of independence."

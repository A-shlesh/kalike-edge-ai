"""Interactive quiz, multiple-choice options, `kalike event`, the passage panel and the long summary.
No model needed (MockRunner)."""
import json
import random
import re
import textwrap
from pathlib import Path

import pytest
from rich.console import Console

import kalike.cli as cli
from kalike.interactive import check_answer, run_quiz
from kalike.mcq import build_quiz, distractors, make_mcq
from kalike.netcheck import NetStatus
from kalike.pipeline import run
from kalike.runner import MockRunner

ROOT = Path(__file__).resolve().parent.parent
PASSAGE_FILE = ROOT / "data" / "passages" / "01.txt"
PASSAGE = PASSAGE_FILE.read_text()
SUMMARY_OK = ("Plants make their own food. They need sunlight, water and carbon dioxide. "
              "Leaves turn these into a sugar called glucose.")
LONG_OK = ("Green plants make their own food. This is called photosynthesis. Leaves have a green pigment "
           "called chlorophyll. It traps the energy of sunlight. Roots take in water from the soil. "
           "Carbon dioxide enters the leaves through stomata. The leaf makes a sugar called glucose. "
           "Oxygen goes out into the air.")
QUIZ = [
    {"type": "recall", "q": "What is the green pigment in leaves called?", "answer": "chlorophyll"},
    {"type": "fill_blank", "q": "Carbon dioxide enters the leaves through tiny pores called ____.", "answer": "stomata"},
    {"type": "true_false", "q": "Plants are called producers because they make food.", "answer": "True"},
]


# ---------- answer checking ----------

@pytest.mark.parametrize("qtype,correct,given,ok", [
    ("recall", "chlorophyll", "Chlorophyll.", True),
    ("recall", "chlorophyll", "clorophyll", True),                      # small spelling slip
    ("recall", "chlorophyll", "glucose", False),
    ("recall", "chlorophyll", "", False),
    ("fill_blank", "the neem tree", "neem tree", True),                 # "the" does not matter
    ("fill_blank", "at rest", "rest", True),
    ("recall", "the sun heating the water in oceans, rivers, lakes and ponds", "the sun heating water", True),
    ("recall", "the sun heating the water in oceans, rivers, lakes and ponds", "rain", False),
    ("recall", "17 March 1962", "17 march 1962", True),
    ("recall", "17 March 1962", "1965", False),
    ("true_false", "True", "T", True),
    ("true_false", "True", "true", True),
    ("true_false", "True", "f", False),
    ("true_false", "True", "maybe", False),
])
def test_check_answer(qtype, correct, given, ok):
    assert check_answer(qtype, correct, given) is ok


@pytest.mark.parametrize("question,correct,given,ok", [
    # Real Pi 5 case: "Oxygen" for "fresh oxygen to breathe" is right ("fresh", "breathe" are padding).
    ("What do trees provide us with?", "fresh oxygen to breathe", "Oxygen", True),
    # Repeating the question's own words is not an answer.
    ("What do trees do with carbon dioxide?", "They absorb harmful carbon dioxide from the atmosphere.",
     "carbon dioxide", False),
    ("What do trees do with carbon dioxide?", "They absorb harmful carbon dioxide from the atmosphere.",
     "absorb it", True),
    ("What do trees do with carbon dioxide?", "They absorb harmful carbon dioxide from the atmosphere.",
     "photosynthesis", False),
])
def test_typed_answer_ignores_padding_and_question_words(question, correct, given, ok):
    assert check_answer("recall", correct, given, question) is ok


MCQ = {"type": "mcq", "q": "The cell has a jelly-like substance called ____.",
       "options": ["membrane", "cytoplasm", "wall"], "answer_index": 1, "answer": "cytoplasm"}
TF = {"type": "true_false", "q": "Plants are called producers because they make food.", "answer": "True"}


def test_run_quiz_mcq_and_true_false():
    answers = iter(["b", "f"])
    console = Console(record=True, width=120)
    result = run_quiz([MCQ, TF], console, ask=lambda _: next(answers))
    out = console.export_text()
    assert result["score"] == 1 and [a["correct"] for a in result["answers"]] == [True, False]
    assert "a) membrane" in out and "b) cytoplasm" in out and "Your score: 1 out of 2" in out
    assert out.index("Question 1") < out.index("Question 2")


@pytest.mark.parametrize("given,ok", [("B", True), ("2", True), ("cytoplasm", True), ("a", False), ("c)", False)])
def test_mcq_accepts_letter_number_or_option_text(given, ok):
    result = run_quiz([MCQ], Console(record=True), ask=lambda _: given)
    assert result["answers"][0]["correct"] is ok


def test_invalid_key_is_asked_again_not_marked_wrong():
    answers = iter(["x", "maybe", "b"])
    result = run_quiz([MCQ], Console(record=True), ask=lambda _: next(answers))
    assert result["score"] == 1


def test_run_quiz_stops_cleanly_on_ctrl_d():
    def ask(_):
        raise EOFError
    result = run_quiz(QUIZ, Console(record=True), ask=ask)
    assert result["score"] == 0 and result["answers"] == []


# ---------- multiple-choice options (no AI) ----------

def _p(n: str) -> str:
    return (ROOT / "data" / "passages" / f"{n}.txt").read_text()


def test_distractors_are_passage_nouns_not_in_the_question():
    q = "The cell has a jelly-like substance called ____."
    wrong = distractors("cytoplasm", q, _p("04"))
    assert len(wrong) == 2 and "cytoplasm" not in wrong
    assert all(w.lower() in _p("04").lower() for w in wrong)
    assert not any(w in ("substance", "cell", "jelly") for w in wrong)


def test_number_answers_get_other_numbers_from_the_passage():
    wrong = distractors("17 March 1962", "When was Kalpana Chawla born?", _p("09"))
    assert len(wrong) == 2 and all(w.startswith("17 March ") and w != "17 March 1962" for w in wrong)
    assert all(w[-4:] in _p("09") for w in wrong)


def test_no_verbs_as_options():
    q = "What is the process called when green plants make their own food?"
    assert not {"enters", "comes", "means"} & set(distractors("photosynthesis", q, _p("01")))


def test_long_or_prepositional_answers_are_not_made_multiple_choice():
    assert make_mcq({"type": "fill_blank", "q": "Static friction acts when we try to move an object that is ____.",
                     "answer": "at rest"}, _p("03")) is None
    assert make_mcq({"type": "recall", "q": "Where was Meena admitted?",
                     "answer": "children's ward of the district hospital"}, _p("08")) is None


def test_build_quiz_never_asks_for_typing():
    # Real Pi 5 case (passage 01): the second recall answer is too long for multiple choice.
    qs = [{"type": "recall", "q": "What is the process called when green plants make their own food?",
           "answer": "photosynthesis"},
          {"type": "recall", "q": "What does the word 'photosynthesis' mean?", "answer": "light and putting together"},
          {"type": "true_false", "q": "Photosynthesis takes place mainly in the leaves.", "answer": "True"}]
    quiz, bonus = build_quiz(qs, _p("01"), rng=random.Random(0))
    assert [q["type"] for q in quiz] == ["mcq", "true_false"] and bonus == []


def test_build_quiz_two_mcq_one_true_false_and_bonus_leftovers():
    qs = [{"type": "recall", "q": "What is the smallest unit of life called?", "answer": "cell"},
          {"type": "fill_blank", "q": "The cell has a jelly-like substance called ____.", "answer": "cytoplasm"},
          {"type": "true_false", "q": "Mitochondria are organelles that release energy from food.", "answer": "True"},
          {"type": "fill_blank", "q": "The cell wall is made of ____.", "answer": "cellulose"},
          {"type": "true_false", "q": "Plant cells and animal cells are not exactly alike.", "answer": "True"}]
    quiz, bonus = build_quiz(qs, _p("04"), rng=random.Random(0))
    assert [q["type"] for q in quiz] == ["mcq", "mcq", "true_false"]
    assert len(bonus) == 2 and {q["type"] for q in bonus} == {"mcq", "true_false"}
    for q in quiz + bonus:
        if q["type"] == "mcq":
            assert len(q["options"]) == 3 and q["options"][q["answer_index"]] == q["answer"]
            assert len(set(q["options"])) == 3


# ---------- CLI ----------

@pytest.fixture
def setup(tmp_path, monkeypatch):
    (tmp_path / "llama_main").write_text("#!/bin/sh\n")
    (tmp_path / "llama_main").chmod(0o755)
    (tmp_path / "m.pte").write_bytes(b"x" * (2**20))
    (tmp_path / "tok").write_text("t")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(textwrap.dedent("""
        runner:
          binary: llama_main
          flags: {model: a, tokenizer: b, prompt: c, max_new_tokens: d, temperature: e, threads: f}
        models:
          - {name: lead, family: llama3, pte: m.pte, tokenizer: tok, quantisation: spinquant}
        generation: {threads: 4, temperature: 0, retry_temperature: 0.3}
        pipeline: {retries: 2}
    """))
    mock = MockRunner({"Write 6 to 10": LONG_OK, "Rewrite this text": SUMMARY_OK,
                       "Make a quiz": json.dumps({"questions": QUIZ})}, name="lead")
    real_run = run
    monkeypatch.setattr(cli, "run", lambda *a, **k: real_run(*a, runners={"lead": mock}, log_path=None, **k))
    logged = []
    monkeypatch.setattr(cli, "write_metrics", logged.append)
    monkeypatch.setattr(cli, "network_status", lambda: NetStatus(True, True, "no default route"))
    return cfg_path, logged, mock


def _flat(text: str) -> str:
    return " ".join(re.sub(r"[│╭╮╰╯─┃┏┓┗┛━┡┩╇┳┻╋]", " ", text).split())


def test_run_shows_passage_with_key_sentences(setup, capsys):
    cfg_path, _, _ = setup
    assert cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path)]) == 0
    out = _flat(capsys.readouterr().out)
    assert "PASSAGE" in out and "key sentences picked by TextRank" in out
    assert out.index("PASSAGE") < out.index("SUMMARY") < out.index("QUIZ")
    assert "Green plants make their own food." in out


def test_run_no_passage_flag(setup, capsys):
    cfg_path, _, _ = setup
    cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path), "--no-passage"])
    assert "key sentences picked by TextRank" not in _flat(capsys.readouterr().out)


def test_run_interactive_asks_questions_and_hides_answer_key(setup, capsys, monkeypatch):
    cfg_path, _, _ = setup
    answers = iter(["stomata", "chlorophyll", "T", "n"])  # option text is accepted as well as a/b/c; no bonus
    monkeypatch.setattr(cli, "_ask", lambda _: next(answers))
    assert cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path),
                     "--interactive", "--no-passage"]) == 0
    out = _flat(capsys.readouterr().out)
    assert "Your score: 3 out of 3" in out and "Answer key" not in out
    assert "a)" in out and "b)" in out and "c)" in out


def test_bonus_round_uses_leftover_checked_questions(setup, capsys, monkeypatch):
    cfg_path, _, mock = setup
    five = QUIZ + [
        {"type": "fill_blank", "q": "Leaves contain a green pigment called ____.", "answer": "chlorophyll"},
        {"type": "true_false", "q": "Photosynthesis takes place mainly in the leaves.", "answer": "True"},
    ]
    mock.responses["Make a quiz"] = json.dumps({"questions": five})
    answers = iter(["stomata", "chlorophyll", "T", "y", "T", "food"])
    prompts = []
    monkeypatch.setattr(cli, "_ask", lambda p: prompts.append(p) or next(answers))
    assert cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path),
                     "--interactive", "--no-passage"]) == 0
    out = _flat(capsys.readouterr().out)
    assert any("bonus round with 2 more question" in p for p in prompts)  # leftover + one from a key sentence
    assert "Bonus question 1 of 2" in out and "Bonus question 2 of 2" in out


def test_long_summary_with_comparison_and_logged_numbers(setup, capsys):
    cfg_path, logged, mock = setup
    assert cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path),
                     "--long-summary", "--no-passage"]) == 0
    out = _flat(capsys.readouterr().out)
    assert "LONG SUMMARY" in out and "Short vs long summary" in out
    m = logged[0]
    assert m["summary_long"]["passed"] is True and m["summary_long"]["attempts"] == 1
    assert m["readability"]["summary_long"]["sentences"] == 8
    assert m["readability"]["summary_long"]["words"] > m["readability"]["summary"]["words"]
    assert any("Write 6 to 10 short sentences" in p for p in mock.calls)


def test_long_summary_is_off_by_default(setup, capsys):
    cfg_path, logged, mock = setup
    cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path)])
    assert logged[0]["summary_long"] is None and not any("Write 6 to 10" in p for p in mock.calls)
    assert "LONG SUMMARY" not in capsys.readouterr().out


def test_event_pasted_passage_is_named_saved_and_quizzed(setup, capsys, monkeypatch):
    cfg_path, logged, _ = setup
    root = cfg_path.parent
    for expected in ("passage_01", "passage_02"):
        lines = iter(PASSAGE.splitlines() + ["END", "6", "stomata", "chlorophyll", "f", "n"])
        monkeypatch.setattr(cli, "_ask", lambda _: next(lines))
        assert cli.main(["event", "--config", str(cfg_path)]) == 0
        saved = root / "data" / "event" / f"{expected}.txt"
        assert saved.read_text().strip() == PASSAGE.strip()
        record = json.loads((root / "results" / "event" / f"{expected}.json").read_text())
        assert record["lesson"]["passage_id"] == expected and record["lesson"]["grade"] == 6
        assert record["quiz_attempt"]["score"] == 2
    out = _flat(capsys.readouterr().out)
    assert "passage_02.json" in out and "pitch_numbers.py --passage passage_02" in out
    assert [r["event_name"] for r in logged] == ["passage_01", "passage_02"]


def test_event_makes_short_and_long_summary_by_default(setup, capsys, monkeypatch):
    cfg_path, logged, _ = setup
    monkeypatch.setattr(cli, "_ask", lambda _: "n")
    cli.main(["event", "--config", str(cfg_path), "--file", str(PASSAGE_FILE), "--grade", "6", "--no-quiz"])
    out = _flat(capsys.readouterr().out)
    assert "SUMMARY" in out and "LONG SUMMARY" in out and "Short vs long summary" in out
    assert logged[-1]["summary_long"]["passed"] is True


def test_event_short_only_skips_the_long_summary(setup, capsys):
    cfg_path, logged, _ = setup
    cli.main(["event", "--config", str(cfg_path), "--file", str(PASSAGE_FILE), "--grade", "6", "--no-quiz",
              "--short-only"])
    assert "LONG SUMMARY" not in _flat(capsys.readouterr().out) and logged[-1]["summary_long"] is None


def test_event_from_file_with_name_and_no_quiz(setup, capsys):
    cfg_path, _, _ = setup
    root = cfg_path.parent
    assert cli.main(["event", "--config", str(cfg_path), "--file", str(PASSAGE_FILE), "--grade", "6",
                     "--name", "Organiser Passage", "--no-quiz"]) == 0
    record = json.loads((root / "results" / "event" / "organiser_passage.json").read_text())
    assert "quiz_attempt" not in record
    assert "Answer key" in _flat(capsys.readouterr().out)


def test_event_empty_paste_is_a_friendly_error(setup, capsys, monkeypatch):
    cfg_path, _, _ = setup
    lines = iter(["", "END"])
    monkeypatch.setattr(cli, "_ask", lambda _: next(lines))
    assert cli.main(["event", "--config", str(cfg_path)]) == 2
    assert "No passage was given" in _flat(capsys.readouterr().out)


def test_next_name(tmp_path):
    assert cli._next_name(tmp_path, None) == "passage_01"
    (tmp_path / "passage_01.txt").write_text("x")
    (tmp_path / "passage_07.txt").write_text("x")
    assert cli._next_name(tmp_path, None) == "passage_08"
    (tmp_path / "my_test.txt").write_text("x")
    assert cli._next_name(tmp_path, "My test!") == "my_test_2"


TIME_PASSAGE = (  # the real passage from the Pi run (abridged by two sentences)
    "The Value of Time Management\n\n"
    "Time is one of the most precious resources in human life because, unlike money or material possessions, "
    "once a moment passes, it can never be recovered. Every person on Earth receives the exact same twenty-four "
    "hours in a day, yet some individuals accomplish remarkable goals while others constantly struggle to finish "
    "basic tasks. The secret behind this difference lies in effective time management, which is an essential "
    "habit every student should develop early in life.\n"
    "Managing time well begins with setting clear priorities and organizing daily activities sensibly. When "
    "students create a realistic study timetable, they can balance their school homework, exam preparation, "
    "hobbies, and outdoor play without feeling overwhelmed. Completing important assignments first prevents "
    "last-minute panic and allows the mind to stay calm and focused. On the other hand, procrastination, or the "
    "habit of delaying work until tomorrow, often leads to unnecessary stress, poor grades, and missed "
    "opportunities.\n"
    "In today's digital world, mobile phones, video games, and television frequently distract young learners "
    "from their responsibilities. By practising self-discipline and limiting distractions, students can achieve "
    "much more in less time. Those who learn to value time today will grow into confident, capable adults "
    "tomorrow.")


def test_no_typing_quiz_is_filled_from_key_sentences_when_model_questions_cannot_be():
    # Real Pi 5 case: only long recall answers + "Time" (capitalised, but the passage writes "time") -> no quiz.
    from kalike.extract import key_sentences
    qs = [{"type": "recall", "q": "What is the main idea of the passage?",
           "answer": "Time is one of the most precious resources in human life."},
          {"type": "fill_blank", "q": "The passage mentions that ____ is one of the most precious resources in human life.",
           "answer": "Time"}]
    quiz, _ = build_quiz(qs, TIME_PASSAGE, rng=random.Random(0),
                         key_sentences=[k.text for k in key_sentences(TIME_PASSAGE)])
    assert [q["type"] for q in quiz] == ["mcq", "mcq", "true_false"]
    time_q = quiz[0]
    assert time_q["answer"] == "Time" and all(o[:1].isupper() for o in time_q["options"])
    for q in quiz:
        if q["type"] == "mcq":
            assert q["options"][q["answer_index"]] == q["answer"] and len(set(q["options"])) == 3
            assert not any(o.lower() in ("carefully", "well", "called", "finish") for o in q["options"])


def test_long_summary_must_really_be_longer(setup, capsys):
    # Real Pi case: the long summary had 7 tiny sentences, 34 words, next to a 33-word short summary.
    cfg_path, logged, mock = setup
    tiny = "Plants make food. Leaves are green. Sun gives light. Roots take water. Air has gas. Leaves make sugar. Oxygen goes out."
    mock.responses["Write 6 to 10"] = [tiny, LONG_OK]
    cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path),
              "--long-summary", "--no-passage"])
    m = logged[0]
    assert m["summary_long"]["attempts"] == 2 and m["summary_long"]["passed"] is True
    assert m["readability"]["summary_long"]["words"] >= 1.6 * m["readability"]["summary"]["words"]
    assert any("at least" in p and "words" in p for p in mock.calls if "Write 6 to 10" in p)


def test_interactive_quiz_never_falls_back_to_typed_questions(setup, capsys, monkeypatch):
    cfg_path, _, mock = setup
    mock.responses["Make a quiz"] = json.dumps({"questions": [
        {"type": "recall", "q": "What does the word photosynthesis mean in this passage?",
         "answer": "photo means light and synthesis means putting together"},
        {"type": "recall", "q": "Why are plants called producers in the passage?", "answer": "because they make food"},
        {"type": "recall", "q": "What happens to the oxygen that leaves give out?",
         "answer": "it passes out through the stomata into the air"}]})
    monkeypatch.setattr(cli, "_ask", lambda _: "a")
    cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path), "--interactive",
              "--no-passage"])
    out = _flat(capsys.readouterr().out)
    assert "Answer key" not in out and "Type your answer" not in out


def test_title_is_not_a_true_false_statement():
    # Real Pi case: the model offered the passage title "The Value of Time Management" as a true statement.
    from kalike.parse import Question
    from kalike.validate import question_issues
    passage = "The Value of Time Management\n\n" + TIME_PASSAGE
    codes = [c for c, _ in question_issues(Question("true_false", "The Value of Time Management", "True"), passage)[0]]
    assert "statement_form" in codes
    ok = Question("true_false", "Time is one of the most precious resources in human life.", "True")
    assert not question_issues(ok, passage)[0]


def test_fallback_blank_is_an_important_word_and_not_given_away():
    from kalike.mcq import cloze_from_sentence
    passage = _p("04")
    m = cloze_from_sentence("The cell membrane is the thin outer covering of the cell.", passage, set(),
                            random.Random(0))
    assert m is None or m["answer"] != "cell"  # "cell" appears twice in the sentence: blanking it gives it away


GW = (ROOT / "tests" / "fixtures" / "global_warming_510w.txt").read_text()


def test_key_sentences_cover_every_paragraph_of_a_long_passage():
    # Real case: plain top-5 TextRank on this 510-word, 6-paragraph passage skipped effects, health, solutions.
    from kalike.extract import key_sentences
    picked = " ".join(s.text for s in key_sentences(GW))
    for topic in ("causes", "harmful effects", "health problems", "can be reduced", "In conclusion"):
        assert topic in picked
    assert 6 <= len(key_sentences(GW)) <= 8


def test_normal_passages_still_keep_5_and_skip_a_title():
    from kalike.extract import key_sentences
    assert len(key_sentences(_p("04"))) == 5
    assert not any("Value of Time Management" == s.text for s in key_sentences(TIME_PASSAGE))


def test_bonus_round_has_at_least_two_questions_when_the_passage_allows():
    from kalike.extract import key_sentences
    qs = [{"type": "fill_blank", "q": "The cell has a jelly-like substance called ____.", "answer": "cytoplasm"},
          {"type": "true_false", "q": "Mitochondria are organelles that release energy from food.", "answer": "True"},
          {"type": "recall", "q": "What is the smallest unit of life called?", "answer": "cell"}]
    quiz, bonus = build_quiz(qs, _p("04"), rng=random.Random(0), key_sentences=[s.text for s in key_sentences(_p("04"))])
    assert len(quiz) == 3 and len(bonus) >= 2
    assert all(q["type"] in ("mcq", "true_false") for q in quiz + bonus)
    assert not any("?" in q["q"] for q in bonus if q["type"] == "true_false")

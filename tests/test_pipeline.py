"""Pipeline tests with MockRunner: retries, reminders, fallback, logging. No model needed."""
import json
import textwrap
from pathlib import Path

import pytest

from kalike.config import load_config
from kalike.pipeline import clean_summary, run
from kalike.runner import GenerationResult, MockRunner

PASSAGE = (Path(__file__).resolve().parent.parent / "data" / "passages" / "01.txt").read_text()
SUMMARY_OK = ("Plants make their own food. They need sunlight, water and carbon dioxide. "
              "Leaves turn these into a sugar called glucose.")
QUIZ_OK = json.dumps({"questions": [
    {"type": "recall", "q": "What is the green pigment in leaves called?", "answer": "chlorophyll"},
    {"type": "fill_blank", "q": "Carbon dioxide enters the leaves through tiny pores called ____.", "answer": "stomata"},
    {"type": "true_false", "q": "Plants are called producers because they make food.", "answer": "True"},
]})
QUIZ_MOON = json.dumps({"questions": [
    {"type": "recall", "q": "How long does the Moon take to go around the Earth?", "answer": "about 27 days"},
    {"type": "fill_blank", "q": "The Moon reflects the light of the ____.", "answer": "Sun"},
    {"type": "true_false", "q": "The Moon has no light of its own.", "answer": "True"},
]})
SUM_KEY, QUIZ_KEY = "Rewrite this text", "Make a quiz"


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(textwrap.dedent("""
        runner:
          binary: llama_main
          flags: {model: a, tokenizer: b, prompt: c, max_new_tokens: d, temperature: e, threads: f}
        models:
          - {name: lead, family: llama3, pte: lead.pte, tokenizer: t, quantisation: q4}
          - {name: backup, family: qwen3, pte: backup.pte, tokenizer: t, quantisation: q4}
        generation: {temperature: 0, retry_temperature: 0.3, max_new_tokens: {summary: 100, quiz: 200}}
        pipeline: {retries: 2}
        thresholds: {grounding: 80}
    """))
    return load_config(p)


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_happy_path_first_try(cfg, tmp_path):
    lead = MockRunner({SUM_KEY: SUMMARY_OK, QUIZ_KEY: QUIZ_OK}, name="lead")
    log = tmp_path / "runs.jsonl"
    lesson = run(PASSAGE, 6, cfg, runners={"lead": lead}, log_path=log, source="data/passages/01.txt")
    assert lesson.passed
    assert lesson.summary_step.attempts == 1 and lesson.quiz_step.attempts == 1
    assert lesson.models_used == ["lead"]
    assert [q["answer"] for q in lesson.questions] == ["chlorophyll", "stomata", "True"]
    assert len(lesson.grounding) == 3 and lesson.passage_id == "01"
    rows = read_log(log)
    assert [r["step"] for r in rows] == ["summary", "quiz"]
    assert all(r["validation"]["passed"] and r["prompt"] and r["run_id"] == lesson.run_id for r in rows)
    assert rows[0]["temperature"] == 0


def test_retry_adds_reminder_and_uses_retry_temperature(cfg, tmp_path):
    lead = MockRunner({SUM_KEY: SUMMARY_OK, QUIZ_KEY: [QUIZ_MOON, QUIZ_OK]}, name="lead")
    temps = []
    orig = lead.generate
    lead.generate = lambda p, n, temperature=None: temps.append(temperature) or orig(p, n, temperature)
    log = tmp_path / "runs.jsonl"
    lesson = run(PASSAGE, 6, cfg, runners={"lead": lead}, log_path=log)
    assert lesson.passed and lesson.quiz_step.attempts == 2
    assert "word for word" in lead.calls[-1]           # reminder from the 'ungrounded' failure
    assert temps == [0.0, 0.0, 0.3]                     # summary, quiz try 1, quiz retry
    quiz_rows = [r for r in read_log(log) if r["step"] == "quiz"]
    assert [r["validation"]["passed"] for r in quiz_rows] == [False, True]
    assert "ungrounded" in quiz_rows[0]["validation"]["codes"]


def test_quiz_assembled_from_valid_questions_of_two_attempts(cfg, tmp_path):
    q = json.loads(QUIZ_OK)["questions"]
    moon = json.loads(QUIZ_MOON)["questions"]
    first = json.dumps({"questions": [q[0], moon[1], moon[2]]})    # only question 1 is valid
    second = json.dumps({"questions": [moon[0], q[1], q[2]]})      # only questions 2 and 3 are valid
    lead = MockRunner({SUM_KEY: SUMMARY_OK, QUIZ_KEY: [first, second]}, name="lead")
    lesson = run(PASSAGE, 6, cfg, runners={"lead": lead}, log_path=None)
    assert lesson.passed and lesson.quiz_step.attempts == 2
    assert [x["answer"] for x in lesson.questions] == ["chlorophyll", "stomata", "True"]
    assert lesson.quiz_step.report["notes"] == [
        "Chose 3 valid questions from 3 valid candidates across 2 attempt(s) (written by: lead, lead, lead)."]
    assert lesson.question_models == ["lead", "lead", "lead"]


def test_falls_back_to_next_model_after_retries(cfg, tmp_path):
    lead = MockRunner({SUM_KEY: SUMMARY_OK, QUIZ_KEY: "I cannot make a quiz."}, name="lead")
    backup = MockRunner({QUIZ_KEY: QUIZ_OK}, name="backup")
    lesson = run(PASSAGE, 6, cfg, runners={"lead": lead, "backup": backup}, log_path=tmp_path / "r.jsonl")
    assert lesson.passed
    assert lesson.summary_step.model == "lead" and lesson.quiz_step.model == "backup"
    assert lesson.quiz_step.attempts == 4                # 3 on lead (1 + 2 retries) + 1 on backup
    assert any("lead failed after 3 attempt" in line for line in lesson.fallback_log)
    assert lesson.models_used == ["lead", "backup"]


def test_all_models_fail_returns_failed_lesson_not_exception(cfg, tmp_path):
    bad = MockRunner({SUM_KEY: "", QUIZ_KEY: QUIZ_MOON}, name="x")
    lesson = run(PASSAGE, 6, cfg, runners={"lead": bad, "backup": bad}, log_path=tmp_path / "r.jsonl")
    assert not lesson.passed
    assert lesson.summary_step.attempts == 6 and lesson.quiz_step.attempts == 6
    assert lesson.quiz_step.report["codes"]


def test_runner_error_skips_to_next_model(cfg, tmp_path):
    class Crashing(MockRunner):
        def generate(self, prompt, max_new_tokens, temperature=None):
            self.calls.append(prompt)
            return GenerationResult(text="", raw_stdout="", raw_stderr="boom", wall_time_s=1.0,
                                    returncode=None, error="llama_main timed out after 1 s and was stopped.")
    crash = Crashing(name="lead")
    backup = MockRunner({SUM_KEY: SUMMARY_OK, QUIZ_KEY: QUIZ_OK}, name="backup")
    lesson = run(PASSAGE, 6, cfg, runners={"lead": crash, "backup": backup}, log_path=tmp_path / "r.jsonl")
    assert lesson.passed and lesson.models_used == ["backup"]
    assert len(crash.calls) == 2                         # one try per step: no retries after a crash


def test_failed_step_reports_the_model_that_ran_not_the_one_that_crashed(cfg, tmp_path):
    class Crashing(MockRunner):
        def generate(self, prompt, max_new_tokens, temperature=None):
            return GenerationResult(text="", raw_stdout="", raw_stderr="", wall_time_s=1.0, returncode=1,
                                    error="llama_main exited with code 1 without an error message.")
    backup = MockRunner({SUM_KEY: SUMMARY_OK, QUIZ_KEY: "no json here"}, name="backup")
    lesson = run(PASSAGE, 6, cfg, runners={"lead": Crashing(name="lead"), "backup": backup}, log_path=None)
    assert not lesson.passed and lesson.quiz_step.model == "backup" and lesson.models_used == ["backup"]


def test_missing_model_files_are_skipped_with_reason(cfg, tmp_path):
    backup = MockRunner({SUM_KEY: SUMMARY_OK, QUIZ_KEY: QUIZ_OK}, name="backup")
    lesson = run(PASSAGE, 6, cfg, runners={"backup": backup}, log_path=None)  # 'lead' has no files
    assert lesson.passed and lesson.models_used == ["backup"]
    assert any("skipped lead" in line and "not found" in line for line in lesson.fallback_log)


def test_chosen_model_goes_first(cfg, tmp_path):
    lead = MockRunner({SUM_KEY: SUMMARY_OK, QUIZ_KEY: QUIZ_OK}, name="lead")
    backup = MockRunner({SUM_KEY: SUMMARY_OK, QUIZ_KEY: QUIZ_OK}, name="backup")
    lesson = run(PASSAGE, 6, cfg, model="backup", runners={"lead": lead, "backup": backup}, log_path=None)
    assert lesson.models_used == ["backup"] and lead.calls == []


def test_clean_summary_strips_label_and_newlines():
    assert clean_summary("Here is a short summary:\nPlants make food.\nLeaves are green.") == \
        "Plants make food. Leaves are green."
    assert clean_summary("Summary: Plants make food.") == "Plants make food."

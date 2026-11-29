"""The whole lesson: extract -> summary -> validate -> quiz -> parse -> validate, with retries and fallback.

Each step (summary, quiz) is tried on the first model up to 1 + `retries` times. Retries add a
reminder built from the failed checks and use `retry_temperature` (at temperature 0 a retry with the
same prompt would give the same output). If the step still fails, the next model in the fallback
chain takes over that step. Every attempt is logged to results/runs.jsonl.

    python -m kalike.pipeline data/passages/01.txt --grade 6 [--model NAME]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from kalike.config import REPO_ROOT, Config, ConfigError, ModelSpec, load_config
from kalike.extract import key_sentences
from kalike.parse import Question, parse_quiz
from kalike.prompts import quiz_prompt, summary_prompt
from kalike.runner import LlamaMainRunner, Runner, RunnerError, log_run, run_record
from kalike.validate import (QuestionPool, ValidationReport, reminder_for, repair_question, validate_quiz,
                             validate_summary)

DEFAULT_LOG = REPO_ROOT / "results" / "runs.jsonl"
LONG_SUMMARY_KEY_SENTENCES = 10  # the long summary rewrites about twice as many key sentences as the normal one
LONG_SUMMARY_RATIO = 1.6         # ... and must have at least this many times the short summary's words
LONG_SUMMARY_MIN_WORDS = 45
LABEL_RE = re.compile(r"^\s*(?:here is|here's|summary)\b[^\n:]*:\s*", re.IGNORECASE)


@dataclass
class StepResult:
    """Outcome of one step (summary or quiz) after all attempts."""

    passed: bool
    model: str | None
    attempts: int
    report: dict[str, Any]
    wall_time_s: float
    stats: dict[str, Any] = field(default_factory=dict)
    peak_rss_mb: float = 0.0


@dataclass
class LessonResult:
    """Everything the CLI shows and the bench aggregates."""

    run_id: str
    passage_id: str
    grade: int
    passed: bool
    key_sentences: list[str]
    summary: str
    questions: list[dict[str, str]]
    grounding: list[float]
    summary_step: StepResult
    quiz_step: StepResult
    fallback_log: list[str]
    total_wall_time_s: float
    question_models: list[str] = field(default_factory=list)  # model that wrote each question
    long_summary: str = ""                       # optional: about twice as long (run with long_summary=True)
    long_summary_step: StepResult | None = None
    # Valid questions the model wrote that are not in the final quiz (it writes 5 candidates); every one
    # passed the same checks. Used for a bonus round, with no extra model call.
    spare_questions: list[dict[str, str]] = field(default_factory=list)

    @property
    def models_used(self) -> list[str]:
        """Distinct models that produced the final summary and questions."""
        quiz_models = self.question_models or [self.quiz_step.model]
        return list(dict.fromkeys(m for m in [self.summary_step.model, *quiz_models] if m))

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        d = asdict(self)
        d["models_used"] = self.models_used
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LessonResult":
        """Inverse of to_dict (used by the result cache)."""
        d = {k: v for k, v in d.items() if k != "models_used"}
        d["summary_step"] = StepResult(**d["summary_step"])
        d["quiz_step"] = StepResult(**d["quiz_step"])
        if d.get("long_summary_step"):
            d["long_summary_step"] = StepResult(**d["long_summary_step"])
        return cls(**d)


def clean_summary(text: str) -> str:
    """Drop a leading 'Here is a summary:' style label and join lines into one paragraph."""
    text = LABEL_RE.sub("", text.strip())
    return re.sub(r"\s*\n\s*", " ", text).strip()


def _passage_id(passage: str, source: str | None) -> str:
    if source:
        return Path(source).stem
    return "sha1:" + hashlib.sha1(passage.encode()).hexdigest()[:10]


def _chain(config: Config, model: str | None, fallback: bool = True) -> list[ModelSpec]:
    """Models to try, in order. A chosen --model goes first, then the normal fallback chain
    (or nothing else when fallback=False, as the benchmark needs: numbers must belong to one model)."""
    chain = list(config.models)
    if model:
        chosen = config.model(model)
        chain = [chosen] + ([m for m in chain if m.name != chosen.name] if fallback else [])
    elif not fallback:
        chain = chain[:1]
    return chain


def _run_step(
    step: str,
    chain: list[ModelSpec],
    get_runner: Callable[[ModelSpec], Runner],
    make_prompt: Callable[[ModelSpec, str | None], str],
    check: Callable[[str, str], tuple[Any, ValidationReport]],
    config: Config,
    max_new_tokens: int,
    log: Callable[[dict], None],
    fallback_log: list[str],
    base_record: dict[str, Any],
    reminders: dict[str, str] | None = None,
) -> tuple[Any, StepResult]:
    retries = int(config.pipeline.get("retries", 2))
    temp0 = float(config.generation.get("temperature", 0))
    retry_temp = float(config.generation.get("retry_temperature", temp0))
    attempts, total_wall, peak = 0, 0.0, 0.0
    best: tuple[Any, ValidationReport, str | None, dict] | None = None

    for spec in chain:
        try:
            runner = get_runner(spec)
        except RunnerError as e:
            fallback_log.append(f"{step}: skipped {spec.name}: {e}")
            continue
        reminder = None
        for attempt in range(1, retries + 2):
            attempts += 1
            temp = temp0 if attempt == 1 else retry_temp
            prompt = make_prompt(spec, reminder)
            res = runner.generate(prompt, max_new_tokens, temperature=temp)
            total_wall += res.wall_time_s
            peak = max(peak, res.peak_rss_mb)
            if res.ok:
                value, report = check(res.text, spec.name)
            else:
                value, report = None, ValidationReport(passed=False)
                report.add("runner", f"Runner failed: {res.error}")
            threads = getattr(runner, "threads", None)
            log({
                **run_record(res, spec, threads, temp, f"4-pipeline-{step}"),
                **base_record, "step": step, "attempt": attempt, "attempt_total": attempts,
                "prompt": prompt, "raw_output": res.raw_stdout, "validation": report.to_dict(),
            })
            # Keep the best attempt so far: a pass; else one that produced output over one where the runner
            # failed (so a crashed model is not reported as the step's model); else the fewest issues.
            crashed, best_crashed = "runner" in report.codes, best is not None and "runner" in best[1].codes
            if best is None or (report.passed and not best[1].passed) or (best_crashed and not crashed) or (
                not best[1].passed and crashed == best_crashed and len(report.issues) < len(best[1].issues)
            ):
                best = (value, report, spec.name, res.stats)
            if report.passed:
                return value, StepResult(True, spec.name, attempts, report.to_dict(), round(total_wall, 3), res.stats, peak)
            if "runner" in report.codes:
                break  # a crash or timeout will not be fixed by a reminder: go to the next model
            reminder = reminder_for(report, reminders) or None
        fallback_log.append(f"{step}: {spec.name} failed after {attempt} attempt(s): {'; '.join(report.issues)[:300]}")

    value, report, name, stats = best if best else (None, ValidationReport(passed=False, issues=["No model could run."]), None, {})
    return value, StepResult(False, name, attempts, report.to_dict(), round(total_wall, 3), stats, peak)


def run(
    passage: str,
    grade: int,
    config: Config,
    model: str | None = None,
    runners: dict[str, Runner] | None = None,
    log_path: Path | None = DEFAULT_LOG,
    source: str | None = None,
    fallback: bool = True,
    threads: int | None = None,
    extra_log: dict[str, Any] | None = None,
    long_summary: bool = False,
) -> LessonResult:
    """Make one lesson (summary + 3 questions) from a passage. Never raises for model problems:
    a lesson that fails validation comes back with passed=False and its issues.

    `fallback=False` uses only the chosen (or lead) model; `threads` overrides config;
    `extra_log` fields (e.g. a bench id) are added to every attempt logged.
    `long_summary=True` also writes a second summary about twice as long (6-10 sentences). It is an
    extra: `passed` still means the normal summary and the quiz are valid."""
    start = time.perf_counter()
    run_id = uuid.uuid4().hex[:12]
    passage_id = _passage_id(passage, source)
    keys = [k.text for k in key_sentences(passage)]
    chain = _chain(config, model, fallback)
    fallback_log: list[str] = []
    cache: dict[str, Runner] = dict(runners or {})

    def get_runner(spec: ModelSpec) -> Runner:
        if spec.name not in cache:
            cache[spec.name] = LlamaMainRunner(spec, config, threads=threads)
        return cache[spec.name]

    def log(record: dict) -> None:
        if log_path is not None:
            log_run(record, log_path)

    base = {"run_id": run_id, "passage_id": passage_id, "grade": grade, **(extra_log or {})}
    tokens = config.generation.get("max_new_tokens", {})

    def check_summary(text: str, model_name: str) -> tuple[str, ValidationReport]:
        s = clean_summary(text)
        return s, validate_summary(s, passage, config.thresholds)

    summary, s_step = _run_step(
        "summary", chain, get_runner,
        lambda spec, rem: summary_prompt(spec.family, keys, grade, rem),
        check_summary, config, int(tokens.get("summary", 160)), log, fallback_log, base,
    )

    long_text, l_step = "", None
    if long_summary:
        long_keys = [k.text for k in key_sentences(passage, k=LONG_SUMMARY_KEY_SENTENCES)]
        long_limits = {**config.thresholds, "summary_min_sentences": 5, "summary_max_sentences": 12}

        # The long summary must really be longer: at least 1.6x the short one's words (and 45). Real Pi case:
        # 7 tiny sentences, 34 words, beside a 33-word short summary.
        min_words = max(LONG_SUMMARY_MIN_WORDS, round(LONG_SUMMARY_RATIO * len((summary or "").split())))

        def check_long(text: str, model_name: str) -> tuple[str, ValidationReport]:
            s = clean_summary(text)
            report = validate_summary(s, passage, long_limits)
            if s and len(s.split()) < min_words:
                report.add("too_short", f"Long summary has {len(s.split())} words; needs at least {min_words}.")
            return s, report

        long_text, l_step = _run_step(
            "summary_long", chain, get_runner,
            lambda spec, rem: summary_prompt(spec.family, long_keys, grade, rem, long=True),
            check_long, config, int(tokens.get("summary_long", 320)), log, fallback_log, base,
            reminders={"sentence_count": "Write 6 to 10 sentences.",
                       "too_short": f"Write fuller sentences with more facts from the text: at least {min_words} words."},
        )

    pool = QuestionPool(passage, config.thresholds)

    question_models: list[str] = []  # which model wrote each final question

    def check_quiz(text: str, model_name: str) -> tuple[list[Question], ValidationReport]:
        parsed = parse_quiz(text)
        if parsed.error:
            report = ValidationReport(passed=False)
            report.add("parse", parsed.error)
            return [], report
        questions = [repair_question(q) for q in parsed.questions]
        repaired = sum(a != b for a, b in zip(questions, parsed.questions))
        report = validate_quiz(questions, passage, config.thresholds)
        if report.passed:
            question_models[:] = [model_name] * len(questions)
            if repaired:
                report.notes.append(f"Auto-repaired {repaired} question(s) (added a blank or a '?').")
            return questions, report
        # The model writes 5 candidates: keep the valid ones (from this and earlier attempts) and build
        # the 3-question quiz from them, one of each type when possible.
        pool.add(questions, model_name)
        assembled = pool.assemble()
        if assembled:
            combined = validate_quiz(assembled, passage, config.thresholds)
            if combined.passed:
                question_models[:] = pool.models_of(assembled)
                combined.notes.append(
                    f"Chose 3 valid questions from {len(pool.questions)} valid candidates across "
                    f"{pool.batches} attempt(s) (written by: {', '.join(question_models)})."
                    + (f" Auto-repaired {repaired} question(s) in the last attempt." if repaired else "")
                )
                return assembled, combined
        return questions, report

    questions, q_step = _run_step(
        "quiz", chain, get_runner,
        lambda spec, rem: quiz_prompt(spec.family, passage, rem),
        check_quiz, config, int(tokens.get("quiz", 320)), log, fallback_log, base,
    )

    return LessonResult(
        run_id=run_id,
        passage_id=passage_id,
        grade=grade,
        passed=s_step.passed and q_step.passed,
        key_sentences=keys,
        summary=summary or "",
        questions=[asdict(q) for q in (questions or [])],
        grounding=q_step.report.get("grounding", []),
        summary_step=s_step,
        quiz_step=q_step,
        fallback_log=fallback_log,
        total_wall_time_s=round(time.perf_counter() - start, 3),
        question_models=list(question_models) if q_step.passed else [],
        long_summary=long_text or "",
        long_summary_step=l_step,
        spare_questions=[asdict(q) for q in pool.questions if q not in (questions or [])] if q_step.passed else [],
    )


def main(argv: list[str] | None = None) -> int:
    """Plain-text lesson for one passage file (Phase 5 adds the polished `kalike run`)."""
    ap = argparse.ArgumentParser(description="Make a summary + quiz for one passage.")
    ap.add_argument("passage", type=Path)
    ap.add_argument("--grade", type=int, required=True)
    ap.add_argument("--model")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        cfg = load_config()
        text = args.passage.read_text(encoding="utf-8")
        lesson = run(text, args.grade, cfg, model=args.model, source=str(args.passage))
    except (ConfigError, OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(lesson.to_dict(), indent=2))
        return 0 if lesson.passed else 1
    print(f"== {lesson.passage_id} (Class {lesson.grade}) — {'PASSED' if lesson.passed else 'FAILED'}, "
          f"{lesson.total_wall_time_s:.1f} s, models: {', '.join(lesson.models_used) or 'none'}")
    print(f"\nSUMMARY ({lesson.summary_step.model}, attempts {lesson.summary_step.attempts}):\n{lesson.summary}")
    print(f"\nQUIZ (attempts {lesson.quiz_step.attempts}):")
    authors = lesson.question_models or [lesson.quiz_step.model] * len(lesson.questions)
    for i, (q, g, m) in enumerate(zip(lesson.questions, lesson.grounding + [None] * 3, authors), 1):
        print(f"  {i}. [{q['type']}] {q['q']}\n     answer: {q['answer']}   (grounding {g}, by {m})")
    for name, step in (("summary", lesson.summary_step), ("quiz", lesson.quiz_step)):
        if step.report.get("issues"):
            print(f"\n{name} issues: " + " | ".join(step.report["issues"]))
        if step.report.get("notes"):
            print(f"\n{name} notes: " + " | ".join(step.report["notes"]))
    if lesson.fallback_log:
        print("\nFallback log:\n  " + "\n  ".join(lesson.fallback_log))
    return 0 if lesson.passed else 1


if __name__ == "__main__":
    sys.exit(main())

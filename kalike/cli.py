"""`kalike` command line.

    kalike run --passage data/passages/01.txt --grade 6 [--model NAME] [--json] [--interactive] [--long-summary]
    kalike event [--file PASSAGE.txt] [--grade N] [--short-only]   paste a passage, everything else is automatic
                                                                   (short AND long summary by default)
    kalike bench ...
    kalike preflight

Every number shown by `run` comes from the metrics record that is also written to results/runs.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from kalike.config import Config, ConfigError, load_config
from kalike.interactive import run_quiz
from kalike.mcq import build_quiz
from kalike.metrics import lesson_metrics, write_metrics
from kalike.netcheck import network_status
from kalike.pipeline import LessonResult, run

TYPE_LABEL = {"recall": "Recall", "fill_blank": "Fill in the blank", "true_false": "True or false"}


_rng = random.Random()  # shuffles the multiple-choice options (tests seed it)


def _ask(prompt: str) -> str:
    """Read one line from the keyboard (a separate function so tests can replace it)."""
    return input(prompt)


class SetupError(Exception):
    """Something is missing before we can start. The message includes the fix."""


def _read_passage(path: Path) -> str:
    if not path.is_file():
        raise SetupError(f"Passage file not found: {path}\nFix: check the path, for example data/passages/01.txt")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise SetupError(f"Cannot read {path}: {e}\nFix: save the passage as a plain UTF-8 text file.") from e
    if not text.strip():
        raise SetupError(f"{path} is empty.\nFix: put a 150-300 word passage in it.")
    return text


def _check_runtime(config: Config, model: str | None) -> None:
    """Fail early, with a fix, if the runner binary or every model file is missing."""
    if not config.binary.is_file():
        raise SetupError(
            f"llama_main not found at {config.binary}\n"
            "Fix: build it with scripts/build_runner_host.sh (laptop), or set runner.binary in config.yaml."
        )
    if not os.access(config.binary, os.X_OK):
        raise SetupError(f"{config.binary} is not executable.\nFix: chmod +x {config.binary}")
    specs = [config.model(model)] if model else config.models
    if not any(s.pte.is_file() and s.tokenizer.is_file() for s in specs):
        missing = "\n".join(f"  {s.name}: {s.pte}" for s in specs)
        raise SetupError(
            f"No model files found for:\n{missing}\n"
            "Fix: export or download the models (docs/PHASE1_NOTES.md), or fix the paths in config.yaml."
        )


def _fmt(v: Any, unit: str = "") -> str:
    return "n/a" if v is None else f"{v}{unit}"


def passage_panel(passage: str, key_sentences: list[str]) -> Panel:
    """The passage, one paragraph per block, with the sentences TextRank picked highlighted."""
    paragraphs = [" ".join(ln.strip() for ln in p.splitlines() if ln.strip())
                  for p in re.split(r"\n\s*\n", passage.strip())]
    text = Text("\n\n".join(p for p in paragraphs if p))
    for s in key_sentences:
        start = text.plain.find(s)
        if start != -1:
            text.stylize("bold yellow", start, start + len(s))
    words = len(passage.split())
    return Panel(text, title=f"PASSAGE  ({words} words; highlighted = key sentences picked by TextRank, no AI)",
                 border_style="blue")


def _long_summary_parts(console: Console, lesson: LessonResult, m: dict[str, Any]) -> None:
    """The long summary and a short-vs-long comparison (every number from the metrics record)."""
    step = lesson.long_summary_step
    console.print(Panel(lesson.long_summary or "(no long summary)", title=f"LONG SUMMARY  (for Class {lesson.grade})",
                        border_style="green" if step.passed else "red"))
    if not step.passed:
        console.print(Text("Long summary did not pass the checks: " + " | ".join(step.report.get("issues", [])[:3]),
                           style="red", overflow="fold"))
    r = m["readability"]
    t = Table(title="Short vs long summary (measured in this run)", show_header=True, header_style="bold")
    t.add_column("")
    t.add_column("Short", justify="right")
    t.add_column("Long", justify="right")
    s, lg = m["summary"], m["summary_long"]
    rs, rl = r.get("summary") or {}, r.get("summary_long") or {}
    t.add_row("Words", _fmt(rs.get("words")), _fmt(rl.get("words")))
    t.add_row("Sentences", _fmt(rs.get("sentences")), _fmt(rl.get("sentences")))
    t.add_row("Reading level (class)", _fmt(rs.get("class_level")), _fmt(rl.get("class_level")))
    t.add_row("Flesch-Kincaid grade", _fmt(rs.get("fk_grade")), _fmt(rl.get("fk_grade")))
    t.add_row("Time to write", f"{s['generation_s']} s", f"{lg['generation_s']} s")
    t.add_row("Attempts", str(s["attempts"]), str(lg["attempts"]))
    console.print(t)


def _yes(prompt: str) -> bool:
    try:
        return _ask(prompt).strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def interactive_quiz(console: Console, lesson: LessonResult, passage: str) -> dict[str, Any] | None:
    """The no-typing quiz: 2 multiple-choice (a/b/c) + 1 true/false, then an optional bonus round with the
    checked questions that were left over (instant, no model run). Returns the scores (None if no questions)."""
    questions = lesson.questions + [q for q in lesson.spare_questions if q not in lesson.questions]
    quiz, bonus = build_quiz(questions, passage, rng=_rng, key_sentences=lesson.key_sentences)
    if not quiz:
        return None
    console.print(Panel("Answer one question at a time: press a, b or c, or T / F. Kalike checks each answer.",
                        title="QUIZ", border_style="green" if lesson.quiz_step.passed else "red"))
    if len(quiz) < 3:
        console.print(f"[dim]Only {len(quiz)} question(s) could be made as multiple-choice or true/false for this "
                      "passage.[/dim]")
    result = run_quiz(quiz, console, ask=_ask)
    result["questions"] = quiz
    if bonus and _yes(f"\nTry a bonus round with {len(bonus)} more question(s)? (y/n): "):
        result["bonus"] = {**run_quiz(bonus, console, ask=_ask, title="Bonus question"), "questions": bonus}
    return result


def render(console: Console, lesson: LessonResult, m: dict[str, Any], passage: str | None = None,
           interactive: bool = False, show_passage: bool = True) -> dict[str, Any] | None:
    """Pretty terminal output. Uses only numbers from the metrics record `m`.

    The passage is shown first (key sentences highlighted) unless `show_passage` is False. `interactive`
    asks the no-typing quiz (2 multiple-choice + 1 true/false, then a bonus round) instead of printing
    the quiz with an answer key; the scores are returned."""
    net = m["network"]
    if net["offline"]:
        net_text = Text("OFFLINE ✓", style="bold green")
    elif net["checked"]:
        net_text = Text(f"NETWORK ON ✗ ({net['detail']}): turn Wi-Fi off for the demo", style="bold red")
    else:
        net_text = Text(f"network status unknown: {net['detail']}", style="yellow")

    models = ", ".join(f"{name} ({m['quantisation'].get(name)})" for name in m["models"]) or "none"
    if m.get("cached_from_run"):
        source = Text(f"CACHED result of run {m['cached_from_run']} ({m['cached_generated_at']}): no new inference. "
                      "Run without --use-cache to generate live.   ", style="bold yellow")
    else:
        source = Text("Inference: on this device (ExecuTorch, XNNPACK, CPU)   ")
    header = Text.assemble(
        ("Kalike", "bold cyan"), "  offline study companion\n",
        "Model: ", (models, "bold"), f"   Threads: {m['threads']}   Host: {m['host']}\n",
        source, net_text,
    )
    console.print(Panel(header, expand=True))

    if not lesson.passed:
        problems = []
        for name, step in (("Summary", lesson.summary_step), ("Quiz", lesson.quiz_step)):
            if not step.passed:
                problems += [f"{name}: {issue}" for issue in step.report.get("issues", [])[:4]]
        problems += lesson.fallback_log
        console.print(Panel(Text("\n".join(problems) or "Unknown problem.", overflow="fold"),
                            title="Could not make a fully valid lesson", border_style="red"))

    if passage and show_passage:
        console.print(passage_panel(passage, lesson.key_sentences))

    console.print(Panel(lesson.summary or "(no summary)", title=f"SUMMARY  (for Class {lesson.grade})",
                        border_style="green" if lesson.summary_step.passed else "red"))
    if lesson.long_summary_step is not None and m.get("summary_long"):
        _long_summary_parts(console, lesson, m)

    quiz_result = interactive_quiz(console, lesson, passage or "") if interactive and lesson.questions else None
    if interactive and quiz_result is None:
        # Never fall back to typed questions in the child's quiz.
        console.print(Panel("Could not make a multiple-choice quiz for this passage. Read the summary, then try "
                            "another passage.", title="QUIZ", border_style="red"))
    elif quiz_result is None:
        quiz = Text()
        for i, q in enumerate(lesson.questions, 1):
            quiz.append(f"{i}. {TYPE_LABEL.get(q['type'], q['type'])}\n", style="bold")
            quiz.append(f"   {q['q']}\n")
            if i < len(lesson.questions):
                quiz.append("\n")
        console.print(Panel(quiz if lesson.questions else "(no questions)", title="QUIZ",
                            border_style="green" if lesson.quiz_step.passed else "red"))

        key = Text()
        for i, q in enumerate(lesson.questions, 1):
            key.append(f"{i}. {q['answer']}\n")
        if lesson.questions:
            console.print(Panel(key, title="Answer key", border_style="dim"))

    s, qz = m["summary"], m["quiz"]
    title = (f"METRICS (measured in the original run {m['cached_from_run']})" if m.get("cached_from_run")
             else "METRICS (measured in this run)")
    t = Table(title=title, show_header=True, header_style="bold")
    t.add_column("")
    t.add_column("Summary", justify="right")
    t.add_column("Quiz", justify="right")
    t.add_row("Model (final attempt)", _fmt(s["model"]), _fmt(qz["model"]))
    t.add_row("Model load time", _fmt(s["model_load_s"], " s"), _fmt(qz["model_load_s"], " s"))
    t.add_row("Time to first token", _fmt(s["ttft_s"], " s"), _fmt(qz["ttft_s"], " s"))
    t.add_row("Generation speed", _fmt(s["decode_tok_s"], " tok/s"), _fmt(qz["decode_tok_s"], " tok/s"))
    t.add_row("Attempts", str(s["attempts"]), str(qz["attempts"]))
    t.add_row("Time, all attempts", f"{s['generation_s']} s", f"{qz['generation_s']} s")
    console.print(t)

    w = Table(show_header=False, box=None, padding=(0, 2))
    w.add_column(style="bold")
    w.add_column()
    w.add_row("End-to-end time", f"{m['end_to_end_s']} s")
    w.add_row("Peak memory (RAM)", f"{m['peak_rss_mb']} MB")
    for name in m["models"]:
        w.add_row(f"Model file {name}", _fmt(m["pte_mb"].get(name), " MB"))
    if m["grounding"]:
        w.add_row("Grounding (%)", f"avg {m['grounding_avg']}  ({', '.join(str(g) for g in m['grounding'])})")
    console.print(w)

    rp, rs = m["readability"]["passage"], m["readability"]["summary"]
    if m["readability"].get("error"):
        console.print(f"[yellow]Reading level unavailable: {m['readability']['error']}[/yellow]")
    elif rs:
        console.print(
            f"Reading level: Class {rp['class_level']} → Class {rs['class_level']}   "
            f"(Flesch-Kincaid {rp['fk_grade']} → {rs['fk_grade']}; "
            f"{rp['words']} → {rs['words']} words; "
            f"{rp['avg_sentence_words']} → {rs['avg_sentence_words']} words per sentence)"
        )
        rl = m["readability"].get("summary_long")
        if rl:
            console.print(f"Long summary reading level: Class {rl['class_level']}   "
                          f"(Flesch-Kincaid {rl['fk_grade']}; {rl['words']} words)")
    console.print(f"[dim]Logged to results/runs.jsonl as run {m['run_id']}.[/dim]")
    return quiz_result


def cmd_run(args: argparse.Namespace) -> int:
    """`kalike run`."""
    console = Console()
    try:
        config = load_config(args.config)
        if args.model:
            config.model(args.model)  # unknown name -> ConfigError with the valid names
        passage = _read_passage(args.passage)
        _check_runtime(config, args.model)
    except (SetupError, ConfigError) as e:
        # overflow="fold": wrap long paths instead of cutting them off with "…"
        console.print(Panel(Text(str(e), overflow="fold"), title="Cannot start", border_style="red"))
        return 2

    lesson, metrics = _make_lesson(console, config, passage, args.grade, args.model, str(args.passage),
                                   args.use_cache, args.long_summary, quiet=args.json)

    if args.json:
        print(json.dumps({"lesson": lesson.to_dict(), "metrics": metrics}, indent=2))
    else:
        render(console, lesson, metrics, passage=passage, interactive=args.interactive,
               show_passage=not args.no_passage)
    return 0 if lesson.passed else 1


def _make_lesson(console: Console, config: Config, passage: str, grade: int, model: str | None, source: str,
                 use_cache: bool, long_summary: bool, quiet: bool = False,
                 extra: dict[str, Any] | None = None) -> tuple[LessonResult, dict[str, Any]]:
    """Make (or, with use_cache, reuse) a lesson, build its metrics record and log it to runs.jsonl."""
    from kalike import cache

    net = network_status()
    key = cache.cache_key(passage, grade, config, model, long_summary)
    hit = cache.load(key, config) if use_cache else None
    if hit:
        lesson, original = hit
        # A new record for the cache hit: the ORIGINAL measured numbers, clearly marked, plus now's network.
        metrics = {**original, "phase": "5-lesson-cached", "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                   "cached_from_run": original["run_id"], "cached_generated_at": original["timestamp"],
                   "network": {"offline": net.offline, "checked": net.checked, "detail": net.detail}}
    else:
        def make() -> LessonResult:
            return run(passage, grade, config, model=model, source=source, long_summary=long_summary)
        if quiet:
            lesson = make()
        else:
            with console.status("Making the lesson on this device…"):
                lesson = make()
        metrics = lesson_metrics(lesson, passage, config, net=net, extra=extra)
        cache.save(key, lesson, metrics, config)
    write_metrics(metrics)
    return lesson, metrics


def _next_name(folder: Path, wanted: str | None) -> str:
    """A file name (without .txt) not used yet in `folder`: passage_01, passage_02, ... or a slug of `wanted`."""
    taken = {p.stem for p in folder.glob("*.txt")}
    if wanted:
        base = re.sub(r"[^a-z0-9]+", "_", wanted.lower()).strip("_") or "passage"
        name, i = base, 2
        while name in taken:
            name, i = f"{base}_{i}", i + 1
        return name
    nums = [int(m.group(1)) for s in taken if (m := re.fullmatch(r"passage_(\d+)", s))]
    return f"passage_{(max(nums) + 1 if nums else 1):02d}"


def _read_pasted_passage(console: Console) -> str:
    console.print(Panel("Paste the passage below.\nWhen you are done, type [bold]END[/bold] on a new line and "
                        "press Enter (or press Ctrl+D).", title="New passage", border_style="cyan"))
    lines: list[str] = []
    while True:
        try:
            line = _ask("")
        except EOFError:
            break
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _ask_grade(console: Console) -> int | None:
    while True:
        try:
            raw = _ask("Which class is the student in? (1-10): ").strip()
        except EOFError:
            return None
        if raw.isdigit() and 1 <= int(raw) <= 10:
            return int(raw)
        console.print("[yellow]Please type a number from 1 to 10.[/yellow]")


def cmd_event(args: argparse.Namespace) -> int:
    """`kalike event`: paste (or give) a passage; it is named, saved, turned into a lesson, shown with an
    interactive quiz, and the lesson + quiz score are saved under results/event/. One command for the day."""
    console = Console()
    try:
        config = load_config(args.config)
        if args.model:
            config.model(args.model)
        _check_runtime(config, args.model)
        passage = _read_passage(args.file) if args.file else _read_pasted_passage(console)
        if not passage.strip():
            raise SetupError("No passage was given.\nFix: paste the passage text, then type END on a new line.")
    except (SetupError, ConfigError) as e:
        console.print(Panel(Text(str(e), overflow="fold"), title="Cannot start", border_style="red"))
        return 2
    except KeyboardInterrupt:
        console.print("\nStopped.")
        return 130

    words = len(passage.split())
    if not 150 <= words <= 300:
        console.print(f"[yellow]Note: the passage has {words} words (Kalike is tuned for 150-300). Continuing.[/yellow]")
    grade = args.grade or _ask_grade(console)
    if grade is None:
        console.print("Stopped: no class given.")
        return 2

    root = config.path.parent
    passages_dir, results_dir = root / "data" / "event", root / "results" / "event"
    passages_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    name = _next_name(passages_dir, args.name)
    passage_file = passages_dir / f"{name}.txt"
    passage_file.write_text(passage.strip() + "\n", encoding="utf-8")
    console.print(f"Saved the passage as [bold]{passage_file.relative_to(root)}[/bold] (Class {grade}).")

    lesson, metrics = _make_lesson(console, config, passage, grade, args.model, str(passage_file),
                                   args.use_cache, not args.short_only, extra={"event_name": name})
    out = results_dir / f"{name}.json"
    record = {"passage_file": str(passage_file.relative_to(root)), "lesson": lesson.to_dict(), "metrics": metrics}
    out.write_text(json.dumps(record, indent=1))  # saved before the quiz, in case it is interrupted

    quiz_result = render(console, lesson, metrics, passage=passage, interactive=not args.no_quiz)
    if quiz_result is not None:
        record["quiz_attempt"] = {**quiz_result, "timestamp": datetime.now().astimezone().isoformat(timespec="seconds")}
        out.write_text(json.dumps(record, indent=1))
    console.print(Panel(
        f"Passage:  {passage_file.relative_to(root)}\nLesson:   {out.relative_to(root)}"
        + ("  (with the quiz score)" if quiz_result is not None else "")
        + f"\nLog:      results/runs.jsonl (run {metrics['run_id']})\n"
        f"Pitch numbers: python scripts/pitch_numbers.py --passage {name}",
        title="Saved", border_style="cyan"))
    return 0 if lesson.passed else 1


def _int_list(text: str) -> list[int]:
    vals = [int(x) for x in text.split(",") if x.strip()]
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"'{text}' must be a comma-separated list of positive numbers, e.g. 1,2,4")
    return vals


def cmd_bench(args: argparse.Namespace) -> int:
    """`kalike bench`."""
    from kalike.bench import BenchPlan, collect_passages, estimate_seconds, run_bench, summarise, table_markdown

    console = Console()
    try:
        config = load_config(args.config)
        models = [m.strip() for m in args.models.split(",")] if args.models else [m.name for m in config.models]
        for name in models:
            model = config.model(name)  # unknown names fail here, even in a dry run
            if not args.dry_run:  # a dry run only prints the plan, so it needs no runner or model files
                _check_runtime(config, model.name)
        threads = [4] if args.quick else _int_list(args.threads or str(config.generation.get("threads", 4)))
        repeats = 1 if args.quick else args.repeats
        if repeats < 1:
            raise ValueError("--repeats must be 1 or more")
        passages = collect_passages(args.passages, args.quick, args.grade)
    except (SetupError, ConfigError, ValueError, FileNotFoundError) as e:
        console.print(Panel(Text(str(e), overflow="fold"), title="Cannot start bench", border_style="red"))
        return 2

    from kalike.config import detect_host
    from kalike.pipeline import DEFAULT_LOG

    plan = BenchPlan(passages, models, threads, repeats)
    host = detect_host()
    est, basis = estimate_seconds(plan, host, DEFAULT_LOG)
    console.print(
        f"[bold]Bench on {host}[/bold]: {plan.total_runs} lessons = {len(passages)} passages × {len(models)} models "
        f"× {len(threads)} thread settings × {repeats} repeats.\n"
        f"Estimated time: about {est / 60:.0f} min ({basis}).\nPassages: "
        + ", ".join(f"{p.name} (Class {g})" for p, g in passages)
    )
    if args.dry_run:
        return 0
    records, out = run_bench(plan, config, host=host, progress=console.print)
    if records:
        console.print("\n" + table_markdown(summarise(records)))
    console.print(f"\nResults written to {out}")
    return 0 if records else 1


def cmd_preflight(args: argparse.Namespace) -> int:
    """`kalike preflight`."""
    from kalike.preflight import FAIL, OK, WARN, run_preflight

    console = Console()
    try:
        config = load_config(args.config)
    except ConfigError as e:
        console.print(Panel(Text(str(e), overflow="fold"), title="Cannot start preflight", border_style="red"))
        return 2
    style = {OK: "green", WARN: "yellow", FAIL: "bold red"}
    with console.status("Checking this device…"):
        checks = run_preflight(config, fast=args.fast)
    for c in checks:
        console.print(Text.assemble((f"{c.status} ", style[c.status]), (f"{c.name}: ", "bold"), c.detail))
        if c.fix and c.status != OK:
            console.print(Text(f"    fix: {c.fix}", style="dim"), overflow="fold")
    fails = sum(c.status == FAIL for c in checks)
    warns = sum(c.status == WARN for c in checks)
    verdict = "READY" if not fails else "NOT READY"
    console.print(f"\n[bold {'green' if not fails else 'red'}]{verdict}[/]: {fails} problem(s), {warns} warning(s).")
    return 0 if not fails else 1


def cmd_later(phase: str):
    def handler(args: argparse.Namespace) -> int:
        print(f"Not built yet: this command arrives in {phase}.", file=sys.stderr)
        return 2
    return handler


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for all subcommands."""
    ap = argparse.ArgumentParser(prog="kalike", description="Offline summary + quiz for a textbook passage.")
    sub = ap.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="make a summary and quiz for one passage")
    r.add_argument("--passage", type=Path, required=True, help="plain-text passage file")
    r.add_argument("--grade", type=int, required=True, help="the student's class, e.g. 6")
    r.add_argument("--model", help="model name from config.yaml (default: the fallback chain)")
    r.add_argument("--json", action="store_true", help="print the full result as JSON")
    r.add_argument("--use-cache", action="store_true",
                   help="show a saved VALID lesson for this exact passage/class/models/code if one exists "
                        "(marked CACHED; no new inference). Valid live lessons are always saved.")
    r.add_argument("--interactive", action="store_true",
                   help="ask the quiz one question at a time and check the typed answers")
    r.add_argument("--long-summary", action="store_true",
                   help="also write a summary about twice as long, with a short-vs-long comparison")
    r.add_argument("--no-passage", action="store_true", help="do not print the passage above the lesson")
    r.add_argument("--config", help="path to config.yaml")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("event", help="paste a passage: it is saved, named and turned into an interactive lesson")
    e.add_argument("--file", type=Path, help="read the passage from this file instead of pasting it")
    e.add_argument("--grade", type=int, help="the student's class (asked if not given)")
    e.add_argument("--name", help="file name for the passage (default: passage_01, passage_02, ...)")
    e.add_argument("--model", help="model name from config.yaml (default: the fallback chain)")
    e.add_argument("--short-only", action="store_true",
                   help="skip the long summary (by default both the short and the long summary are made)")
    e.add_argument("--long-summary", action="store_true", help=argparse.SUPPRESS)  # old flag: now the default
    e.add_argument("--no-quiz", action="store_true", help="print the quiz and answer key instead of asking it")
    e.add_argument("--use-cache", action="store_true", help="reuse a saved valid lesson (marked CACHED)")
    e.add_argument("--config", help="path to config.yaml")
    e.set_defaults(func=cmd_event)

    b = sub.add_parser("bench", help="benchmark passages x models x threads x repeats")
    b.add_argument("--passages", type=Path, nargs="+", default=[Path("data/passages")],
                   help="passage files and/or folders of .txt files (default: data/passages)")
    b.add_argument("--models", help="comma-separated model names (default: the fallback chain)")
    b.add_argument("--threads", help="comma-separated thread counts, e.g. 1,2,4 (default: config)")
    b.add_argument("--repeats", type=int, default=1)
    b.add_argument("--grade", type=int, default=6, help="class for passages not listed in grades.yaml")
    b.add_argument("--quick", action="store_true", help="2 passages per folder, 1 repeat, 4 threads")
    b.add_argument("--dry-run", action="store_true", help="show the plan and time estimate, run nothing")
    b.add_argument("--config", help="path to config.yaml")
    b.set_defaults(func=cmd_bench)
    pf = sub.add_parser("preflight", help="check this device before a demo")
    pf.add_argument("--fast", action="store_true", help="skip sha256 hashing and the smoke test")
    pf.add_argument("--config", help="path to config.yaml")
    pf.set_defaults(func=cmd_preflight)
    return ap


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `kalike` command."""
    args = build_parser().parse_args(argv)
    if getattr(args, "grade", 1) is not None and getattr(args, "grade", 1) < 1:
        print("Error: --grade must be 1 or more.", file=sys.stderr)
        return 2
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())

"""One metrics record per lesson. The CLI shows ONLY numbers from this record, and the same record is
written to results/runs.jsonl, so every number on screen can be found in the log."""
from __future__ import annotations

import datetime
import platform
from pathlib import Path
from typing import Any

from kalike.config import Config, ConfigError, detect_host
from kalike.netcheck import NetStatus, network_status
from kalike.pipeline import LessonResult, StepResult
from kalike.readability import ReadabilityUnavailable, reading_stats
from kalike.runner import log_run


def _pte_mb(config: Config, name: str) -> float | None:
    try:
        pte = config.model(name).pte
    except ConfigError:
        return None
    return round(pte.stat().st_size / 2**20, 1) if pte.is_file() else None


def _step(step: StepResult) -> dict[str, Any]:
    """Per-step numbers. Generation time is summed over all attempts; the runner stats (load,
    first token, speed) are from the attempt that produced the final output."""
    s = step.stats
    return {
        "model": step.model,
        "passed": step.passed,
        "attempts": step.attempts,
        "generation_s": round(step.wall_time_s, 1),
        "model_load_s": s.get("model_load_s"),
        "ttft_s": s.get("ttft_s"),
        "decode_tok_s": round(s["decode_tok_s"], 1) if "decode_tok_s" in s else None,
        "prompt_tokens": s.get("prompt_tokens"),
        "generated_tokens": s.get("generated_tokens"),
        "peak_rss_mb": round(step.peak_rss_mb, 1),
    }


def lesson_metrics(
    lesson: LessonResult,
    passage: str,
    config: Config,
    net: NetStatus | None = None,
    host: str | None = None,
    phase: str = "5-lesson",
    threads: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the metrics record for one lesson. `extra` fields (e.g. bench_id) are added as-is."""
    net = net or network_status()
    models = lesson.models_used
    try:
        passage_stats = reading_stats(passage).to_dict()
        summary_stats = reading_stats(lesson.summary).to_dict() if lesson.summary else None
        long_stats = reading_stats(lesson.long_summary).to_dict() if lesson.long_summary else None
        readability_error = None
    except ReadabilityUnavailable as e:
        passage_stats = summary_stats = long_stats = None
        readability_error = str(e)
    long_step = lesson.long_summary_step
    grounding = [round(g, 1) for g in lesson.grounding]
    quant = {}
    for m in models:
        try:
            quant[m] = config.model(m).quantisation
        except ConfigError:
            quant[m] = None
    return {
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "phase": phase,
        "host": host or detect_host(),
        "host_detail": f"{platform.machine()} {platform.node()}",
        "run_id": lesson.run_id,
        "passage_id": lesson.passage_id,
        "grade": lesson.grade,
        "passed": lesson.passed,
        "models": models,
        "question_models": lesson.question_models,
        "quantisation": quant,
        "pte_mb": {m: _pte_mb(config, m) for m in models},
        "threads": int(threads if threads is not None else config.generation.get("threads", 4)),
        "summary": _step(lesson.summary_step),
        "quiz": _step(lesson.quiz_step),
        "end_to_end_s": round(lesson.total_wall_time_s, 1),
        "summary_long": _step(long_step) if long_step else None,
        "peak_rss_mb": round(max(lesson.summary_step.peak_rss_mb, lesson.quiz_step.peak_rss_mb,
                                 long_step.peak_rss_mb if long_step else 0.0), 1),
        "grounding": grounding,
        "grounding_avg": round(sum(grounding) / len(grounding), 1) if grounding else None,
        "readability": {"passage": passage_stats, "summary": summary_stats, "summary_long": long_stats,
                        "error": readability_error},
        "network": {"offline": net.offline, "checked": net.checked, "detail": net.detail},
        "first_try_pass": lesson.passed and lesson.summary_step.attempts == 1 and lesson.quiz_step.attempts == 1,
        **(extra or {}),
    }


def write_metrics(record: dict[str, Any], path: Path | None = None) -> None:
    """Append the lesson record to results/runs.jsonl (or `path`)."""
    if path is None:
        log_run(record)
    else:
        log_run(record, path)

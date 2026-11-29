"""`kalike bench`: run every passage x model x threads x repeat, log everything, write a results table.

    kalike bench --passages data/passages --models llama32_1b,qwen3_17b --threads 1,2,4 --repeats 3
    kalike bench --quick            (2 passages, 1 repeat, 4 threads)

Each benchmark lesson uses ONE model (no fallback), so every number belongs to that model.
Results go to a new timestamped file results/results_<YYYYmmdd-HHMMSS>.md; nothing is overwritten.
"""
from __future__ import annotations

import datetime
import json
import statistics
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from kalike.config import REPO_ROOT, Config, detect_host
from kalike.metrics import lesson_metrics, write_metrics
from kalike.netcheck import network_status
from kalike.pipeline import DEFAULT_LOG, run
from kalike.runner import Runner

DEFAULT_SECONDS_PER_LESSON = 90.0  # used for the time estimate only when no earlier run exists
RESULTS_DIR = REPO_ROOT / "results"


@dataclass
class BenchPlan:
    """What to run."""

    passages: list[tuple[Path, int]]  # (file, grade)
    models: list[str]
    threads: list[int]
    repeats: int

    @property
    def total_runs(self) -> int:
        """Number of lessons the plan will make."""
        return len(self.passages) * len(self.models) * len(self.threads) * self.repeats


def _grades_for(directory: Path) -> dict[str, int]:
    f = directory / "grades.yaml"
    if f.is_file():
        data = yaml.safe_load(f.read_text()) or {}
        return {str(k): int(v) for k, v in data.items()}
    return {}


def collect_passages(paths: list[Path], quick: bool, default_grade: int) -> list[tuple[Path, int]]:
    """Expand directories to their *.txt files (sorted). --quick keeps 2 files per directory;
    files named directly are always kept. Grades come from grades.yaml next to the file, else default."""
    out: list[tuple[Path, int]] = []
    for p in paths:
        if p.is_dir():
            files = sorted(p.glob("*.txt"))
            if quick:
                files = files[:2]
        elif p.is_file():
            files = [p]
        else:
            raise FileNotFoundError(f"Passage path not found: {p}")
        for f in files:
            out.append((f, _grades_for(f.parent).get(f.name, default_grade)))
    if not out:
        raise FileNotFoundError("No .txt passages found in: " + ", ".join(str(p) for p in paths))
    return out


def _records(log_path: Path, phases: tuple[str, ...]) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    rows = []
    for line in log_path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("phase") in phases:
            rows.append(r)
    return rows


def estimate_seconds(plan: BenchPlan, host: str, log_path: Path) -> tuple[float, str]:
    """Rough total time from earlier lessons on this host (median end-to-end per model)."""
    earlier = [r for r in _records(log_path, ("5-lesson", "6-bench")) if r.get("host") == host]
    total, based = 0.0, []
    for model in plan.models:
        times = [r["end_to_end_s"] for r in earlier if r.get("models") == [model] and r.get("end_to_end_s")]
        per = statistics.median(times) if times else DEFAULT_SECONDS_PER_LESSON
        based.append(f"{model}: {per:.0f} s/lesson ({'median of ' + str(len(times)) + ' earlier runs' if times else 'no earlier runs, assumed'})")
        total += per * len(plan.passages) * len(plan.threads) * plan.repeats
    return total, "; ".join(based)


def _median(values: list[Any]) -> float | None:
    vals = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.median(vals), 2) if vals else None


def summarise(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (model, quantisation, threads): medians over all passages and repeats, with n."""
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        model = r["models"][0] if r.get("models") else r.get("bench_model", "?")
        key = (model, (r.get("quantisation") or {}).get(model), r.get("threads"))
        groups.setdefault(key, []).append(r)
    rows = []
    for (model, quant, threads), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][2] or 0)):
        fk_drop = [
            r["readability"]["passage"]["fk_grade"] - r["readability"]["summary"]["fk_grade"]
            for r in rs if r.get("readability", {}).get("summary") and r["readability"].get("passage")
        ]
        rows.append({
            "model": model, "quant": quant, "threads": threads, "n": len(rs),
            "pte_mb": _median([(r.get("pte_mb") or {}).get(model) for r in rs]),
            "load_s": _median([r["summary"].get("model_load_s") for r in rs]),
            "ttft_s": _median([r["summary"].get("ttft_s") for r in rs]),
            "tok_s": _median([r["summary"].get("decode_tok_s") for r in rs]),
            "e2e_s": _median([r.get("end_to_end_s") for r in rs]),
            "ram_mb": _median([r.get("peak_rss_mb") for r in rs]),
            "grounding": _median([r.get("grounding_avg") for r in rs]),
            "first_try_pct": round(100 * sum(bool(r.get("first_try_pass")) for r in rs) / len(rs)),
            "pass_pct": round(100 * sum(bool(r.get("passed")) for r in rs) / len(rs)),
            "fk_drop": _median(fk_drop),
        })
    return rows


COLUMNS = [
    ("Model", "model"), ("Quant", "quant"), ("Threads", "threads"), (".pte MB", "pte_mb"), ("Load s", "load_s"),
    ("TTFT s", "ttft_s"), ("tok/s", "tok_s"), ("End-to-end s", "e2e_s"), ("Peak RAM MB", "ram_mb"),
    ("Grounding avg", "grounding"), ("First-try pass %", "first_try_pct"), ("Pass %", "pass_pct"),
    ("FK grade drop", "fk_drop"), ("n", "n"),
]


def _cell(v: Any) -> str:
    return "–" if v is None else str(v)


def table_markdown(rows: list[dict[str, Any]]) -> str:
    """Markdown table for summarised rows."""
    head = "| " + " | ".join(c for c, _ in COLUMNS) + " |"
    sep = "|" + "|".join("---" for _ in COLUMNS) + "|"
    body = ["| " + " | ".join(_cell(r[k]) for _, k in COLUMNS) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def findings(rows: list[dict[str, Any]]) -> list[str]:
    """Plain statements of what the numbers show. No speculation."""
    out: list[str] = []
    timed = [r for r in rows if r["e2e_s"] is not None]
    if timed:
        f = min(timed, key=lambda r: r["e2e_s"])
        out.append(f"Fastest end-to-end: {f['model']} with {f['threads']} threads, median {f['e2e_s']} s per lesson (n={f['n']}).")
    if rows:
        b = max(rows, key=lambda r: (r["first_try_pct"], r["pass_pct"]))
        out.append(f"Highest first-try pass rate: {b['model']} with {b['threads']} threads, {b['first_try_pct']}% "
                   f"(pass rate after retries {b['pass_pct']}%, n={b['n']}).")
    for model in dict.fromkeys(r["model"] for r in rows):
        mr = [r for r in rows if r["model"] == model and r["tok_s"] is not None]
        if len(mr) > 1:
            speeds = ", ".join(f"{r['threads']} threads {r['tok_s']} tok/s" for r in sorted(mr, key=lambda r: r["threads"]))
            best = max(mr, key=lambda r: r["tok_s"])
            out.append(f"{model} generation speed by threads: {speeds}; fastest at {best['threads']} threads.")
    mem = [r for r in rows if r["ram_mb"] is not None]
    if mem:
        m = min(mem, key=lambda r: r["ram_mb"])
        out.append(f"Lowest peak RAM: {m['model']}, median {m['ram_mb']} MB.")
    return out


def results_markdown(by_host: dict[str, tuple[str, list[dict[str, Any]]]], note: str = "") -> str:
    """The whole results file: one table + findings per host."""
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    parts = [
        "# Kalike benchmark results",
        "",
        f"Written {now}. Every number comes from results/runs.jsonl (phase `6-bench`). {note}".strip(),
        "",
        "Columns: medians over all passages and repeats of each configuration; `n` = lessons measured. "
        "Load s, TTFT s and tok/s are from the summary step's final llama_main call. End-to-end s is the whole "
        "lesson including retries. Each lesson uses one model only (no fallback). First-try pass % = summary and "
        "quiz both valid on their first attempt; Pass % = valid lesson within the retries. FK grade drop = "
        "Flesch-Kincaid grade of the passage minus that of the summary.",
    ]
    for host, (bench_id, records) in by_host.items():
        rows = summarise(records)
        first, last = min(r["timestamp"] for r in records), max(r["timestamp"] for r in records)
        passages = sorted({r["passage_id"] for r in records})
        parts += [
            "", f"## Host: {host}", "",
            f"Bench `{bench_id}`, {first[:10]} ({first[11:16]}–{last[11:16]}), "
            f"{records[0].get('host_detail', '')}, passages: {', '.join(passages)}.",
            "", table_markdown(rows), "", "### Findings", "",
            *[f"- {line}" for line in findings(rows)],
        ]
    return "\n".join(parts) + "\n"


def latest_bench_per_host(log_path: Path) -> dict[str, tuple[str, list[dict[str, Any]]]]:
    """For each host in the log, the records of its most recent bench run."""
    by_bench: dict[str, list[dict]] = {}
    for r in _records(log_path, ("6-bench",)):
        by_bench.setdefault(r.get("bench_id", "?"), []).append(r)
    latest: dict[str, tuple[str, list[dict]]] = {}
    for bench_id, rs in sorted(by_bench.items(), key=lambda kv: max(r["timestamp"] for r in kv[1])):
        latest[rs[0].get("host", "?")] = (bench_id, rs)
    return latest


def _new_results_path(results_dir: Path) -> Path:
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = results_dir / f"results_{stamp}.md"
    i = 2
    while path.exists():
        path = results_dir / f"results_{stamp}_{i}.md"
        i += 1
    return path


def run_bench(
    plan: BenchPlan,
    config: Config,
    log_path: Path = DEFAULT_LOG,
    results_dir: Path = RESULTS_DIR,
    host: str | None = None,
    runners: dict[str, Runner] | None = None,
    progress: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], Path]:
    """Run the plan, log every lesson, and write a new results file. Returns (records, results path).
    Ctrl-C stops early but still writes the results measured so far."""
    host = host or detect_host()
    bench_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    net = network_status()
    records: list[dict[str, Any]] = []
    note = ""
    i = 0
    try:
        for path, grade in plan.passages:
            text = path.read_text(encoding="utf-8")
            for model in plan.models:
                for threads in plan.threads:
                    for rep in range(1, plan.repeats + 1):
                        i += 1
                        extra = {"bench_id": bench_id, "repeat": rep}
                        lesson = run(text, grade, config, model=model, fallback=False, threads=threads,
                                     runners=runners, log_path=log_path, source=str(path), extra_log=extra)
                        m = lesson_metrics(lesson, text, config, net=net, host=host, phase="6-bench",
                                           threads=threads, extra=extra)
                        write_metrics(m, log_path)
                        records.append(m)
                        progress(f"[{i}/{plan.total_runs}] {path.name} {model} {threads}t rep {rep}: "
                                 f"{'pass' if lesson.passed else 'FAIL'}, {m['end_to_end_s']} s")
    except KeyboardInterrupt:
        note = f"Interrupted after {len(records)} of {plan.total_runs} lessons."
        progress(note)

    by_host = latest_bench_per_host(log_path) if log_path and log_path.is_file() else {}
    if records:
        by_host[host] = (bench_id, records)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = _new_results_path(results_dir)
    out.write_text(results_markdown(by_host, note))
    return records, out

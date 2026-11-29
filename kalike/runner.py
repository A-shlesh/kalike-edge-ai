"""Talk to the model: run the ExecuTorch `llama_main` binary as a subprocess, or a mock for tests.

Facts this module relies on (checked in Phase 1, see docs/PHASE1_NOTES.md):
- llama_main echoes the prompt to stdout, then the answer, then an end token, then one
  `PyTorchObserver {json}` line with the timing stats.
- llama_main applies no chat template (kalike.prompts does that) and has no seed flag.

Command line (real run, logged to results/runs.jsonl):
    python -m kalike.runner --model llama32_1b --prompt "Say hello"
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import psutil

from kalike.config import REPO_ROOT, Config, ConfigError, ModelSpec, detect_host, load_config
from kalike.prompts import chat_prompt

POLL_S = 0.05  # RSS polling interval (50 ms)
STATS_MARKER = "PyTorchObserver"
SPECIAL_TOKEN_RE = re.compile(r"<\|[A-Za-z0-9_]+\|>|</?think>|<bos>|<eos>|<end_of_turn>|<start_of_turn>")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
# Where the answer starts in the echo, per family (used only if the echo is not an exact prompt copy).
ANSWER_ANCHORS = {
    "llama3": "<|start_header_id|>assistant<|end_header_id|>",
    "qwen3": "<|im_start|>assistant",
}


class RunnerError(RuntimeError):
    """The runner cannot start (missing binary, model or tokenizer). The message says how to fix it."""


@dataclass
class GenerationResult:
    """Everything one generate() call produced. `error` is None when the run succeeded."""

    text: str
    raw_stdout: str
    raw_stderr: str
    wall_time_s: float
    stats: dict[str, float | int] = field(default_factory=dict)
    peak_rss_mb: float = 0.0
    returncode: int | None = 0
    error: str | None = None
    model: str = ""

    @property
    def ok(self) -> bool:
        """True when the process finished normally and produced no error."""
        return self.error is None and self.returncode == 0


class Runner(Protocol):
    """Anything that turns a prompt into a GenerationResult."""

    name: str

    def generate(self, prompt: str, max_new_tokens: int, temperature: float | None = None) -> GenerationResult:
        """Generate up to `max_new_tokens` tokens for an already-formatted prompt."""
        ...


def parse_stats(stdout: str, wall_time_s: float | None = None) -> dict[str, float | int]:
    """Parse the last `PyTorchObserver {json}` line into seconds and tokens/sec. Returns {} if absent.

    If `wall_time_s` (the measured process time) is given, any timing that is negative or longer than
    the whole run is impossible and is dropped (listed under "dropped_stats"), never reported. Seen in a
    real run under arm64 emulation: first_token - inference_start came out as 20191.9 s in a 68 s run.
    """
    lines = [ln for ln in stdout.splitlines() if ln.startswith(STATS_MARKER)]
    if not lines:
        return {}
    try:
        raw = json.loads(lines[-1][len(STATS_MARKER):].strip())
    except json.JSONDecodeError:
        return {}
    unit = float(raw.get("SCALING_FACTOR_UNITS_PER_SECOND", 1000))

    def span(start: str, end: str) -> float | None:
        if start in raw and end in raw:
            return round((raw[end] - raw[start]) / unit, 3)
        return None

    stats: dict[str, float | int] = {
        "model_load_s": span("model_load_start_ms", "model_load_end_ms"),
        "ttft_s": span("inference_start_ms", "first_token_ms"),
        "prefill_s": span("inference_start_ms", "prompt_eval_end_ms"),
        "inference_s": span("inference_start_ms", "inference_end_ms"),
        "prefill_tok_s": raw.get("prefill_token_per_sec"),
        "decode_tok_s": raw.get("decode_token_per_sec"),
        "prompt_tokens": raw.get("prompt_tokens"),
        "generated_tokens": raw.get("generated_tokens"),
    }
    stats = {k: v for k, v in stats.items() if v is not None}
    if wall_time_s is not None:
        bad = [k for k in ("model_load_s", "ttft_s", "prefill_s", "inference_s")
               if k in stats and not 0 <= stats[k] <= wall_time_s + 1.0]
        for k in bad:
            del stats[k]
        if bad:
            stats["dropped_stats"] = bad
    return stats


def extract_answer(stdout: str, prompt: str, family: str | None = None) -> str:
    """Return only the model's answer: drop the echoed prompt, the stats line and special tokens."""
    body = stdout
    cut = body.rfind(STATS_MARKER)
    if cut != -1:
        body = body[:cut]
    if body.startswith(prompt):
        body = body[len(prompt):]
    elif prompt and prompt in body:
        body = body[body.find(prompt) + len(prompt):]
    elif family in ANSWER_ANCHORS and ANSWER_ANCHORS[family] in body:
        body = body[body.rfind(ANSWER_ANCHORS[family]) + len(ANSWER_ANCHORS[family]):]
    body = THINK_BLOCK_RE.sub("", body)
    body = SPECIAL_TOKEN_RE.sub("", body)
    # llama_main can print a multi-byte character (e.g. an emoji) incompletely; decoding turns the
    # broken bytes into U+FFFD, which is never real text, so drop it.
    body = body.replace("�", "")
    return body.strip()


ERROR_LINE_RE = re.compile(r"(^E\d*\s|error|failed|not found|cannot|invalid|abort)", re.IGNORECASE)
NOISE_RE = re.compile(r"re2|regex|fallback|absl::InitializeLog|PCRE2", re.IGNORECASE)


def exit_error(returncode: int, stderr: str) -> str:
    """A useful message for a failed llama_main run: its last real error line, ignoring the tokenizer's
    harmless regex messages. If there is none (seen in Phase 9: a truncated .pte makes llama_main exit
    with code 1 and print no error at all), say what is most likely wrong and how to check."""
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    real = [ln for ln in lines if ERROR_LINE_RE.search(ln) and not NOISE_RE.search(ln)]
    if real:
        return f"llama_main exited with code {returncode}: {real[-1][:200]}"
    return (f"llama_main exited with code {returncode} without an error message. Most likely the model "
            "file is incomplete or corrupted, or does not match this runner. Fix: run `kalike preflight` "
            "to check the model checksums, and copy the model again if it fails.")


def _tree_rss(proc: psutil.Process) -> int:
    """Resident memory of a process plus its children, in bytes (0 if it already exited)."""
    total = 0
    try:
        for p in [proc, *proc.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total


class LlamaMainRunner:
    """Runs one model through the llama_main binary. Flag names and defaults come from config.yaml."""

    def __init__(
        self,
        spec: ModelSpec,
        config: Config,
        threads: int | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self.config = config
        gen = config.generation
        self.threads = int(threads if threads is not None else gen.get("threads", 4))
        self.timeout_s = float(timeout_s if timeout_s is not None else gen.get("timeout_s", 120))
        self.default_temperature = float(gen.get("temperature", 0))
        self.seq_len = int(gen.get("seq_len", 2048))
        self._check_files()

    def _check_files(self) -> None:
        binary = self.config.binary
        if not binary.is_file():
            raise RunnerError(
                f"llama_main not found at {binary}. Fix: build it with scripts/build_runner_host.sh "
                "(or point runner.binary in config.yaml at your build)."
            )
        if not os.access(binary, os.X_OK):
            raise RunnerError(f"{binary} is not executable. Fix: chmod +x {binary}")
        for label, path in (("model file", self.spec.pte), ("tokenizer", self.spec.tokenizer)):
            if not path.is_file():
                raise RunnerError(
                    f"{label} for '{self.spec.name}' not found: {path}. Fix: export or download it "
                    "(see docs/PHASE1_NOTES.md), or correct the path in config.yaml."
                )

    def command(self, prompt: str, max_new_tokens: int, temperature: float) -> list[str]:
        """Build the llama_main argument list (no shell). `--flag=value` keeps prompts starting with '-' safe."""
        f = self.config.flags
        return [
            str(self.config.binary),
            f"{f['model']}={self.spec.pte}",
            f"{f['tokenizer']}={self.spec.tokenizer}",
            f"{f['prompt']}={prompt}",
            f"{f['max_new_tokens']}={max_new_tokens}",
            f"{f['temperature']}={temperature}",
            f"{f['threads']}={self.threads}",
        ]

    def generate(self, prompt: str, max_new_tokens: int, temperature: float | None = None) -> GenerationResult:
        """Run llama_main once. Never hangs: the process is killed after timeout_s."""
        max_new_tokens = max(1, min(int(max_new_tokens), self.seq_len - 1))
        temp = self.default_temperature if temperature is None else float(temperature)
        cmd = self.command(prompt, max_new_tokens, temp)

        start = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        ps = psutil.Process(proc.pid)
        peak = 0
        error = None
        while True:
            try:
                stdout, stderr = proc.communicate(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                peak = max(peak, _tree_rss(ps))
                if time.perf_counter() - start > self.timeout_s:
                    proc.kill()
                    stdout, stderr = proc.communicate()
                    error = (
                        f"llama_main timed out after {self.timeout_s:g} s and was stopped. Fix: raise "
                        "generation.timeout_s in config.yaml, or lower max_new_tokens."
                    )
                    break
        wall = time.perf_counter() - start

        if error is None and proc.returncode != 0:
            error = exit_error(proc.returncode, stderr)

        return GenerationResult(
            text=extract_answer(stdout, prompt, self.spec.family),
            raw_stdout=stdout,
            raw_stderr=stderr,
            wall_time_s=round(wall, 3),
            stats=parse_stats(stdout, wall),
            peak_rss_mb=round(peak / 2**20, 1),
            returncode=proc.returncode,
            error=error,
            model=self.name,
        )


class MockRunner:
    """Returns canned text, for tests. No model or binary needed.

    `responses` maps a substring of the prompt to a reply. A list reply is used one item per call
    (the last item repeats), which lets tests script retries. Every prompt is kept in `calls`.
    """

    def __init__(self, responses: dict[str, str | list[str]] | None = None, default: str = "", name: str = "mock"):
        self.responses = {k: (list(v) if isinstance(v, list) else v) for k, v in (responses or {}).items()}
        self.default = default
        self.name = name
        self.calls: list[str] = []

    def generate(self, prompt: str, max_new_tokens: int, temperature: float | None = None) -> GenerationResult:
        """Return the first reply whose key appears in the prompt, else `default`."""
        self.calls.append(prompt)
        text = self.default
        for key, reply in self.responses.items():
            if key in prompt:
                text = (reply.pop(0) if len(reply) > 1 else reply[0]) if isinstance(reply, list) else reply
                break
        return GenerationResult(text=text, raw_stdout=text, raw_stderr="", wall_time_s=0.0, model=self.name)


def log_run(record: dict, path: Path = REPO_ROOT / "results" / "runs.jsonl") -> None:
    """Append one record to results/runs.jsonl."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def run_record(result: GenerationResult, spec: ModelSpec, threads: int, temperature: float, phase: str) -> dict:
    """The runs.jsonl record for one generation (timestamp, host, model, quantisation, threads, numbers)."""
    return {
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": detect_host(),
        "phase": phase,
        "model": spec.name,
        "quantisation": spec.quantisation,
        "threads": threads,
        "temperature": temperature,
        "pte_mb": round(spec.pte.stat().st_size / 2**20, 1) if spec.pte.is_file() else None,
        "wall_time_s": result.wall_time_s,
        "peak_rss_mb": result.peak_rss_mb,
        "returncode": result.returncode,
        "error": result.error,
        "text": result.text,
        **result.stats,
    }


def main(argv: list[str] | None = None) -> int:
    """`python -m kalike.runner`: one real generation, printed and logged."""
    ap = argparse.ArgumentParser(description="Run one prompt through llama_main and print the answer + stats.")
    ap.add_argument("--model", help="model name from config.yaml (default: first in the fallback chain)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--raw", action="store_true", help="send the prompt as-is, without the chat template")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--config")
    ap.add_argument("--no-log", action="store_true", help="do not append to results/runs.jsonl")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
        spec = cfg.model(args.model) if args.model else cfg.lead
        runner = LlamaMainRunner(spec, cfg, threads=args.threads)
    except (ConfigError, RunnerError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    prompt = args.prompt if args.raw else chat_prompt(spec.family, args.prompt)
    result = runner.generate(prompt, args.max_new_tokens)
    if not args.no_log:
        log_run(run_record(result, spec, runner.threads, runner.default_temperature, "2-runner-cli"))

    print(f"model: {spec.name} ({spec.quantisation}), threads: {runner.threads}")
    print(f"answer: {result.text}")
    if result.error:
        print(f"Error: {result.error}", file=sys.stderr)
    summary = {k: v for k, v in asdict(result).items() if k not in ("raw_stdout", "raw_stderr", "text")}
    print("stats:", json.dumps(summary, indent=2))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())

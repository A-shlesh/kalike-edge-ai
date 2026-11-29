"""`kalike preflight`: is this device ready for a demo? One line per check, ✓ / ! / ✗, each ✗ with a fix.

    kalike preflight          all checks, including sha256 of every model file and a 1-prompt smoke test
    kalike preflight --fast   skips the sha256 hashing and the smoke test (a few seconds; for scripts/demo.sh)

Exit code 0 when nothing is ✗ ("!" is a warning that does not block a demo).
"""
from __future__ import annotations

import hashlib
import importlib
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

from kalike.config import Config, detect_host

OK, WARN, FAIL = "✓", "!", "✗"
MIN_FREE_MB = 2500  # Qwen3-1.7B peaks at ~1.9 GB on the laptop; leave room for Python and the OS
DEPS = ["numpy", "rapidfuzz", "textstat", "yaml", "psutil", "rich", "nltk"]
SMOKE_QUESTION = "What is the capital of France? Answer in one word."


@dataclass
class Check:
    """One preflight line."""

    status: str
    name: str
    detail: str
    fix: str = ""


def _glibc_needed(binary: Path) -> str | None:
    """Highest GLIBC_x.y symbol version referenced by a binary (like `strings | grep GLIBC_`)."""
    found = re.findall(rb"GLIBC_(\d+)\.(\d+)", binary.read_bytes())
    if not found:
        return None
    major, minor = max((int(a), int(b)) for a, b in found)
    return f"{major}.{minor}"


def _glibc_system() -> str | None:
    try:
        return os.confstr("CS_GNU_LIBC_VERSION").split()[-1]  # "glibc 2.36" -> "2.36"
    except (ValueError, OSError, AttributeError):
        return None


def _vtuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


def check_binary(config: Config) -> list[Check]:
    """Binary present, executable, starts, and its GLIBC needs are met."""
    b = config.binary
    if not b.is_file():
        return [Check(FAIL, "llama_main", f"not found at {b}",
                      "Copy the bundle's bin/ folder, or build with scripts/build_runner_pi.sh.")]
    if not os.access(b, os.X_OK):
        return [Check(FAIL, "llama_main", f"{b} is not executable", f"chmod +x {b}")]
    out: list[Check] = []
    need, have = _glibc_needed(b), _glibc_system()
    if need and have:
        ok = _vtuple(need) <= _vtuple(have)
        out.append(Check(OK if ok else FAIL, "GLIBC", f"binary needs {need}, system has {have}",
                         "" if ok else "Use the bundle's Bookworm-built binary (scripts/build_runner_pi.sh)."))
    try:
        p = subprocess.run([str(b), "--help"], capture_output=True, text=True, timeout=20)
        text = p.stdout + p.stderr
        if "model_path" in text:
            out.append(Check(OK, "llama_main runs", str(b)))
        else:
            last = next((ln for ln in reversed(text.splitlines()) if ln.strip()), "no output")
            fix = "Missing library: keep libllama_runner.so next to llama_main." if "libllama_runner" in text else \
                "Check the error above; rebuild with scripts/build_runner_pi.sh."
            out.append(Check(FAIL, "llama_main runs", last[:120], fix))
    except (OSError, subprocess.TimeoutExpired) as e:
        out.append(Check(FAIL, "llama_main runs", str(e)[:120], "Wrong architecture? Use the bin/ built for this device."))
    return out


def _checksums(models_dir: Path) -> dict[str, str]:
    f = models_dir / "CHECKSUMS.txt"
    if not f.is_file():
        return {}
    sums = {}
    for line in f.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            sums[parts[1]] = parts[0]
    return sums


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_models(config: Config, hash_files: bool) -> list[Check]:
    """Every model in the fallback chain: .pte and tokenizer present and (optionally) matching CHECKSUMS.txt."""
    models_dir = config.path.parent / "models"  # models/ and CHECKSUMS.txt sit next to config.yaml (repo and bundle)
    sums = _checksums(models_dir)
    out = []
    for spec in config.models:
        for label, path in (("model", spec.pte), ("tokenizer", spec.tokenizer)):
            name = f"{spec.name} {label}"
            if not path.is_file():
                out.append(Check(FAIL, name, f"missing: {path}", "Copy models/ from the bundle (see RUN_ON_PI.md)."))
                continue
            size = f"{path.stat().st_size / 2**20:.1f} MB"
            if not hash_files:
                out.append(Check(OK, name, f"present, {size} (checksum skipped: --fast)"))
                continue
            try:
                rel = str(path.relative_to(models_dir))
            except ValueError:
                rel = path.name
            expected = sums.get(rel)
            if expected is None:
                out.append(Check(WARN, name, f"{size}, no entry in models/CHECKSUMS.txt", "Add it with sha256sum."))
            elif _sha256(path) == expected:
                out.append(Check(OK, name, f"{size}, sha256 matches"))
            else:
                out.append(Check(FAIL, name, "sha256 does NOT match CHECKSUMS.txt (corrupted copy?)",
                                 "Copy this file again from the USB bundle."))
    return out


def check_python() -> list[Check]:
    """Runtime Python packages import, and the offline syllable dictionary is present."""
    missing = []
    for mod in DEPS:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    out = [Check(FAIL, "Python packages", "missing: " + ", ".join(missing),
                 "Run ./setup_pi.sh from the bundle (installs from wheelhouse/, offline).")
           if missing else Check(OK, "Python packages", ", ".join(DEPS))]
    from kalike.readability import VENDOR_NLTK, cmudict_available
    out.append(Check(OK, "Reading-level dictionary", "CMU dictionary found (offline)") if cmudict_available() else
               Check(WARN, "Reading-level dictionary", "not found: reading level will be skipped",
                     f"Copy vendor/nltk_data into {VENDOR_NLTK.parent}."))
    return out


def check_device() -> list[Check]:
    """Free RAM, CPU temperature, throttling, CPU governor."""
    out = []
    free = psutil.virtual_memory().available / 2**20
    out.append(Check(OK if free >= MIN_FREE_MB else WARN, "Free RAM", f"{free:.0f} MB available",
                     "" if free >= MIN_FREE_MB else f"Close other programs; Kalike needs about {MIN_FREE_MB} MB."))
    temp = None
    if shutil.which("vcgencmd"):
        r = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True)
        m = re.search(r"([\d.]+)", r.stdout)
        temp = float(m.group(1)) if m else None
    elif Path("/sys/class/thermal/thermal_zone0/temp").is_file():
        try:
            temp = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
        except (OSError, ValueError):
            temp = None
    if temp is None:
        out.append(Check(WARN, "CPU temperature", "cannot read (no vcgencmd or thermal zone)"))
    else:
        out.append(Check(OK if temp < 70 else WARN, "CPU temperature", f"{temp:.1f} °C",
                         "" if temp < 70 else "Hot: add a fan/heatsink or let it cool; it will throttle above ~80 °C."))
    if shutil.which("vcgencmd"):
        r = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True)
        flags = r.stdout.strip().split("=")[-1] or "?"
        ok = flags in ("0x0", "0")
        out.append(Check(OK if ok else WARN, "Throttling", f"get_throttled={flags}",
                         "" if ok else "Under-voltage or heat seen: use the official power supply and cooling."))
    else:
        out.append(Check(WARN, "Throttling", "cannot check (no vcgencmd: not a Raspberry Pi?)"))
    gov_file = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov_file.is_file():
        gov = gov_file.read_text().strip()
        out.append(Check(OK if gov == "performance" else WARN, "CPU governor", gov,
                         "" if gov == "performance" else
                         "echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"))
    else:
        out.append(Check(WARN, "CPU governor", "cannot read (no cpufreq on this system)"))
    return out


def check_network() -> list[Check]:
    """Read-only network status."""
    from kalike.netcheck import network_status
    s = network_status()
    if s.offline:
        return [Check(OK, "Network", "OFFLINE (no default route)")]
    return [Check(WARN, "Network", s.detail if s.checked else "cannot check",
                  "For the demo, turn Wi-Fi off and unplug Ethernet: Kalike needs no network.")]


def check_smoke(config: Config) -> list[Check]:
    """One real prompt through the lead model, timed and logged to results/runs.jsonl."""
    from kalike.prompts import chat_prompt
    from kalike.runner import LlamaMainRunner, RunnerError, log_run, run_record
    spec = config.lead
    try:
        runner = LlamaMainRunner(spec, config)
    except RunnerError as e:
        return [Check(FAIL, "Smoke test", str(e)[:160], "Fix the model/binary lines above first.")]
    start = time.perf_counter()
    res = runner.generate(chat_prompt(spec.family, SMOKE_QUESTION), 16, temperature=0)
    record = run_record(res, spec, runner.threads, 0, "7-preflight")
    log_run(record)
    if not res.ok:
        return [Check(FAIL, "Smoke test", res.error or "failed", "See the llama_main error; rerun preflight.")]
    s = res.stats
    detail = (f"{spec.name}: '{res.text}' in {time.perf_counter() - start:.1f} s (load {s.get('model_load_s')} s, "
              f"first token {s.get('ttft_s')} s, {s.get('decode_tok_s', 0):.1f} tok/s, peak {res.peak_rss_mb} MB)")
    ok = "paris" in res.text.lower()
    return [Check(OK if ok else WARN, "Smoke test", detail, "" if ok else "Unexpected answer: check the model files.")]


def run_preflight(config: Config, fast: bool = False) -> list[Check]:
    """All checks in order. Later checks still run if earlier ones fail, so the user sees everything."""
    checks = [Check(OK, "Host", f"{detect_host()} ({os.uname().machine}, {psutil.cpu_count()} CPUs)")]
    checks += check_binary(config)
    checks += check_models(config, hash_files=not fast)
    checks += check_python()
    checks += check_device()
    checks += check_network()
    binary_ok = all(c.status != FAIL for c in checks if c.name in ("llama_main runs", "GLIBC"))
    if not fast and binary_ok:
        checks += check_smoke(config)
    elif not fast:
        checks.append(Check(FAIL, "Smoke test", "skipped: llama_main cannot run", "Fix the llama_main lines first."))
    return checks

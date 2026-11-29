"""Simulate failures and check that Kalike gives a clear message (and a fallback where possible),
never a Python traceback. Real llama_main runs; the real models are never modified.

Usage: python scripts/failure_sims.py      -> results/phase9/failures/
Cases (each in its own throwaway folder under tests/torture/sim_tmp/):
  missing_model    lead .pte path does not exist             -> skip lead, Llama fallback
  wrong_tokenizer  lead (Qwen3) given Llama's tokenizer.model  -> lead fails, fallback
  corrupt_pte      lead .pte truncated to 20 MB, real sha256 in CHECKSUMS.txt -> preflight ✗, run falls back
  timeout_1s       generation.timeout_s = 1                     -> every call stopped, clear message
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SIM = ROOT / "tests" / "torture" / "sim_tmp"
OUT = ROOT / "results" / "phase9" / "failures"
PASSAGE = ROOT / "data" / "passages" / "04.txt"
KALIKE = str(ROOT / ".venv" / "bin" / "kalike")

base = yaml.safe_load((ROOT / "config.yaml").read_text())
real_models = {m["name"]: m for m in base["models"]}


def make_case(name: str, change) -> Path:
    d = SIM / name
    shutil.rmtree(d, ignore_errors=True)
    (d / "models").mkdir(parents=True)
    cfg = json.loads(json.dumps(base))
    cfg["runner"]["binary"] = str(ROOT / "bin" / "host" / "llama_main")
    for m in cfg["models"]:  # absolute paths to the real (untouched) files by default
        m["pte"] = str(ROOT / m["pte"])
        m["tokenizer"] = str(ROOT / m["tokenizer"])
    shutil.copy(ROOT / "models" / "CHECKSUMS.txt", d / "models" / "CHECKSUMS.txt")
    change(cfg, d)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return d / "config.yaml"


def missing_model(cfg, d):
    cfg["models"][0]["pte"] = str(d / "models" / "does_not_exist.pte")


def wrong_tokenizer(cfg, d):
    cfg["models"][0]["tokenizer"] = str(ROOT / real_models["llama32_1b"]["tokenizer"])


def corrupt_pte(cfg, d):
    rel = Path(real_models["qwen3_17b"]["pte"]).relative_to("models")
    target = d / "models" / rel
    target.parent.mkdir(parents=True)
    with open(ROOT / "models" / rel, "rb") as src, open(target, "wb") as dst:
        dst.write(src.read(20 * 2**20))       # first 20 MB only: a broken copy
    cfg["models"][0]["pte"] = str(target)     # CHECKSUMS.txt still holds the REAL file's sha256


def timeout_1s(cfg, d):
    cfg["generation"]["timeout_s"] = 1


def run(args, cfg):
    p = subprocess.run([KALIKE, *args, "--config", str(cfg)], capture_output=True, text=True, cwd=ROOT,
                       env={"COLUMNS": "110", "PATH": "/usr/bin:/bin"})
    return p.returncode, p.stdout, p.stderr


OUT.mkdir(parents=True, exist_ok=True)
summary = []
for name, change in [("missing_model", missing_model), ("wrong_tokenizer", wrong_tokenizer),
                     ("corrupt_pte", corrupt_pte), ("timeout_1s", timeout_1s)]:
    cfg = make_case(name, change)
    results = {}
    if name in ("corrupt_pte", "missing_model"):
        results["preflight"] = run(["preflight"], cfg)
    results["run"] = run(["run", "--passage", str(PASSAGE), "--grade", "9", "--json"], cfg)
    for step, (code, out, err) in results.items():
        (OUT / f"{name}_{step}.stdout").write_text(out)
        (OUT / f"{name}_{step}.stderr").write_text(err)
        traceback = "Traceback" in out or "Traceback" in err
        detail = ""
        if step == "run":
            try:
                d = json.loads(out)
                les = d["lesson"]
                detail = (f"lesson {'VALID' if les['passed'] else 'INVALID'}, models used {d['metrics']['models']}; "
                          f"first message: {(les['fallback_log'] or ['-'])[0][:150]}")
            except (json.JSONDecodeError, KeyError):
                detail = f"no JSON; output: {(out + err)[-200:]!r}"
        else:
            bad = [ln for ln in out.splitlines() if ln.startswith("✗")]
            detail = f"{len(bad)} ✗ line(s): {' | '.join(bad)[:220]}"
        line = f"{name:16} {step:9} exit={code} traceback={'YES' if traceback else 'no'}  {detail}"
        print(line, flush=True)
        summary.append(line)
(OUT / "summary.txt").write_text("\n".join(summary) + "\n")
shutil.rmtree(SIM, ignore_errors=True)
sys.exit(1 if any("traceback=YES" in s for s in summary) else 0)

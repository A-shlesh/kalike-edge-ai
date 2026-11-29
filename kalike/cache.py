"""Result cache: reuse a valid lesson for the SAME passage, class, models and code (opt-in, `--use-cache`).

Why: on a slow device a live lesson can take minutes; a cached copy of a lesson made earlier on the same
device is a safe demo backup. It is never shown as live: the screen says CACHED with the original run id
and time, and the cache hit is logged to runs.jsonl like any other result.

The key covers everything that changes the output: the passage text, the class, the model chain (names
plus each .pte's size and modification time), the generation settings, and the source of the code that
writes and checks lessons. Change any of them and the old entry is simply not found.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from kalike.config import Config
from kalike.pipeline import LessonResult

CODE_FILES = ("prompts.py", "validate.py", "pipeline.py", "parse.py", "extract.py", "runner.py")


def cache_dir(config: Config) -> Path:
    """results/cache next to config.yaml (repo and bundle alike)."""
    return config.path.parent / "results" / "cache"


def cache_key(passage: str, grade: int, config: Config, model: str | None = None, long_summary: bool = False) -> str:
    """Hex digest identifying a lesson's inputs (see module docstring)."""
    h = hashlib.sha256()
    h.update(" ".join(passage.split()).encode())
    h.update(f"|grade={grade}|model={model}|".encode())
    if long_summary:
        h.update(b"|long_summary|")
    for spec in config.models + config.extra_models:
        st = spec.pte.stat() if spec.pte.is_file() else None
        h.update(f"{spec.name}:{spec.pte.name}:{st.st_size if st else 0}:{int(st.st_mtime) if st else 0}|".encode())
    h.update(json.dumps(config.generation, sort_keys=True).encode())
    h.update(json.dumps(config.thresholds, sort_keys=True).encode())
    src = Path(__file__).parent
    for name in CODE_FILES:
        h.update((src / name).read_bytes())
    return h.hexdigest()[:20]


def save(key: str, lesson: LessonResult, metrics: dict[str, Any], config: Config) -> Path | None:
    """Store a VALID lesson (invalid ones are never cached). Returns the file written, or None."""
    if not lesson.passed:
        return None
    d = cache_dir(config)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{key}.json"
    path.write_text(json.dumps({"lesson": lesson.to_dict(), "metrics": metrics}, indent=1))
    return path


def load(key: str, config: Config) -> tuple[LessonResult, dict[str, Any]] | None:
    """The cached (lesson, original metrics) for `key`, or None."""
    path = cache_dir(config) / f"{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
        return LessonResult.from_dict(data["lesson"]), data["metrics"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None  # a damaged cache file is ignored, and the lesson is made live

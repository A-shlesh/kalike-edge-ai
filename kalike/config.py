"""Load config.yaml into small typed objects, and detect which host we are running on."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"
FAMILIES = ("llama3", "qwen3", "gemma3")


class ConfigError(ValueError):
    """config.yaml is missing, malformed, or names something that does not exist."""


@dataclass(frozen=True)
class ModelSpec:
    """One model entry from config.yaml, with paths resolved to absolute paths."""

    name: str
    family: str
    pte: Path
    tokenizer: Path
    quantisation: str
    in_fallback_chain: bool


@dataclass(frozen=True)
class Config:
    """The whole parsed config. `raw` keeps the original dict for anything not modelled here."""

    path: Path
    binary: Path
    flags: dict[str, str]
    models: list[ModelSpec]        # fallback chain, priority order
    extra_models: list[ModelSpec]  # selectable by name only
    generation: dict[str, Any]
    pipeline: dict[str, Any]
    thresholds: dict[str, Any]
    raw: dict[str, Any]

    def model(self, name: str) -> ModelSpec:
        """Return the model called `name` from either list, or raise ConfigError listing valid names."""
        for spec in self.models + self.extra_models:
            if spec.name == name:
                return spec
        names = ", ".join(s.name for s in self.models + self.extra_models)
        raise ConfigError(f"Unknown model '{name}'. Models in config.yaml: {names}")

    @property
    def lead(self) -> ModelSpec:
        """The first model in the fallback chain."""
        return self.models[0]


REQUIRED_FLAGS = ("model", "tokenizer", "prompt", "max_new_tokens", "temperature", "threads")


def _model_specs(entries: list[dict[str, Any]], base: Path, in_chain: bool) -> list[ModelSpec]:
    specs = []
    for e in entries or []:
        missing = [k for k in ("name", "family", "pte", "tokenizer", "quantisation") if k not in e]
        if missing:
            raise ConfigError(f"Model entry {e.get('name', e)} is missing: {', '.join(missing)}")
        if e["family"] not in FAMILIES:
            raise ConfigError(f"Model '{e['name']}' has family '{e['family']}'; use one of {FAMILIES}")
        specs.append(
            ModelSpec(
                name=e["name"],
                family=e["family"],
                pte=(base / e["pte"]).resolve(),
                tokenizer=(base / e["tokenizer"]).resolve(),
                quantisation=str(e["quantisation"]),
                in_fallback_chain=in_chain,
            )
        )
    return specs


def load_config(path: str | Path | None = None) -> Config:
    """Read and validate config.yaml. Relative paths inside it are resolved against its own folder."""
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    base = path.resolve().parent

    runner = raw.get("runner") or {}
    flags = runner.get("flags") or {}
    missing_flags = [k for k in REQUIRED_FLAGS if k not in flags]
    if "binary" not in runner or missing_flags:
        raise ConfigError(f"config.yaml runner section needs 'binary' and flags: {', '.join(REQUIRED_FLAGS)}")

    models = _model_specs(raw.get("models"), base, in_chain=True)
    if not models:
        raise ConfigError("config.yaml needs at least one entry under 'models:'")
    extra = _model_specs(raw.get("extra_models"), base, in_chain=False)
    names = [m.name for m in models + extra]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ConfigError(f"Duplicate model names in config.yaml: {', '.join(sorted(dupes))}")

    return Config(
        path=path.resolve(),
        binary=(base / runner["binary"]).resolve(),
        flags=dict(flags),
        models=models,
        extra_models=extra,
        generation=raw.get("generation") or {},
        pipeline=raw.get("pipeline") or {},
        thresholds=raw.get("thresholds") or {},
        raw=raw,
    )


def detect_host(device_tree_model: Path = Path("/proc/device-tree/model")) -> str:
    """Return 'pi5', 'pi4', 'pi' (other Raspberry Pi) or 'laptop', from the device-tree model string."""
    try:
        model = device_tree_model.read_text(errors="ignore")
    except OSError:
        return "laptop"
    if "Raspberry Pi 5" in model:
        return "pi5"
    if "Raspberry Pi 4" in model:
        return "pi4"
    if "Raspberry Pi" in model:
        return "pi"
    return "laptop"

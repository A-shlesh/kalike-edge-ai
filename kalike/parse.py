"""Get quiz JSON out of messy small-model output. Never uses eval.

Handles: code fences, chatter before/after, single quotes, smart quotes, trailing commas,
Python-style True/False/None, output cut off by max_new_tokens, bare lists, and odd key names.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

FENCE_RE = re.compile(r"```[a-zA-Z]*\s*(.*?)```", re.DOTALL)
SMART_QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})
TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
# A single-quoted string used as a key or value: after { [ , : and before : , } ]
SINGLE_QUOTED_RE = re.compile(r"(?<=[{\[,:])(\s*)'((?:[^'\\]|\\.)*)'(?=\s*[:,}\]])")
PY_LITERALS = {"True": '"True"', "False": '"False"', "None": "null"}
PY_LITERAL_RE = re.compile(r"(?<=[:\[,])(\s*)(True|False|None)(?=\s*[,}\]])")
NUMBERING_RE = re.compile(r"^\s*(?:(?:q(?:uestion)?)\s*\d*\s*[:.)\-]\s*|\d+\s*[.):\-]\s+)", re.IGNORECASE)
BLANK_RE = re.compile(r"_{3,}")

TYPE_ALIASES = {
    "recall": "recall", "short_answer": "recall", "short answer": "recall", "question": "recall",
    "wh": "recall", "mcq": "recall", "open": "recall",
    "fill_blank": "fill_blank", "fill_in_the_blank": "fill_blank", "fill in the blank": "fill_blank",
    "fill-in-the-blank": "fill_blank", "fill_in_blank": "fill_blank", "fill-blank": "fill_blank",
    "fillblank": "fill_blank", "blank": "fill_blank", "fill": "fill_blank", "cloze": "fill_blank",
    "true_false": "true_false", "true/false": "true_false", "true or false": "true_false",
    "true-false": "true_false", "truefalse": "true_false", "tf": "true_false", "t/f": "true_false",
    "boolean": "true_false",
}
TRUE_WORDS = {"true", "t", "yes", "correct", "right"}
FALSE_WORDS = {"false", "f", "no", "incorrect", "wrong"}


@dataclass(frozen=True)
class Question:
    """One quiz question after normalisation. `type` is recall, fill_blank or true_false."""

    type: str
    q: str
    answer: str


@dataclass
class ParseResult:
    """Parsed questions, or an error saying why nothing usable was found."""

    questions: list[Question]
    error: str | None = None
    data: Any = None


def _scan(s: str, start: int) -> tuple[int | None, list[str], bool]:
    """From the bracket at `start`, find where it closes (string-aware, double quotes only).

    Returns (end index or None, still-open brackets, whether the text ended inside a string).
    """
    stack: list[str] = []
    in_str = esc = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            stack.append(c)
        elif c in "}]":
            if stack:
                stack.pop()
            if not stack:
                return i, [], False
    return None, stack, in_str


def _fix_mismatched_closers(s: str) -> str:
    """Replace a closing bracket that does not match the open one, e.g. `"answer": "x"]` -> `"answer": "x"}`.

    Seen in real output from both models (Qwen3-1.7B wrote `"]` after an answer; Llama wrote `}}` for `}]}`).
    """
    out = list(s)
    stack: list[str] = []
    in_str = esc = False
    for i, c in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            stack.append(c)
        elif c in "}]" and stack:
            want = "}" if stack.pop() == "{" else "]"
            out[i] = want
    return "".join(out)


# An object opened with "[" instead of "{": `["type":"recall",...` (real Qwen3-1.7B output, 5-question prompt).
BRACKET_OBJECT_RE = re.compile(r'\[\s*(?="(?:type|q|question|answer)"\s*:)')


def _repair(s: str) -> str:
    s = s.translate(SMART_QUOTES)
    s = BRACKET_OBJECT_RE.sub("{", s)
    s = SINGLE_QUOTED_RE.sub(lambda m: m.group(1) + json.dumps(m.group(2).replace("\\'", "'")), s)
    s = PY_LITERAL_RE.sub(lambda m: m.group(1) + PY_LITERALS[m.group(2)], s)
    s = TRAILING_COMMA_RE.sub(r"\1", s)
    return _fix_mismatched_closers(s)


def _loads(s: str) -> Any:
    for candidate in (s, _repair(s)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _close_truncated(s: str) -> Any:
    """Recover JSON cut off mid-way: cut back to the last complete item and close open brackets."""
    s = _repair(s)
    cuts = [i for i, c in enumerate(s) if c in "}]"]
    for cut in reversed(cuts[-30:]):
        head = s[: cut + 1]
        _, open_brackets, in_str = _scan(head, 0)
        if in_str:
            continue
        closers = "".join("}" if b == "{" else "]" for b in reversed(open_brackets))
        value = _loads(TRAILING_COMMA_RE.sub(r"\1", head.rstrip().rstrip(",") + closers))
        if value is not None:
            return value
    return None


def extract_json(text: str) -> Any:
    """Return the first JSON object/list in `text`, preferring one with a "questions" key. None if none."""
    text = text.translate(SMART_QUOTES)
    sources = [m.group(1) for m in FENCE_RE.finditer(text)] + [text]
    found: list[Any] = []
    for src in sources:
        starts = [p for p in (src.find("{"), src.find("[")) if p != -1]
        if not starts:
            continue
        first = min(starts)
        if _scan(src, first)[0] is None:
            # The outermost object never closes (output cut off by max_new_tokens): repair it whole,
            # rather than returning just one complete inner question.
            value = _close_truncated(src[first:])
            if isinstance(value, (dict, list)):
                return value
        i = 0
        while i < len(src):
            if src[i] in "{[":
                end, _, _ = _scan(src, i)
                if end is not None:
                    value = _loads(src[i:end + 1])
                    if isinstance(value, (dict, list)):
                        found.append(value)
                        i = end + 1
                        continue
            i += 1
        if found:
            break
    for value in found:
        if isinstance(value, dict) and "questions" in value:
            return value
    return found[0] if found else None


def clean_question(q: str) -> str:
    """Strip numbering like '1.', 'Q2:' or 'Question 3)' and normalise blanks to '____'."""
    q = NUMBERING_RE.sub("", q.strip())
    return BLANK_RE.sub("____", q).strip()


def _as_text(v: Any) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, list):
        return ", ".join(_as_text(x) for x in v)
    if v is None:
        return ""
    return str(v).strip().strip('"').strip()


def normalise_type(raw_type: Any, q: str, answer: str) -> str:
    """Map type names to recall / fill_blank / true_false, inferring from the question if needed."""
    key = re.sub(r"\s+", " ", str(raw_type or "").strip().lower())
    if key in TYPE_ALIASES:
        return TYPE_ALIASES[key]
    if "____" in q:
        return "fill_blank"
    if answer.lower() in TRUE_WORDS | FALSE_WORDS:
        return "true_false"
    return "recall"


def _first(d: dict, *keys: str) -> Any:
    for k in keys:
        if k in d:
            return d[k]
    lowered = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        if k in lowered:
            return lowered[k]
    return None


def parse_quiz(text: str) -> ParseResult:
    """Parse a model reply into normalised Questions. Questions without text are dropped."""
    data = extract_json(text)
    if data is None:
        return ParseResult([], "No JSON object found in the model output.")
    if isinstance(data, dict):
        items = _first(data, "questions", "quiz", "items", "qa")
        if items is None and _first(data, "q", "question") is not None:
            items = [data]
    else:
        items = data
    if not isinstance(items, list):
        return ParseResult([], 'JSON found, but it has no "questions" list.', data)

    questions = []
    for item in items:
        if not isinstance(item, dict):
            continue
        q = clean_question(_as_text(_first(item, "q", "question", "text", "prompt")))
        if not q:
            continue
        answer = _as_text(_first(item, "answer", "a", "ans", "correct_answer", "solution"))
        qtype = normalise_type(_first(item, "type", "kind", "question_type"), q, answer)
        if qtype == "true_false":
            low = answer.lower().rstrip(".")
            answer = "True" if low in TRUE_WORDS else "False" if low in FALSE_WORDS else answer
        questions.append(Question(qtype, q, answer))
    if not questions:
        return ParseResult([], "JSON found, but no question in it had any text.", data)
    return ParseResult(questions, None, data)

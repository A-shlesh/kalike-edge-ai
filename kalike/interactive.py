"""Interactive quiz in the terminal: one question at a time, Kalike says whether the answer is right and
shows the correct one, then a score at the end. No model is used here.

Question kinds: "mcq" (press a, b or c), "true_false" (press T or F), and, only if a quiz could not be
made fully multiple-choice, typed "recall"/"fill_blank" answers, which are matched forgivingly.
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable

from rapidfuzz import fuzz
from rich.console import Console
from rich.text import Text

from kalike.extract import STOPWORDS
from kalike.validate import _stem

WORD_RE = re.compile(r"[a-z0-9']+")
TRUE_INPUTS = {"t", "true", "yes", "y", "correct", "right"}
FALSE_INPUTS = {"f", "false", "no", "n", "wrong", "incorrect"}
LETTERS = "abcdefgh"
TYPE_LABEL = {"mcq": "Choose the right answer", "recall": "Recall", "fill_blank": "Fill in the blank",
              "true_false": "True or false"}
WORD_MATCH = 85       # two words count as the same if rapidfuzz.ratio >= this (catches small spelling slips)
COVERAGE = 0.5        # share of the answer's key words a typed answer must give ...
MAX_WORDS_NEEDED = 3  # ... but never more than this many
MAX_TRIES = 3         # re-ask this many times if the key pressed is not a valid choice


def _content_words(text: str, skip: set[str] | None = None) -> list[str]:
    words = WORD_RE.findall(text.lower())
    content = [_stem(w) for w in words if w not in STOPWORDS and _stem(w) not in (skip or set())]
    return content or [_stem(w) for w in words if _stem(w) not in (skip or set())]


def check_answer(qtype: str, correct: str, given: str, question: str = "") -> bool:
    """True if a TYPED answer `given` matches `correct`. Words already in `question` do not count, so
    repeating the question is not an answer. Right if the typed key words are all in the answer
    ("oxygen" for "fresh oxygen to breathe") or it gives enough of the answer's key words."""
    given = given.strip()
    if not given:
        return False
    if qtype == "true_false":
        g = given.lower().rstrip(".!")
        want_true = correct.strip().lower() == "true"
        return g in TRUE_INPUTS if want_true else g in FALSE_INPUTS
    norm_c = " ".join(WORD_RE.findall(correct.lower()))
    norm_g = " ".join(WORD_RE.findall(given.lower()))
    if norm_c and fuzz.ratio(norm_c, norm_g) >= WORD_MATCH:
        return True
    q_stems = {_stem(w) for w in WORD_RE.findall(question.lower())}
    want, got = _content_words(correct, q_stems), _content_words(given, q_stems)
    if not want or not got:
        return False
    if all(any(fuzz.ratio(g, w) >= WORD_MATCH for w in want) for g in got):
        return True
    found = sum(any(fuzz.ratio(w, g) >= WORD_MATCH for g in got) for w in want)
    return found >= min(MAX_WORDS_NEEDED, max(1, math.ceil(len(want) * COVERAGE)))


def _mcq_choice(q: dict[str, Any], given: str) -> int | None:
    """Index of the option the child chose (letter, number or the option's text), or None if unclear."""
    g = given.strip().lower().rstrip(").")
    options = q["options"]
    if len(g) == 1 and g in LETTERS[:len(options)]:
        return LETTERS.index(g)
    if g.isdigit() and 1 <= int(g) <= len(options):
        return int(g) - 1
    scores = [fuzz.ratio(g, o.lower()) for o in options]
    best = max(range(len(options)), key=lambda i: scores[i])
    return best if scores[best] >= 90 else None


def _valid_tf(given: str) -> bool:
    return given.strip().lower().rstrip(".!") in TRUE_INPUTS | FALSE_INPUTS


def run_quiz(questions: list[dict[str, Any]], console: Console, ask: Callable[[str], str] = input,
             title: str = "Question") -> dict[str, Any]:
    """Ask each question, check the answer, show the right one. Returns the score and answers.
    Ctrl+D / Ctrl+C stops the quiz (the rest count as not answered)."""
    results = []
    for i, q in enumerate(questions, 1):
        console.print(Text.assemble((f"\n{title} {i} of {len(questions)}  ", "bold cyan"),
                                    (TYPE_LABEL.get(q["type"], q["type"]), "bold")))
        console.print(f"  {q['q']}")
        if q["type"] == "mcq":
            for letter, option in zip(LETTERS, q["options"]):
                console.print(f"    {letter}) {option}")
            hint = f"  Type {', '.join(LETTERS[:len(q['options']) - 1])} or {LETTERS[len(q['options']) - 1]} and press Enter: "
        elif q["type"] == "true_false":
            hint = "  Type T (true) or F (false) and press Enter: "
        else:
            hint = "  Type your answer and press Enter: "
        try:
            given = ask(hint)
            for _ in range(MAX_TRIES - 1):  # a key that is not a choice: ask again instead of marking it wrong
                if (q["type"] == "mcq" and _mcq_choice(q, given) is None) or \
                        (q["type"] == "true_false" and not _valid_tf(given)):
                    given = ask("  Please choose one of the options: ")
                else:
                    break
        except (EOFError, KeyboardInterrupt):
            console.print("\n  Quiz stopped.")
            break
        if q["type"] == "mcq":
            choice = _mcq_choice(q, given)
            ok = choice == q["answer_index"]
            right = f"{LETTERS[q['answer_index']]}) {q['options'][q['answer_index']]}"
        else:
            ok = check_answer(q["type"], q["answer"], given, q["q"])
            right = q["answer"]
        results.append({"q": q["q"], "type": q["type"], "given": given, "answer": q["answer"], "correct": ok})
        if ok:
            console.print(Text(f"  ✓ Correct! The answer is: {right}", style="bold green"))
        else:
            console.print(Text(f"  ✗ Not quite. The answer is: {right}", style="bold yellow"))
    score = sum(r["correct"] for r in results)
    console.print(Text(f"\nYour score: {score} out of {len(questions)}", style="bold magenta"))
    if score < len(questions):
        console.print("Read the summary and the passage again for the ones you missed.")
    return {"score": score, "total": len(questions), "answers": results}

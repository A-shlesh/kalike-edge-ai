"""Check a summary and a quiz before they reach a child.

Every failed check adds a human-readable issue and a short code. The pipeline turns the codes into a
reminder line for the retry prompt (see `reminder_for`).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz

from kalike.extract import STOPWORDS, split_sentences
from kalike.parse import Question

DEFAULTS = {
    "grounding": 80,
    "summary_copy": 95,
    "duplicate_question": 85,
    "summary_max_sentence_words": 25,
    "summary_min_sentences": 2,
    "summary_max_sentences": 6,
    "question_min_words": 3,
    "question_max_words": 35,
    "answer_max_words": 12,
    "summary_support": 0.5,  # share of a summary sentence's content words that must appear in the passage
}

WORD_RE = re.compile(r"[a-z0-9']+")

REMINDERS = {
    "empty": "Write the summary as plain sentences.",
    "sentence_count": "Write 3 to 5 sentences.",
    "long_sentence": "Each sentence must have at most 15 words.",
    "copied": "Use your own simple words. Do not copy whole sentences from the text.",
    "unsupported": "Use only facts and words from the text. Do not add anything new.",
    "question_form": 'The "recall" question must be a question ending with "?".',
    "answer_in_question": "Each answer must give new information, not repeat the question.",
    "statement_form": 'The "true_false" item must be a statement, not a question.',
    "trivial_answer": "Each answer must be a real word, name or number from the passage.",
    "parse": "Reply with the JSON only, exactly in the example format.",
    "count": "Give exactly 3 questions.",
    "types": 'Use one "recall", one "fill_blank" and one "true_false" question.',
    "missing": 'Every question needs a "q" and an "answer".',
    "question_length": "Each question must be one clear sentence.",
    "duplicate": "Make the 3 questions about different facts.",
    "no_blank": "The fill_blank question must contain exactly one ____ in place of one word.",
    "long_answer": "Each answer must be a word or a short phrase.",
    "ungrounded": "Copy every answer word for word from the passage.",
    "false_statement": 'The true_false question must be a TRUE sentence copied from the passage, with answer "True".',
}


@dataclass
class ValidationReport:
    """Result of one check. `grounding` holds one score (0-100) per question; empty for summaries."""

    passed: bool
    issues: list[str] = field(default_factory=list)
    grounding: list[float] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # information only, e.g. "assembled from 2 attempts"

    def add(self, code: str, message: str) -> None:
        """Record a failed check."""
        self.issues.append(message)
        if code not in self.codes:
            self.codes.append(code)
        self.passed = False

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form for runs.jsonl."""
        return {"passed": self.passed, "issues": self.issues, "codes": self.codes,
                "grounding": self.grounding, "notes": self.notes}


def _t(thresholds: dict[str, Any] | None, key: str) -> Any:
    return (thresholds or {}).get(key, DEFAULTS[key])


def validate_summary(summary: str, passage: str, thresholds: dict[str, Any] | None = None) -> ValidationReport:
    """2-6 sentences, none over the word limit, not empty, and not mostly copied from the passage."""
    report = ValidationReport(passed=True)
    if not summary or not summary.strip():
        report.add("empty", "Summary is empty.")
        return report
    sentences = split_sentences(summary)
    lo, hi = _t(thresholds, "summary_min_sentences"), _t(thresholds, "summary_max_sentences")
    if not lo <= len(sentences) <= hi:
        report.add("sentence_count", f"Summary has {len(sentences)} sentences; needs {lo}-{hi}.")
    max_words = _t(thresholds, "summary_max_sentence_words")
    for s in sentences:
        n = len(s.split())
        if n > max_words:
            report.add("long_sentence", f"Sentence has {n} words (max {max_words}): {s[:60]}")
    passage_sentences = split_sentences(passage)
    copy_limit = _t(thresholds, "summary_copy")
    copied = [s for s in sentences if max((fuzz.ratio(s.lower(), p.lower()) for p in passage_sentences), default=0) >= copy_limit]
    if sentences and len(copied) > len(sentences) / 2:
        report.add("copied", f"{len(copied)} of {len(sentences)} summary sentences are copied from the passage.")
    support_min = _t(thresholds, "summary_support")
    vocab = {_stem(w) for w in WORD_RE.findall(passage.lower())}
    for s in sentences:
        words = [w for w in WORD_RE.findall(s.lower()) if w not in STOPWORDS and len(w) > 2]
        if words:
            support = sum(_stem(w) in vocab for w in words) / len(words)
            if support < support_min:
                report.add("unsupported", f"Sentence has words not from the passage ({support:.0%} supported): {s[:70]}")
    return report


def _stem(word: str) -> str:
    """Crude English stem so 'plants'/'plant' and 'called'/'call' match. Good enough for overlap checks."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def grounding_score(question: Question, passage: str) -> float:
    """How well a question's answer is supported by the passage, 0-100 (rapidfuzz partial_ratio).

    - recall: the answer.
    - fill_blank: the lower of (a) how well the question's wording matches its source sentence in the
      passage and (b) how well the answer matches the words of that sentence the question leaves out.
      A wrong word that appears elsewhere in the passage, or elsewhere in the same sentence, scores low.
    - true_false (answer True): the statement itself.
    - recall: the answer, but only within the passage sentences the QUESTION is about (the 2 most similar
      sentences and their neighbours). An answer copied from an unrelated sentence scores low: real case
      (Phase 9): "When was the Quit India Movement launched?" -> "On 12 March 1930" (the Salt March date).
    """
    text = passage.lower()
    if question.type == "recall" and question.answer.strip():
        sentences = [s.lower() for s in split_sentences(passage)] or [text]
        topic_words = [w for w in WORD_RE.findall(question.q.lower()) if w not in STOPWORDS]
        topic, q_stems = " ".join(topic_words) or question.q.lower(), {_stem(w) for w in topic_words}
        # Rank by how many of the question's content words a sentence shares (then by fuzzy similarity).
        # token_set_ratio alone favoured short sentences sharing 2 words, e.g. "The Constitution of India
        # is ..." over "This task was given to the Constituent Assembly, a group ...".
        def relevance(i: int) -> tuple[int, float]:
            stems = {_stem(w) for w in WORD_RE.findall(sentences[i])}
            return len(q_stems & stems), fuzz.token_set_ratio(topic, sentences[i])
        scores = [relevance(i) for i in range(len(sentences))]
        ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
        best = scores[ranked[0]][0]
        # The top 2, plus every sentence tied for the most shared words, plus their neighbours.
        about = set(ranked[:2]) | ({i for i in range(len(sentences)) if scores[i][0] == best} if best else set())
        near = sorted({j for i in about for j in (i - 1, i, i + 1) if 0 <= j < len(sentences)})
        answer = question.answer.strip().rstrip(".?!").lower()
        return round(max(fuzz.partial_ratio(answer, sentences[j]) for j in near), 1)
    if question.type == "fill_blank" and "____" in question.q and question.answer.strip():
        context = re.sub(r"\s+", " ", question.q.replace("____", " ")).strip().rstrip(".?!").lower()
        sentences = [s.lower() for s in split_sentences(passage)] or [text]
        # token_set_ratio tolerates rewording: copied 100, paraphrased ~81, unrelated ~40-50 (checked on 01.txt).
        source = max(sentences, key=lambda s: fuzz.token_set_ratio(context, s))
        context_score = fuzz.token_set_ratio(context, source)
        # The words of the source sentence that the question does not show = what belongs in the blank.
        missing = Counter(WORD_RE.findall(source)) - Counter(WORD_RE.findall(context))
        blank = []
        for w in WORD_RE.findall(source):  # keep sentence order
            if missing[w] > 0:
                blank.append(w)
                missing[w] -= 1
        blank_words = " ".join(blank)
        answer = " ".join(WORD_RE.findall(question.answer.lower()))
        answer_score = fuzz.partial_ratio(answer, blank_words) if blank_words else 0.0
        return round(min(context_score, answer_score), 1)
    if question.type == "true_false":
        target = question.q
    else:
        target = question.answer
    target = target.strip().rstrip(".?!").lower()
    return round(fuzz.partial_ratio(target, text), 1) if target else 0.0


def looks_like_title(text: str) -> bool:
    """True for a heading rather than a sentence: under 5 words, or most longer words start with a capital
    ("The Value of Time Management"). Proper names inside a normal sentence do not trigger it."""
    words = text.strip().rstrip(".!").split()
    if len(words) < 5:
        return True
    long_words = [w for w in words if len(w) > 3]
    return bool(long_words) and sum(w[0].isupper() for w in long_words) / len(long_words) >= 0.6


QUESTION_START_RE = re.compile(
    r"^(what|when|where|who|whom|whose|which|why|how|is|are|was|were|do|does|did|can|name)\b", re.IGNORECASE)


def repair_question(q: Question) -> Question:
    """Fix three mechanical slips instead of paying for a full retry (~30 s per quiz call on the laptop):
    - fill_blank with no ____ whose answer appears in the question: blank out that answer;
    - recall that starts like a question but lacks the "?": add it;
    - true_false statement that ENDS with a stray ____: remove it.
    The repaired question still goes through every check; nothing else is changed."""
    if q.type == "true_false" and q.q.rstrip().endswith("____"):
        # Real case (Pi 5, passage 04): "Mitochondria are organelles that release energy from food. ____"
        stripped = re.sub(r"\s*_{3,}$", "", q.q.rstrip()).rstrip()
        if stripped and "____" not in stripped:
            return Question(q.type, stripped, q.answer)
    if q.type == "fill_blank" and "____" not in q.q and q.answer.strip():
        m = re.search(rf"\b{re.escape(q.answer.strip().rstrip('.'))}\b", q.q, re.IGNORECASE)
        if m:
            return Question(q.type, q.q[:m.start()] + "____" + q.q[m.end():], q.answer)
    if q.type == "recall" and not q.q.rstrip().endswith("?") and QUESTION_START_RE.match(q.q.strip()):
        return Question(q.type, q.q.rstrip().rstrip(".") + "?", q.answer)
    return q


def question_issues(q: Question, passage: str, thresholds: dict[str, Any] | None = None) -> tuple[list[tuple[str, str]], float]:
    """Checks on one question alone. Returns ([(code, message), ...], grounding score)."""
    issues: list[tuple[str, str]] = []
    q_min, q_max = _t(thresholds, "question_min_words"), _t(thresholds, "question_max_words")
    a_max = _t(thresholds, "answer_max_words")
    if not q.q or not q.answer:
        issues.append(("missing", "is missing its question text or answer."))
    n = len(q.q.split())
    if not q_min <= n <= q_max:
        issues.append(("question_length", f"has {n} words; needs {q_min}-{q_max}."))
    if q.type == "recall" and not q.q.rstrip().endswith("?"):
        issues.append(("question_form", "is a recall question but is not phrased as a question."))
    if q.type == "true_false" and q.q.rstrip().endswith("?"):
        # Real case (Phase 9, table passage): "Does water help carry nutrients around the body?" -> True
        issues.append(("statement_form", "is true/false but is a question; it must be a statement."))
    if q.type == "true_false" and "____" in q.q:
        issues.append(("statement_form", "is true/false but contains a blank ____; it must be a complete statement."))
    if q.type == "true_false" and looks_like_title(q.q):
        # Real Pi case: "The Value of Time Management" (the passage's title) passed as a true/false statement.
        issues.append(("statement_form", "is true/false but looks like a title, not a full sentence."))
    if q.type != "true_false" and q.answer and not [w for w in WORD_RE.findall(q.answer.lower()) if w not in STOPWORDS]:
        # Real case (Phase 9, poem): "What is the first word of the passage?" -> "The"
        issues.append(("trivial_answer", f"answer '{q.answer}' has no content word or number."))
    if q.type == "fill_blank" and q.q.count("____") != 1:
        issues.append(("no_blank", f"is fill_blank but has {q.q.count('____')} blanks; needs exactly one ____."))
    if q.type != "true_false" and len(q.answer.split()) > a_max:
        issues.append(("long_answer", f"answer has {len(q.answer.split())} words (max {a_max})."))
    if q.type == "recall":
        a_words = {_stem(w) for w in WORD_RE.findall(q.answer.lower()) if w not in STOPWORDS and len(w) > 2}
        q_words = {_stem(w) for w in WORD_RE.findall(q.q.lower())}
        if a_words and len(a_words & q_words) / len(a_words) >= 0.6:
            # e.g. "What is the process that plants make their own food?" -> "Green plants make their own food"
            issues.append(("answer_in_question", "answer mostly repeats the question instead of answering it."))
    score = grounding_score(q, passage)
    limit = _t(thresholds, "grounding")
    if q.type == "true_false" and q.answer != "True":
        issues.append(("false_statement", f"is a true/false statement marked '{q.answer}'; it must be a TRUE statement."))
    elif q.answer and score < limit:
        issues.append(("ungrounded", f"is not supported by the passage (grounding {score} < {limit})."))
    return issues, score


def _near_duplicate(a: Question, b: Question, limit: float) -> bool:
    """Same wording (in any word order); the same type with the same answer (e.g. two 'neem' blanks);
    or the same number/date tested twice (e.g. a recall '1947' and a true/false about 1947)."""
    same_answer = a.type == b.type and a.answer.strip().lower() == b.answer.strip().lower() and a.type != "true_false"
    numbers_a = set(re.findall(r"\d+", a.answer if a.type != "true_false" else a.q))
    numbers_b = set(re.findall(r"\d+", b.answer if b.type != "true_false" else b.q))
    same_number = bool(numbers_a & numbers_b)
    return same_answer or same_number or fuzz.token_set_ratio(a.q.lower(), b.q.lower()) >= limit


def validate_quiz(questions: list[Question], passage: str, thresholds: dict[str, Any] | None = None) -> ValidationReport:
    """Exactly 3 questions, each complete and sensibly sized, 2+ types, no duplicates, all grounded."""
    report = ValidationReport(passed=True)
    if len(questions) != 3:
        report.add("count", f"Quiz has {len(questions)} questions; needs exactly 3.")
    if len({q.type for q in questions}) < 2:
        report.add("types", "Quiz needs at least 2 different question types.")
    for i, q in enumerate(questions, 1):
        issues, score = question_issues(q, passage, thresholds)
        report.grounding.append(score)
        for code, msg in issues:
            report.add(code, f"Question {i} {msg}")
    dup_limit = _t(thresholds, "duplicate_question")
    for i in range(len(questions)):
        for j in range(i + 1, len(questions)):
            if _near_duplicate(questions[i], questions[j], dup_limit):
                report.add("duplicate", f"Questions {i + 1} and {j + 1} are near-duplicates.")
    return report


class QuestionPool:
    """Valid questions collected across attempts (and models) for one passage.

    Small models often get 1-2 of 3 questions right per attempt. Every question here has passed all
    single-question checks; `assemble` builds a quiz once 3 distinct ones of 2+ types exist,
    preferring one of each type, in the order they were produced.
    """

    def __init__(self, passage: str, thresholds: dict[str, Any] | None = None):
        self.passage = passage
        self.thresholds = thresholds
        self.questions: list[Question] = []
        self.source: dict[int, str] = {}  # id(question) -> model that wrote it
        self.batches = 0  # how many attempts have contributed

    def add(self, questions: list[Question], model: str = "") -> int:
        """Add the questions that pass every single-question check. Returns how many were new."""
        self.batches += 1
        limit = _t(self.thresholds, "duplicate_question")
        added = 0
        for q in questions:
            issues, _ = question_issues(q, self.passage, self.thresholds)
            if not issues and not any(_near_duplicate(q, p, limit) for p in self.questions):
                self.questions.append(q)
                self.source[id(q)] = model
                added += 1
        return added

    def models_of(self, questions: list[Question]) -> list[str]:
        """The model that wrote each of `questions` (in order)."""
        return [self.source.get(id(q), "") for q in questions]

    def assemble(self) -> list[Question] | None:
        """3 questions with 2+ types (one per type when possible), or None if the pool cannot make one."""
        by_type: dict[str, list[Question]] = {}
        for q in self.questions:
            by_type.setdefault(q.type, []).append(q)
        picked = [qs[0] for qs in by_type.values()][:3]
        for q in self.questions:
            if len(picked) == 3:
                break
            if q not in picked:
                picked.append(q)
        if len(picked) < 3 or len({q.type for q in picked}) < 2:
            return None
        order = {id(q): i for i, q in enumerate(self.questions)}
        return sorted(picked, key=lambda q: order[id(q)])


def reminder_for(report: ValidationReport, overrides: dict[str, str] | None = None) -> str:
    """One short reminder line for the retry prompt, built from the failed checks.
    `overrides` replaces individual reminders (e.g. the sentence count for the long summary)."""
    reminders = {**REMINDERS, **(overrides or {})}
    return " ".join(reminders[c] for c in report.codes if c in reminders)

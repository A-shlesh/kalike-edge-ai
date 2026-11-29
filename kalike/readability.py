"""Reading level of the passage vs the summary (Flesch-Kincaid grade, via textstat).

Offline rule: textstat counts English syllables with NLTK's CMU Pronouncing Dictionary and, if that
dictionary is missing, calls nltk.download() - a network request. Kalike ships the dictionary in
vendor/nltk_data (CMU licence notice inside the zip) and checks for it BEFORE calling textstat, so
textstat can never trigger a download. If the dictionary is missing, the reading level is reported
as unavailable instead.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import nltk

from kalike.config import REPO_ROOT
from kalike.extract import split_sentences

VENDOR_NLTK = REPO_ROOT / "vendor" / "nltk_data"
if str(VENDOR_NLTK) not in nltk.data.path:
    nltk.data.path.insert(0, str(VENDOR_NLTK))


class ReadabilityUnavailable(RuntimeError):
    """The offline syllable dictionary is missing, so the reading level cannot be measured."""


def cmudict_available() -> bool:
    """True if NLTK can find the CMU dictionary locally (no download)."""
    try:
        nltk.data.find("corpora/cmudict")
        return True
    except LookupError:
        return False


@dataclass(frozen=True)
class ReadingStats:
    """Flesch-Kincaid grade, word count and average sentence length of one text."""

    fk_grade: float
    words: int
    sentences: int
    avg_sentence_words: float

    @property
    def class_level(self) -> int:
        """FK grade as a school class (FK grade ~ years of schooling); at least Class 1."""
        return max(1, round(self.fk_grade))

    def to_dict(self) -> dict:
        """JSON-friendly form, including the class level shown on screen."""
        return {**asdict(self), "class_level": self.class_level}


def reading_stats(text: str) -> ReadingStats:
    """Measure one text. Sentences are counted with Kalike's own splitter, so counts match the validator.

    Raises ReadabilityUnavailable (instead of letting textstat download anything) if the
    dictionary is missing.
    """
    if not cmudict_available():
        raise ReadabilityUnavailable(
            f"CMU dictionary not found (looked in {VENDOR_NLTK} and NLTK's default folders). "
            "Fix: copy vendor/nltk_data from the Kalike repo or bundle."
        )
    import textstat  # imported here so a missing dictionary is caught first

    words = textstat.lexicon_count(text, removepunct=True)
    n_sent = len(split_sentences(text)) if text.strip() else 0
    return ReadingStats(
        fk_grade=round(float(textstat.flesch_kincaid_grade(text)), 1) if words else 0.0,
        words=words,
        sentences=n_sent,
        avg_sentence_words=round(words / n_sent, 1) if n_sent else 0.0,
    )

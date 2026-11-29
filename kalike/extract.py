"""Pick the most central sentences of a passage with TextRank (pure numpy, no model).

    python -m kalike.extract data/passages/01.txt [--k 5]
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Words ending in "." that do not end a sentence. Compared lowercased, with the dot.
ABBREVIATIONS = {
    "e.g.", "i.e.", "etc.", "vs.", "dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "sr.", "jr.",
    "no.", "nos.", "fig.", "figs.", "approx.", "ch.", "vol.", "pp.", "p.", "cf.", "govt.", "dept.",
    "km.", "cm.", "mm.", "kg.", "a.m.", "p.m.", "b.c.", "a.d.", "u.s.", "u.k.", "lt.", "col.", "gen.",
}
BULLET_RE = re.compile(r"^\s*(?:[-*•‣◦·]|\(?\d{1,2}[.)]|\(?[a-zA-Z][.)])\s+")
# End punctuation, optional closing quotes/brackets, then whitespace.
BOUNDARY_RE = re.compile(r"[.!?]+[\"'”’)\]]*\s+")
WORD_RE = re.compile(r"[a-z0-9]+")
MIN_WORDS = 5  # sentences shorter than this are picked only as a last resort
STOPWORDS = set(
    """a an the and or but if so of to in on at by for from with as is are was were be been being am
    it its this that these those there their they them he she his her him we our you your i me my
    has have had do does did not no can could will would shall should may might must also than then
    which who whom what when where why how all any some such into over under about up down out very
    just only more most other each both few many much one two""".split()
)


@dataclass(frozen=True)
class ScoredSentence:
    """A sentence with its position in the passage and its TextRank score."""

    index: int
    text: str
    score: float


def _is_abbreviation(chunk: str, end: int) -> bool:
    """True if the '.' ending at `end` belongs to an abbreviation, an initial or a list number."""
    start = chunk.rfind(" ", 0, end) + 1
    word = chunk[start:end + 1].lstrip("(\"'“‘").lower()
    if word in ABBREVIATIONS:
        return True
    # Single-letter initials such as the "B." and "R." in "Dr B. R. Ambedkar".
    return bool(re.fullmatch(r"[a-z]\.", word)) and chunk[end - 1].isupper()


def _split_chunk(chunk: str) -> list[str]:
    sentences, last = [], 0
    for m in BOUNDARY_RE.finditer(chunk):
        nxt = chunk[m.end():m.end() + 1]
        # Only break before something that can start a sentence: a capital, a digit or an opening quote.
        if not nxt or not (nxt.isupper() or nxt.isdigit() or nxt in "\"'“‘("):
            continue
        punct = m.group().rstrip().rstrip("\"'”’)]")
        if punct == "." and _is_abbreviation(chunk, m.start()):
            continue
        sentences.append(chunk[last:m.end()].strip())
        last = m.end()
    tail = chunk[last:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def split_sentences(text: str) -> list[str]:
    """Split a passage into sentences.

    Blank lines and bullet / numbered list lines always start a new sentence. Inside a paragraph,
    lines are joined and split after . ! ? (plus closing quotes) when the next word can start a
    sentence. Abbreviations (e.g., Dr., etc.), initials (B. R.) and decimals (3.14) are kept whole.
    """
    chunks: list[str] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        current: list[str] = []
        for line in para.splitlines():
            if BULLET_RE.match(line):
                if current:
                    chunks.append(" ".join(current))
                current = [BULLET_RE.sub("", line).strip()]
            elif line.strip():
                current.append(line.strip())
        if current:
            chunks.append(" ".join(current))
    sentences: list[str] = []
    for chunk in chunks:
        sentences.extend(s for s in _split_chunk(re.sub(r"\s+", " ", chunk)) if s)
    return sentences


def _tfidf(sentences: list[str]) -> np.ndarray:
    docs = [[w for w in WORD_RE.findall(s.lower()) if w not in STOPWORDS] for s in sentences]
    vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
    mat = np.zeros((len(docs), max(len(vocab), 1)))
    for r, d in enumerate(docs):
        for w in d:
            mat[r, vocab[w]] += 1.0
        if d:
            mat[r] /= len(d)
    df = (mat > 0).sum(axis=0)
    idf = np.log((1 + len(docs)) / (1 + df)) + 1.0
    mat *= idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def textrank_scores(sentences: list[str], damping: float = 0.85, tol: float = 1e-6, max_iter: int = 500) -> np.ndarray:
    """PageRank over the cosine-similarity graph of TF-IDF sentence vectors. Scores sum to 1."""
    n = len(sentences)
    if n == 0:
        return np.zeros(0)
    vecs = _tfidf(sentences)
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, 0.0)
    row_sums = sim.sum(axis=1, keepdims=True)
    # A sentence sharing no words with any other links to all sentences equally.
    trans = np.where(row_sums > 0, sim / np.where(row_sums == 0, 1, row_sums), 1.0 / n)
    rank = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        new = (1 - damping) / n + damping * trans.T @ rank
        if np.abs(new - rank).sum() < tol:
            rank = new
            break
        rank = new
    return rank / rank.sum()


def default_k(n_sentences: int, k: int = 5) -> int:
    """How many sentences to keep: `k` for normal passages, about half for short ones, all if under 3."""
    if n_sentences < 3:
        return n_sentences
    return min(k, n_sentences, max(3, round(n_sentences / 2)))


MAX_K = 8  # a long passage with many paragraphs may keep up to this many sentences
WORDS_PER_KEY = 70  # ... about one per this many words (a 250-word passage keeps 5, a 510-word one 6-7)


def _is_title(paragraph: str) -> bool:
    """A heading: one short line without end punctuation, e.g. "The Value of Time Management"."""
    p = paragraph.strip()
    return "\n" not in p and len(p.split()) <= 12 and not p.endswith((".", "!", "?", '"', "'", "”", "’"))


def key_sentences(text: str, k: int = 5) -> list[ScoredSentence]:
    """Return the key sentences in their ORIGINAL order. Exact duplicates count once; a title line is skipped.

    Paragraph-aware TextRank: first the best sentence of each paragraph (each paragraph is usually one idea:
    causes, effects, solutions ...), then the rest by TextRank score. A passage with more paragraphs than `k`
    keeps up to MAX_K sentences. Real case: a 510-word, 6-paragraph passage on global warming; plain top-5
    TextRank picked nothing from the effects, health and solutions paragraphs."""
    if not text or not text.strip():
        raise ValueError("The passage is empty. Fix: give a text file with 150-300 words of plain text.")
    seen, sentences, para_of = set(), [], []
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    for p_i, para in enumerate(paragraphs):
        if _is_title(para) and len(paragraphs) > 1:
            continue
        for s in split_sentences(para):
            key = re.sub(r"\W+", " ", s.lower()).strip()
            if key and key not in seen:
                seen.add(key)
                sentences.append(s)
                para_of.append(p_i)
    if not sentences:  # only a title: use it rather than fail
        sentences, para_of = [paragraphs[0].strip()], [0]
    scores = textrank_scores(sentences)
    long_enough_idx = [i for i in range(len(sentences)) if len(sentences[i].split()) >= MIN_WORDS]
    n_paras = len({para_of[i] for i in long_enough_idx})
    # More paragraphs than k: keep more, but only for long passages (stories with short dialogue paragraphs
    # are not long): about one key sentence per WORDS_PER_KEY words, at most MAX_K.
    by_length = round(len(text.split()) / WORDS_PER_KEY)
    keep = default_k(len(sentences), max(k, min(MAX_K, n_paras, by_length)))
    ranked = [int(i) for i in np.argsort(-scores, kind="stable")]
    # Very short sentences ("Meena nodded.") score high on one shared word but carry little
    # content, so pick them only if there are not enough longer ones.
    long_enough = [i for i in ranked if len(sentences[i].split()) >= MIN_WORDS]
    # 1. The best long-enough sentence of each paragraph (best paragraphs first, if there are too many).
    best_per_para: dict[int, int] = {}
    for i in long_enough:
        best_per_para.setdefault(para_of[i], i)
    picks = sorted(best_per_para.values(), key=lambda i: -scores[i])[:keep]
    # 2. Fill the remaining places by TextRank score.
    for i in long_enough + [i for i in ranked if i not in long_enough]:
        if len(picks) >= keep:
            break
        if i not in picks:
            picks.append(i)
    return [ScoredSentence(i, sentences[i], float(scores[i])) for i in sorted(picks)]


def main(argv: list[str] | None = None) -> int:
    """Print the chosen sentences for a passage file."""
    ap = argparse.ArgumentParser(description="Show the key sentences TextRank picks from a passage.")
    ap.add_argument("passage", type=Path)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args(argv)
    try:
        text = args.passage.read_text(encoding="utf-8")
        chosen = key_sentences(text, args.k)
    except (OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    total = len(split_sentences(text))
    print(f"{args.passage}: {total} sentences, keeping {len(chosen)} (original order)\n")
    for s in chosen:
        print(f"[{s.index:2}] ({s.score:.3f}) {s.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

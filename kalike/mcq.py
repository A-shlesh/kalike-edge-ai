"""Turn checked quiz questions into a no-typing quiz for children: 2 multiple-choice (a/b/c) + 1 true/false.

No model is used. The right answer is the model's answer that already passed every check in validate.py;
the two wrong options are taken from the SAME passage, without AI, so nothing new is invented:
- a number answer gets other numbers of the same length from the passage (e.g. 1962 -> 1982, 1994);
- a name (capitalised) gets other names from the passage;
- anything else gets other key words from OTHER sentences than the question's source sentence, so a
  wrong option cannot accidentally make the sentence true.
An option never repeats the answer or a word of the question. If two safe wrong options cannot be
found, the question is not used as a multiple-choice question.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from typing import Any

from rapidfuzz import fuzz

from kalike.extract import STOPWORDS, split_sentences
from kalike.validate import _stem, looks_like_title

WORD_RE = re.compile(r"[a-z0-9']+")
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]+")
NUMBER_RE = re.compile(r"\b\d[\d,]*\b")
ARTICLES = ("the ", "a ", "an ")
LETTERS = "abc"
MAX_ANSWER_WORDS = 3  # longer answers make poor multiple-choice options


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in WORD_RE.findall(text.lower())}


def _source_sentence(question: str, sentences: list[str]) -> int:
    context = question.replace("____", " ").lower()
    return max(range(len(sentences)), key=lambda i: fuzz.token_set_ratio(context, sentences[i].lower()))


def _shape(word: str) -> tuple[bool, bool]:
    """Rough word form, so options look alike: (plural-looking, -ing form)."""
    w = word.lower()
    return w.endswith("s") and not w.endswith("ss"), w.endswith("ing")


def _content_stems(text: str) -> set[str]:
    return {_stem(w) for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS}


def _noun_heads(sentence: str) -> list[str]:
    """Likely nouns: the last word of each phrase that follows "the / a / an / called / its / ...".
    E.g. "the thin outer covering of" -> "covering"; "a jelly-like substance called cytoplasm" ->
    "substance", "cytoplasm". No tagger needed, so nothing to download."""
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]*|[^\sA-Za-z]", sentence)
    heads, i = [], 0
    while i < len(tokens):
        if tokens[i].lower() in PHRASE_STARTERS:
            run = []
            j = i + 1
            while j < len(tokens) and len(run) < 3 and tokens[j][:1].isalpha() and tokens[j].lower() not in STOPWORDS:
                run.append(tokens[j])
                j += 1
            run = [w for w in run if not w.lower().endswith("ly")]  # "their day carefully": adverbs are not nouns
            if run:
                nxt = tokens[j].lower() if j < len(tokens) else ""
                if len(run) > 1 and nxt in VERB_FOLLOWERS:
                    run = run[:-1]  # "the word comes from", "their time well finish their": last word is a verb
                heads.append(run[-1])
            i = j if run else i + 1
        else:
            i += 1
    return heads


def _confirmed_nouns(passage: str) -> set[str]:
    """Words the passage itself writes right after "the / a / called / these / ..." (lower case). A head word is
    only trusted as a noun if it appears like this somewhere: filters out verbs and adverbs such as "rises",
    "well", "called" that a run of words can end with."""
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]*|[^\sA-Za-z]", passage)
    nouns = set()
    for i in range(len(tokens) - 1):
        if tokens[i].lower() not in PHRASE_STARTERS:
            continue
        nxt = tokens[i + 2].lower() if i + 2 < len(tokens) else "."
        # The word must END the phrase ("the atmosphere." / "the cell is"), not describe the next word
        # ("the gradual increase", "a global responsibility"): that filters out adjectives.
        if not nxt[:1].isalpha() or nxt in STOPWORDS:
            nouns.add(tokens[i + 1].lower())
    return nouns


PHRASE_STARTERS = {"the", "a", "an", "called", "named", "its", "their", "his", "her", "our", "this", "these",
                   "those", "each", "every", "some", "many", "most", "tiny", "small", "large"}
VERB_FOLLOWERS = {"from", "to", "into", "up", "down", "on", "over", "in", "at", "out", "off", "away", "back",
                  "the", "a", "an", "its", "their"}


def distractors(answer: str, question: str, passage: str, other_answers: list[str] | None = None,
                n: int = 2) -> list[str]:
    """Up to `n` wrong options for `answer`, taken from `passage` (see module docstring)."""
    answer = answer.strip().rstrip(".")
    sentences = split_sentences(passage) or [passage]
    src = _source_sentence(question, sentences)
    banned = _content_stems(question) | _content_stems(answer)
    out: list[str] = []

    def add(option: str) -> None:
        o_stems = _content_stems(option)
        if option and o_stems and not (o_stems & banned) and all(_content_stems(x) != o_stems for x in out) \
                and fuzz.ratio(option.lower(), answer.lower()) < 80:
            out.append(option)

    numbers = NUMBER_RE.findall(answer)
    if numbers:  # a number, year or date: swap one number for another of the same size from the passage
        num = numbers[-1]
        digits = len(num.replace(",", ""))
        for other in NUMBER_RE.findall(passage):
            option = answer[:answer.rfind(num)] + other + answer[answer.rfind(num) + len(num):]
            if len(other.replace(",", "")) == digits and other not in numbers and option not in out \
                    and other not in question:
                out.append(option)
        return out[:n]

    words = answer.split()
    article = next((a for a in ARTICLES if answer.lower().startswith(a)), "")
    if not article and words and words[0].lower() in STOPWORDS:
        return []  # e.g. "at rest": a wrong option like "at surface" would give the answer away
    core = answer[len(article):]
    # A capital makes it a NAME only if the passage never writes it in lower case. Real Pi case: the model
    # answered "Time" for a passage that writes "time"; treating it as a name found no options at all.
    proper = core[:1].isupper() and not re.search(rf"\b{re.escape(core[:1].lower() + core[1:])}\b", passage)
    cap = core[:1].isupper() and not proper  # an ordinary word written with a capital: capitalise the options too

    # 1. Other checked answers of a similar size (natural phrases, already grounded in the passage).
    for other in other_answers or []:
        o = other.strip().rstrip(".")
        if 0 < len(o.split()) <= MAX_ANSWER_WORDS and abs(len(o.split()) - len(words)) <= 1 \
                and (proper or cap) == o[:1].isupper() and not NUMBER_RE.search(o) \
                and not (o.split()[0].lower() in STOPWORDS and o.split()[0].lower() + " " not in ARTICLES):
            add(o)

    if len(core.split()) > 1 and not article:
        return out[:n]  # a phrase like "south-west monsoon winds": single words beside it would give it away

    # 2. Nouns (or names) from OTHER sentences, most frequent first, with a similar form (plural / -ing).
    counts: Counter[str] = Counter()
    first_seen: dict[str, int] = {}
    nouns = _confirmed_nouns(passage)
    for i, s in enumerate(sentences):
        if i == src:
            continue
        for head in _noun_heads(s):
            w = head.lower()
            if w in STOPWORDS or len(w) < 3 or head[0].isupper() != proper or (not proper and w not in nouns):
                continue
            key = head if proper else w
            counts[key] += 1
            first_seen.setdefault(key, len(first_seen))
    target = _shape(core.split()[-1]) if core.split() else (False, False)
    for word in sorted(counts, key=lambda k: (_shape(k) != target, -counts[k], first_seen[k])):
        if len(out) >= n:
            break
        word = word[:1].upper() + word[1:] if cap and not article else word
        add(f"{article}{word}" if article else word)
    return out[:n]


def cloze_from_sentence(sentence: str, passage: str, avoid_answers: set[str],
                        rng: random.Random | None = None) -> dict[str, Any] | None:
    """A multiple-choice fill-in-the-blank made WITHOUT AI from one key sentence of the passage: a key noun is
    blanked out and the wrong options come from other sentences. Used only when the model's own questions
    cannot fill the quiz. The answer is the passage's own word, so it is grounded by construction."""
    nouns = _confirmed_nouns(passage)  # only words the passage itself uses as nouns ("because", "moist" are not)
    words = dict.fromkeys(re.findall(r"[a-z][a-z'-]*", sentence))  # lower-case words of the sentence, in order
    sentence_stems = [_stem(w) for w in WORD_RE.findall(sentence.lower())]
    heads = [h for h in words if h not in STOPWORDS and len(h) >= 4 and h in nouns and not h.endswith("ly")
             and _content_stems(h).isdisjoint(avoid_answers)
             and sentence_stems.count(_stem(h)) == 1]  # "The ____ membrane ... of the cell" would give it away
    # Blank the most IMPORTANT noun: the one the passage repeats most (then the longest). Real Pi case: the
    # longest noun gave "The secret behind this ____ lies..." -> "difference", a weak question.
    freq = Counter(_stem(w) for w in WORD_RE.findall(passage.lower()))
    for head in sorted(heads, key=lambda h: (-freq[_stem(h.lower())], -len(h))):
        m = re.search(rf"\b{re.escape(head)}\b", sentence)
        if not m:
            continue
        q = sentence[:m.start()] + "____" + sentence[m.end():]
        mcq = make_mcq({"type": "fill_blank", "q": q, "answer": head}, passage, rng=rng)
        if mcq:
            mcq["from_type"] = "key_sentence"
            return mcq
    return None


def make_mcq(question: dict[str, str], passage: str, other_answers: list[str] | None = None,
             rng: random.Random | None = None) -> dict[str, Any] | None:
    """A 3-option multiple-choice version of a checked fill_blank or short recall question, or None."""
    if question["type"] not in ("fill_blank", "recall"):
        return None
    answer = question["answer"].strip().rstrip(".")
    if not answer or len(answer.split()) > MAX_ANSWER_WORDS:
        return None
    wrong = distractors(answer, question["q"], passage, other_answers)
    if len(wrong) < len(LETTERS) - 1:
        return None
    options = [answer] + wrong[:len(LETTERS) - 1]
    (rng or random.Random()).shuffle(options)
    return {"type": "mcq", "q": question["q"], "options": options, "answer_index": options.index(answer),
            "answer": answer, "from_type": question["type"]}


def _good_statement(sentence: str) -> bool:
    """A key sentence usable as a true/false statement: not dialogue and not a question. Real case (passage 08):
    '"Would you like a book?" he asked Meena.' is true, but it is not a fact a child can learn."""
    s = sentence.strip()
    return "?" not in s and s[:1] not in "\"'“‘" and not looks_like_title(s)


def build_quiz(questions: list[dict[str, str]], passage: str, rng: random.Random | None = None,
               n_mcq: int = 2, n_tf: int = 1, key_sentences: list[str] | None = None,
               min_bonus: int = 2) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(quiz, bonus): `n_mcq` multiple-choice + `n_tf` true/false questions, and the checked questions left
    over (also as multiple-choice / true/false) for a bonus round. Questions that cannot be made into a
    no-typing question are skipped. If the model's questions do not fill the quiz, the missing ones are made
    WITHOUT AI from `key_sentences` (a blanked key word, or the sentence itself as a true statement)."""
    rng = rng or random.Random()
    answers = [q["answer"] for q in questions if q["type"] != "true_false"]
    sources = [q for q in questions if q["type"] == "fill_blank"] + [q for q in questions if q["type"] == "recall"]
    mcqs = []
    for q in sources:
        m = make_mcq(q, passage, [a for a in answers if a != q["answer"]], rng)
        # Skip a question that tests the same answer or wording as one already chosen.
        if m and all(fuzz.token_set_ratio(m["q"], x["q"]) < 85 and
                     _content_stems(m["answer"]) != _content_stems(x["answer"]) for x in mcqs):
            mcqs.append(m)
    tfs = [dict(q) for q in questions if q["type"] == "true_false"]
    # Fill the gaps from the key sentences (no AI). Real Pi case: a passage where the model wrote only long
    # recall answers and no true/false gave no no-typing question at all.
    used_text = " ".join(q["q"] for q in mcqs + tfs)
    for s in key_sentences or []:
        if len(mcqs) >= n_mcq and len(tfs) >= n_tf:
            break
        if fuzz.partial_ratio(s.lower(), used_text.lower()) >= 90 or not 5 <= len(s.split()) <= 35 \
                or looks_like_title(s):
            continue  # already asked about, too short / long, or a heading rather than a sentence
        if len(mcqs) < n_mcq:
            m = cloze_from_sentence(s, passage, set().union(*[_content_stems(x["answer"]) for x in mcqs]), rng)
            if m:
                mcqs.append(m)
                used_text += " " + s
                continue
        if len(tfs) < n_tf and _good_statement(s):
            tfs.append({"type": "true_false", "q": s, "answer": "True", "from_type": "key_sentence"})
            used_text += " " + s
    quiz = mcqs[:n_mcq] + tfs[:n_tf]
    bonus = mcqs[n_mcq:] + tfs[n_tf:]
    # Not enough of one kind: use the other kind (still no typing). Never a typed question: if fewer than
    # n_mcq + n_tf no-typing questions can be made safely, the quiz is shorter.
    while len(quiz) < n_mcq + n_tf and bonus:
        quiz.append(bonus.pop(0))
    # A bonus round of at least `min_bonus` questions when the passage allows: the model's leftover checked
    # questions first, then more made WITHOUT AI from the key sentences not asked about yet (instant).
    for s in key_sentences or []:
        if len(bonus) >= min_bonus:
            break
        if fuzz.partial_ratio(s.lower(), used_text.lower()) >= 90 or not 5 <= len(s.split()) <= 35 \
                or looks_like_title(s):
            continue
        asked = set().union(*[_content_stems(x["answer"]) for x in mcqs + bonus if x["type"] == "mcq"])
        m = cloze_from_sentence(s, passage, asked, rng)
        if m or _good_statement(s):
            bonus.append(m or {"type": "true_false", "q": s, "answer": "True", "from_type": "key_sentence"})
            used_text += " " + s
    return quiz, bonus

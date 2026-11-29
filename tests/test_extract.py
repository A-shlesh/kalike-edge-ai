"""Sentence splitting and TextRank extraction, on real passages and edge cases."""
from pathlib import Path

import numpy as np
import pytest

from kalike.extract import default_k, key_sentences, split_sentences, textrank_scores

PASSAGES = Path(__file__).resolve().parent.parent / "data" / "passages"


def read(name):
    return (PASSAGES / name).read_text(encoding="utf-8")


# ---------- splitter ----------

def test_split_initials_and_years():
    assert split_sentences("Dr B. R. Ambedkar led it. It was adopted in 1949.") == [
        "Dr B. R. Ambedkar led it.", "It was adopted in 1949."]


def test_split_abbreviations_and_decimals():
    assert split_sentences("Use tools, e.g. a hammer. Pi is about 3.14 here. Mr. Rao agreed.") == [
        "Use tools, e.g. a hammer.", "Pi is about 3.14 here.", "Mr. Rao agreed."]


def test_split_quoted_speech_followed_by_lowercase():
    assert split_sentences('"Would you like a book?" he asked Meena. She nodded.') == [
        '"Would you like a book?" he asked Meena.', "She nodded."]


def test_split_bullets_numbers_and_newlines():
    text = "Key points:\n- Plants need light\n* Roots absorb water\n1. First item\n2) Second item\n\nNew paragraph"
    assert split_sentences(text) == [
        "Key points:", "Plants need light", "Roots absorb water", "First item", "Second item", "New paragraph"]


def test_split_joins_wrapped_lines():
    assert split_sentences("This sentence is\nwrapped over\nthree lines. Next one.") == [
        "This sentence is wrapped over three lines.", "Next one."]


def test_split_exclamation_and_question():
    assert split_sentences("Look out! Is it raining? Yes.") == ["Look out!", "Is it raining?", "Yes."]


# ---------- TextRank ----------

def test_scores_sum_to_one_and_favour_central_sentence():
    s = ["Plants make food from light.", "Plants need light and water to make food.",
         "Light helps plants make food.", "My uncle owns a red car."]
    scores = textrank_scores(s)
    assert scores.sum() == pytest.approx(1.0)
    assert int(np.argmin(scores)) == 3


def test_default_k():
    assert [default_k(n) for n in (0, 2, 3, 4, 8, 22)] == [0, 2, 3, 3, 4, 5]


@pytest.mark.parametrize("name", ["01.txt", "06.txt", "08.txt"])
def test_real_passages_give_5_sentences_in_original_order(name):
    chosen = key_sentences(read(name))
    assert len(chosen) == 5
    assert [c.index for c in chosen] == sorted(c.index for c in chosen)
    assert all(len(c.text.split()) >= 5 for c in chosen)
    assert all(c.text in read(name).replace("\n", " ") for c in chosen)


def test_photosynthesis_picks_core_facts():
    text = " ".join(c.text for c in key_sentences(read("01.txt")))
    assert "glucose" in text and "stomata" in text


def test_short_passage_returns_all():
    chosen = key_sentences("Water boils at 100 degrees. Ice melts at 0 degrees.")
    assert [c.text for c in chosen] == ["Water boils at 100 degrees.", "Ice melts at 0 degrees."]


def test_duplicate_sentences_counted_once():
    text = "Plants make food. Plants make food. Roots take in water. Leaves are green."
    assert [c.text for c in key_sentences(text)] == ["Plants make food.", "Roots take in water.", "Leaves are green."]


@pytest.mark.parametrize("bad", ["", "   \n  "])
def test_empty_input_is_a_clear_error(bad):
    with pytest.raises(ValueError, match="empty"):
        key_sentences(bad)

"""Chat templates per model family, plus the two task prompts: summary and quiz.

llama_main applies no chat template itself and sends the prompt as-is (docs/PHASE1_NOTES.md,
finding 1), so we format it here. Both task prompts are kept short on purpose: 1B-class models
follow short, concrete instructions much better than long ones.
"""
from __future__ import annotations

import json

SYSTEM = "You help school children learn from their textbooks. You follow the rules exactly."

# One tiny worked example (a different passage) to anchor the quiz JSON format.
EXAMPLE_PASSAGE = (
    "The Moon moves around the Earth. It takes about 27 days to go once around the Earth. "
    "The Moon has no light of its own. It shines because it reflects the light of the Sun."
)
# The model writes 5 candidates; the pipeline keeps the best 3 valid ones (one of each type when possible).
# Speed: most failed quiz attempts had 1-2 good questions, and each retry costs a full ~30 s call (laptop).
EXAMPLE_QUIZ = {
    "questions": [
        {"type": "recall", "q": "How long does the Moon take to go once around the Earth?", "answer": "about 27 days"},
        {"type": "recall", "q": "Why does the Moon shine?", "answer": "it reflects the light of the Sun"},
        {"type": "fill_blank", "q": "The Moon moves around the ____.", "answer": "Earth"},
        {"type": "fill_blank", "q": "The Moon shines because it reflects the light of the ____.", "answer": "Sun"},
        {"type": "true_false", "q": "The Moon has no light of its own.", "answer": "True"},
    ]
}


def chat_messages(family: str, messages: list[tuple[str, str]]) -> str:
    """Format a conversation [(role, text), ...] with roles system/user/assistant, ending ready for
    the assistant's next reply.

    Qwen3 thinking is turned off with the empty think block only, not '/no_think'
    (with both, Qwen3-0.6B answered the smoke prompt wrongly: PHASE1_NOTES.md finding 5).
    Earlier assistant turns get the same empty think block, as Qwen3's own template does.
    """
    if family == "llama3":
        turns = "".join(f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>" for role, text in messages)
        return f"<|begin_of_text|>{turns}<|start_header_id|>assistant<|end_header_id|>\n\n"
    if family == "qwen3":
        think = "<think>\n\n</think>\n\n"
        turns = "".join(
            f"<|im_start|>{role}\n{think if role == 'assistant' else ''}{text}<|im_end|>\n" for role, text in messages
        )
        return f"{turns}<|im_start|>assistant\n{think}"
    if family == "gemma3":
        # Not added until a Gemma 3 model is exported and its template is checked against real output.
        raise NotImplementedError("gemma3 chat template not added yet: no Gemma 3 model is exported")
    raise ValueError(f"Unknown model family '{family}'")


def chat_prompt(family: str, user: str, system: str | None = None) -> str:
    """Wrap one user message (and optional system message) in the family's chat template."""
    return chat_messages(family, ([("system", system)] if system else []) + [("user", user)])


def summary_user_message(key_sentences: list[str], grade: int, reminder: str | None = None, long: bool = False) -> str:
    """The summary instructions for the extracted key sentences, at a Class `grade` reading level.
    `long=True` asks for about twice as many sentences (the optional long summary)."""
    text = "\n".join(s.strip() for s in key_sentences)
    rules = [
        "Write 6 to 10 short sentences, about 70 to 110 words in total." if long else "Write 3 to 5 short sentences.",
        "Each sentence has at most 15 words.",
        f"Use simple words that a Class {grade} student knows.",
        "Use only facts from the text. Do not add new facts.",
        'Do not start with "This passage", "Here is" or "Summary". Write plain text only.',
    ]
    msg = (
        f"Rewrite this text from a Class {grade} textbook as a short summary for a Class {grade} student.\n\n"
        "Rules:\n" + "\n".join(f"- {r}" for r in rules) + f"\n\nText:\n{text}"
    )
    if reminder:
        msg += f"\n\nImportant: {reminder}"
    return msg


QUIZ_RULES = (
    "Make a quiz about each passage. Reply with JSON only, no other text.\n\n"
    "Rules:\n"
    "- 5 questions: 2 \"recall\", 2 \"fill_blank\", 1 \"true_false\".\n"
    "- Ask about the most important facts of the passage, not about its title.\n"
    "- Every answer is copied from the passage: one key word, name or number, at most 3 words.\n"
    "- recall: a question that ends with \"?\".\n"
    "- fill_blank: copy one sentence from the passage and replace one key word with ____.\n"
    "- true_false: copy one full TRUE sentence from the passage (not the title). Its answer is \"True\"."
)
# The rules are stated ONCE, in the system message. They used to be repeated in both user turns
# (the worked example's and the real one), which cost ~100 prompt tokens on every quiz call.
QUIZ_SYSTEM = f"{SYSTEM}\n\n{QUIZ_RULES}"


def quiz_user_message(passage: str, reminder: str | None = None) -> str:
    """The quiz request for one passage (plus a retry reminder, if any). The rules are in QUIZ_SYSTEM."""
    msg = f"Passage:\n{passage.strip()}"
    if reminder:
        msg += f"\n\nImportant: {reminder}"
    return msg


def quiz_messages(passage: str, reminder: str | None = None) -> list[tuple[str, str]]:
    """The quiz conversation. The worked example is an earlier user/assistant exchange, not text
    inside the request: with the example inside the request, both Llama 3.2 1B and Qwen3-0.6B
    copied the example's Moon questions instead of quizzing the real passage (Phase 3 preview)."""
    return [
        ("system", QUIZ_SYSTEM),
        ("user", quiz_user_message(EXAMPLE_PASSAGE)),
        ("assistant", json.dumps(EXAMPLE_QUIZ, separators=(",", ":"))),  # compact: fewer prompt tokens
        ("user", quiz_user_message(passage, reminder)),
    ]


def summary_prompt(family: str, key_sentences: list[str], grade: int, reminder: str | None = None,
                   long: bool = False) -> str:
    """Full formatted summary prompt for `family`, ready for the runner."""
    return chat_prompt(family, summary_user_message(key_sentences, grade, reminder, long), system=SYSTEM)


def quiz_prompt(family: str, passage: str, reminder: str | None = None) -> str:
    """Full formatted quiz prompt for `family`, ready for the runner."""
    return chat_messages(family, quiz_messages(passage, reminder))

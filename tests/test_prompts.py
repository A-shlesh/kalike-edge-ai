"""Snapshot tests for the summary and quiz prompts."""
import json

from kalike.prompts import (EXAMPLE_PASSAGE, EXAMPLE_QUIZ, QUIZ_RULES, QUIZ_SYSTEM, SYSTEM, chat_messages,
                            quiz_messages, quiz_prompt,
                            quiz_user_message, summary_prompt, summary_user_message)


def test_summary_message_snapshot():
    assert summary_user_message(["Plants make food.", "Leaves are green."], grade=6) == (
        "Rewrite this text from a Class 6 textbook as a short summary for a Class 6 student.\n\n"
        "Rules:\n"
        "- Write 3 to 5 short sentences.\n"
        "- Each sentence has at most 15 words.\n"
        "- Use simple words that a Class 6 student knows.\n"
        "- Use only facts from the text. Do not add new facts.\n"
        '- Do not start with "This passage", "Here is" or "Summary". Write plain text only.\n\n'
        "Text:\nPlants make food.\nLeaves are green."
    )


def test_summary_reminder_is_appended():
    assert summary_user_message(["A."], 5, reminder="Keep each sentence short.").endswith(
        "\n\nImportant: Keep each sentence short.")


def test_quiz_rules_once_in_system_and_passage_in_user_turn():
    assert QUIZ_SYSTEM.startswith(SYSTEM) and QUIZ_RULES in QUIZ_SYSTEM
    assert '5 questions: 2 "recall", 2 "fill_blank", 1 "true_false"' in QUIZ_RULES
    assert quiz_user_message("  The Sun is a star.  ") == "Passage:\nThe Sun is a star."


def test_quiz_example_is_an_earlier_turn_not_inside_the_request():
    msgs = quiz_messages("The Sun is a star.")
    assert [role for role, _ in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[0][1] == QUIZ_SYSTEM
    assert EXAMPLE_PASSAGE in msgs[1][1]
    assert json.loads(msgs[2][1]) == EXAMPLE_QUIZ and len(EXAMPLE_QUIZ["questions"]) == 5
    assert "Moon" not in msgs[3][1] and msgs[3][1].endswith("The Sun is a star.")
    assert sum(QUIZ_RULES in text for _, text in msgs) == 1     # rules stated once (fewer prompt tokens)


def test_llama3_multi_turn_snapshot():
    assert chat_messages("llama3", [("user", "Q1"), ("assistant", "A1"), ("user", "Q2")]) == (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nQ1<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nA1<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nQ2<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def test_qwen3_multi_turn_snapshot_empty_think_on_assistant_turns():
    assert chat_messages("qwen3", [("user", "Q1"), ("assistant", "A1"), ("user", "Q2")]) == (
        "<|im_start|>user\nQ1<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nA1<|im_end|>\n"
        "<|im_start|>user\nQ2<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_full_prompts_use_family_template_and_system():
    llama = summary_prompt("llama3", ["Plants make food."], 6)
    assert llama.startswith(f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{SYSTEM}<|eot_id|>")
    assert llama.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    qwen = quiz_prompt("qwen3", "The Sun is a star.")
    assert qwen.startswith(f"<|im_start|>system\n{QUIZ_SYSTEM}<|im_end|>\n<|im_start|>user\n")
    assert qwen.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "/no_think" not in qwen


def test_prompts_stay_short():
    # Small models do worse on long prompts: keep the fixed instruction part small.
    assert len(quiz_user_message("").split()) < 150
    assert len(summary_user_message([], 6).split()) < 80

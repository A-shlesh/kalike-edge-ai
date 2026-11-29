"""Print the summary and questions saved by `kalike run --json`.

Usage: python scripts/show_lessons.py results/chain10/03.json [more.json ...]
"""
import json
import sys

for path in sys.argv[1:]:
    data = json.load(open(path))
    lesson = data["lesson"]
    authors = lesson.get("question_models") or ["?"] * len(lesson["questions"])
    print(f"== {lesson['passage_id']} (Class {lesson['grade']}) {'PASS' if lesson['passed'] else 'FAIL'}")
    print(f"   SUMMARY: {lesson['summary']}")
    for q, m in zip(lesson["questions"], authors):
        print(f"   [{q['type']}] {q['q']}  ->  {q['answer']}   ({m})")

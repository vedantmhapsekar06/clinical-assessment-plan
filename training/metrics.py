"""Scores for generated plans. No extra packages needed."""
import re

from textprep import numbers


def _words(text):
    return re.findall(r"[a-z0-9.]+", text.lower())


def rouge_l(prediction: str, reference: str) -> float:
    a, b = _words(prediction), _words(reference)
    if not a or not b:
        return 0.0
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return 2 * row[-1] / (len(a) + len(b))


def score(predictions: list[str], examples: list[dict]) -> dict:
    n = len(examples)
    with_heading = invented = stated = 0
    for pred, ex in zip(predictions, examples):
        with_heading += bool(re.search(r"\b(Assessment|Problems|Follow\s?-\s?up)\s*:", pred))
        nums = numbers(pred)
        stated += len(nums)
        invented += len(nums - numbers(ex["note"]))
    return {
        "examples": n,
        "rouge_l": round(sum(rouge_l(p, e["target"]) for p, e in zip(predictions, examples)) / n, 4),
        "has_section_headings": round(with_heading / n, 4),
        # Not all of these are errors: "return in 2 weeks" is a legitimate new number.
        "numbers_not_in_note": round(invented / stated, 4) if stated else None,
    }

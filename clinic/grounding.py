"""Check generated statements against the note they claim to describe."""
import re

from .textprep import numbers

_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
          "eight": "8", "nine": "9", "ten": "10", "twelve": "12"}


def normal(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("\u2011", "-").replace("\u2013", "-").replace("\u202f", " ")
    text = re.sub(r"(?<!\w)'|'(?!\w)", "", text)  # quote marks, but not apostrophes
    return re.sub(r"\s+", " ", re.sub(r"[\"“”*]", "", text)).strip(" .,;:")


def quote_found(quote: str, note: str) -> bool:
    q = normal(quote)
    if len(q) < 3:
        return False
    # Whole words only, so a quote of "1.4" is not matched inside "11.4".
    return re.search(rf"(?<![\w.]){re.escape(q)}(?![\w]|\.\d)", normal(note)) is not None


def new_numbers(text: str, note: str) -> list[str]:
    text = re.sub(r"\b12[- ]lead\b|\bB[- ]?12\b", "", text, flags=re.I)  # names, not values
    known = numbers(note) | {d for w, d in _WORDS.items() if re.search(rf"\b{w}\b", note, re.I)}
    return sorted(numbers(text) - known, key=float)


_FILLER = {"mellitus", "disease", "suspected", "possible", "probable", "likely", "known", "history", "with", "from",
           "type", "stage", "and", "the", "due", "secondary", "status"}


def _terms(text: str) -> list[str]:
    text = normal(text).replace("aemi", "emi").replace("oedem", "edem").replace("haem", "hem")
    return [w for w in re.findall(r"[a-z]{3,}", text) if w not in _FILLER]


def diagnosis_written(title: str, note: str) -> bool:
    """True if every meaningful word of a diagnosis appears in the note."""
    known = {w[:6] for w in _terms(note)}
    words = _terms(title)
    return bool(words) and all(w[:6] in known for w in words)


def check(text: str, evidence: list[str], note: str, suggestion: bool = False) -> tuple[list[dict], list[str]]:
    """Return evidence marked found/not found, and plain-language flags.

    `suggestion` marks follow-up ideas: they may go beyond the note, so a missing
    quote is not flagged, but any new number still is.
    """
    # A quote shortened with "..." is checked as its separate parts.
    evidence = [p for q in evidence for p in re.split(r"\s*(?:\.{3}|\u2026)\s*", q)]
    marked = [{"quote": q.strip(), "found": quote_found(q, note)} for q in evidence if q.strip()]
    flags = []
    if any(not e["found"] for e in marked):
        flags.append("A quoted source is not in the note")
    if not marked and not suggestion:
        flags.append("No supporting text from the note")
    if extra := new_numbers(text, note):
        flags.append(("Number" if len(extra) == 1 else "Numbers") + " not in the note: " + ", ".join(extra))
    return marked, flags

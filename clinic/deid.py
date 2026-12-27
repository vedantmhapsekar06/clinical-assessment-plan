"""Remove obvious identifiers before any text leaves this computer.

Pattern based, so it lowers the risk but cannot guarantee anonymity: a name in
the middle of a sentence with no title in front of it will get through.
"""
import re

_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
_NAME = r"[A-Z][a-zA-Z'\-]+(?:[ \t]+[A-Z][a-zA-Z'\-]+){0,2}"
_RULES = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]*\w")),
    ("ID", re.compile(r"\b(?:MRN|UHID|Aadhaar|ABHA|SSN|(?:patient|hospital|record)\s*(?:id|no|number))"
                      r"\s*[.:#]?\s*[A-Z]*[\d][\w\-]*(?:[ ]\d{4}){0,3}", re.I)),
    ("ID", re.compile(r"\b(?:\d{4}[ -]\d{4}[ -]\d{4}|\d{3}-\d{2}-\d{4})\b")),
    ("PHONE", re.compile(r"(?<![\d.])(?:\+\d{1,3}[ -]?)?(?:\(\d{3}\)[ ]?\d{3}-\d{4}|\d{3}-\d{3}-\d{4}|[6-9]\d{4}[ -]?\d{5})(?![\d.])")),
    ("DATE", re.compile(rf"\b(?:\d{{1,2}}[/-]\d{{1,2}}[/-](?:19|20)?\d{{2}}|(?:19|20)\d{{2}}-\d{{2}}-\d{{2}}|"
                        rf"\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH},?\s+\d{{4}}|{_MONTH}\s+\d{{1,2}},?\s+\d{{4}})\b")),
    ("NAME", re.compile(rf"(?<=\b[Nn]ame:)[ \t]*{_NAME}|(?<=\b[Pp]atient:)[ \t]*{_NAME}")),
    ("NAME", re.compile(rf"\b(?:Mr|Mrs|Ms|Miss|Dr|Shri|Smt)\b\.?[ \t]+{_NAME}")),
]


def redact(text: str) -> tuple[str, int]:
    """Return the text with identifiers replaced, and how many were replaced."""
    total = 0
    for label, pattern in _RULES:
        text, n = pattern.subn(lambda m: (" " if m.group(0)[:1].isspace() else "") + f"[{label}]", text)
        total += n
    return text, total

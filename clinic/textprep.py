"""Text format shared by training (Colab) and serving (the app).

The notebook embeds this file unchanged, so the model always sees the same
prompt when it is used as when it was trained. Standard library only.
"""
import re

PROMPT = "Clinical note : {note} Assessment and plan :"
MAX_TOTAL = 1024      # BioGPT's position limit
MAX_TARGET = 352      # tokens kept for the generated plan

# Sentences that describe an action or arrangement rather than a judgement.
_ACTION = re.compile(
    r"\b(will|should|recommend\w*|follow[- ]?up|return|continue[sd]?|start(?:ed)?|stop|order(?:ed)?|"
    r"prescri\w+|refer\w*|schedul\w+|repeat\w*|monitor\w*|obtain|consider\w*|advis\w+|"
    r"instruct\w*|counsel\w*|recheck\w*|check|avoid|increase|decrease|discharge[d]?|plan(?:ned)?|"
    r"need(?:s|ed)? to|we'll|i'll|call|discuss\w*)\b", re.I)


def clean(text: str) -> str:
    """Undo MTSamples' comma-for-newline export and collapse whitespace."""
    text = text.replace("\r", "\n").replace("\u2022", " ")
    text = re.sub(r"([.:?!;)])[ \t]*,(?=\s*\S)", r"\1\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def sentences(text: str) -> list[str]:
    text = re.sub(r"\b(Dr|Mr|Mrs|Ms|vs|approx|No|St)\.", r"\1<dot>", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])|\n+", text)
    return [p.replace("<dot>", ".").strip() for p in parts if p.strip()]


def is_action(sentence: str) -> bool:
    return bool(_ACTION.search(sentence))


def split_numbered(text: str) -> tuple[str, list[str]]:
    """Return (lead-in, items) for text numbered 1., 2., 3. in order."""
    marks, want = [], 1
    for m in re.finditer(r"(?:(?<=\s)|(?<=^)|(?<=[.,:;]))(\d{1,2})\s?[.)]\s*(?=[A-Za-z(])", text):
        if int(m.group(1)) == want:
            marks.append(m)
            want += 1
    if len(marks) < 2:
        return text, []
    ends = [m.start() for m in marks[1:]] + [len(text)]
    items = [flat(text[m.end():e]).strip(" ,;") for m, e in zip(marks, ends)]
    return text[:marks[0].start()], [i for i in items if i]


def numbers(text: str) -> set[str]:
    """Numeric values in a text, ignoring list markers such as '2 )' or '2.'."""
    text = re.sub(r"(?:(?<=\s)|^)\d{1,2}\s?\)(?=\s)", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in re.findall(r"\d+(?:\.\d+)?", text)}


def format_target(assessment: str, problems: list[str], follow_up: str) -> str:
    out = []
    if flat(assessment):
        out.append("Assessment : " + flat(assessment))
    if problems:
        out.append("Problems : " + " ".join(f"{i} ) {flat(p)}" for i, p in enumerate(problems, 1)))
    if flat(follow_up):
        out.append("Follow-up : " + flat(follow_up))
    return " ".join(out)


def parse_output(text: str) -> dict:
    """Read a BioGPT draft back into sections. Tolerates missing sections."""
    parts = re.split(r"\b(Assessment|Problems|Follow\s?-\s?up)\s*:", flat(text))
    got = {"assessment": "", "problems": [], "follow_up": ""}
    if len(parts) == 1:
        got["assessment"] = parts[0].strip()
        return got
    # Text before the first heading belongs to the assessment.
    got["assessment"] = parts[0].strip()
    for head, body in zip(parts[1::2], parts[2::2]):
        body = body.strip()
        if head == "Assessment":
            got["assessment"] = (got["assessment"] + " " + body).strip()
        elif head == "Problems":
            items = re.split(r"(?:^|\s)\d{1,2}\s?\)\s+", " " + body)
            # The model sometimes numbers a problem twice: "1) 1. Angina".
            items = [re.sub(r"^\d{1,2}\s?\.\s+", "", i.strip()) for i in items]
            got["problems"] += [i for i in items if i]
        else:
            got["follow_up"] = (got["follow_up"] + " " + body).strip()
    return got


def fit_note_ids(ids: list[int], budget: int) -> list[int]:
    """Shorten a long note by cutting the middle.

    The opening holds the complaint and history; the end holds exam and labs.
    """
    if len(ids) <= budget:
        return list(ids)
    head = int(budget * 0.55)
    return list(ids[:head]) + list(ids[len(ids) - (budget - head):])


def encode_prompt(tokenizer, note: str, reserve: int = MAX_TARGET) -> list[int]:
    before, after = PROMPT.split("{note}")
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    start, end = [tokenizer.eos_token_id] + enc(before.strip()), enc(after.strip())
    # Notes can exceed the model limit before trimming; that is expected here.
    body = enc(flat(clean(note)))
    return start + fit_note_ids(body, MAX_TOTAL - reserve - len(start) - len(end)) + end

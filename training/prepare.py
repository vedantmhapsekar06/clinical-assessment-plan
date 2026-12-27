"""Turn public clinical notes into (note before the plan -> doctor's plan) pairs.

Sources: MTSamples (transcribed reports) and ACI-Bench (visit notes, CC BY 4.0).
Everything from the first assessment/plan heading onward is removed from the
input, so the answer never appears in the question.
"""
import hashlib
import random
import re

from textprep import clean, flat, format_target, is_action, sentences, split_numbered

ASSESS = r"ASSESSMENTS?|IMPRESSIONS?|CLINICAL IMPRESSION|DIAGNOSTIC IMPRESSION"
PLAN = r"PLAN|TREATMENT PLAN|PLAN OF CARE|RECOMMENDATIONS?|INSTRUCTIONS|DISPOSITION|FOLLOW[- ]?UP"
BOTH = rf"(?:{ASSESS})\s*(?:AND|&|/|,)\s*(?:{PLAN})"
HEAD = re.compile(rf"(?:^|\n|(?<=[.:)] ))({BOTH}|{ASSESS}|{PLAN})\s*(?::|(?=\n))")
ANY_HEAD = re.compile(r"(?:^|\n)([A-Z][A-Z /&,\-]{3,45})(?::|(?=\n))")

# Reports where "impression" is an image reading or an operation, not a visit plan.
SKIP = {"Radiology", "Surgery", "Autopsy", "Lab Medicine - Pathology", "Letters",
        "Diets and Nutritions", "Speech - Language", "Dentistry"}

OPERATION = re.compile(r"PRE-?OP(?:ERATIVE)? DIAGNOS|PROCEDURES? PERFORMED|OPERATIVE PROCEDURE|ANESTHESIA:")


def split_note(raw: str):
    """Return (input text, assessment text, plan text) or None."""
    text = clean(raw)
    first = HEAD.search(text)
    if not first:
        return None
    source, rest = text[:first.start()].strip(), text[first.start():]
    heads = [(m.start(), m.end(), m.group(1).strip()) for m in ANY_HEAD.finditer(rest)]
    if not heads or heads[0][0] > 1:
        heads.insert(0, (0, first.end() - first.start(), first.group(1)))
    assess, plan = [], []
    for i, (_, end, name) in enumerate(heads):
        body = rest[end:heads[i + 1][0] if i + 1 < len(heads) else len(rest)].lstrip(": ").strip()
        if re.fullmatch(BOTH, name) or re.fullmatch(ASSESS, name):
            assess.append(body)
        elif re.fullmatch(PLAN, name):
            plan.append(body)
    return source, "\n".join(assess).strip(), "\n".join(plan).strip()


def headed_problems(text: str) -> list[str]:
    """ACI-Bench style: 'Hypertension.' on its own line, then its details."""
    if not re.search(r"Medical (?:Reasoning|Treatment)", text):
        return []
    items, lines = [], text.split("\n")
    for i, line in enumerate(lines):
        follows = i + 1 < len(lines) and re.match(r"\W*(Medical|Specialist|Additional|Patient Ed)", lines[i + 1])
        if follows and not re.match(r"\W*(Medical|Specialist|Additional|Patient)\b", line) and len(line) < 120:
            items.append(re.sub(r"^\d{1,2}\s?[.)]\s+", "", line.strip()))
        elif items and not re.match(r"\W*Patient Agreements", line):
            items[-1] += " " + re.sub(r"^\W*(Medical (?:Reasoning|Treatment)|Specialist Referrals|"
                                      r"Additional Testing|Patient Education[^:]*)\s*:\s*", "", line.strip())
    return items


def build_target(assess: str, plan: str) -> str:
    headed = headed_problems(assess) or headed_problems(plan)
    if headed:
        return format_target("", headed, "" if headed_problems(plan) else plan)
    lead, items = split_numbered(assess)
    if not items and not assess:
        lead, items = split_numbered(plan)
        plan = ""
    if not items:
        sents = sentences(lead)
        lead = " ".join(s for s in sents if not is_action(s))
        plan = " ".join([s for s in sents if is_action(s)] + [plan])
    # A numbered plan reads as plain sentences under Follow-up.
    plan = re.sub(r"(?:(?<=\s)|^)\d{1,2}\s?[.)]\s+(?=[A-Z])", "", plan)
    return format_target(lead, items, plan)


def make_pair(raw: str, source: str, split: str | None = None):
    got = split_note(raw)
    if not got:
        return None
    note, assess, plan = got
    target = build_target(assess, plan)
    if len(note) < 300 or not 60 <= len(target) <= 2200:
        return None
    return {"note": flat(note), "target": target, "source": source, "split": split}


def _shingles(text: str) -> set[int]:
    words = re.findall(r"[a-z]+", text.lower())
    return {hash(tuple(words[i:i + 5])) for i in range(max(1, len(words) - 4))}


def group_duplicates(pairs: list[dict], threshold: float = 0.5) -> list[int]:
    """Give near-identical notes one group id, so no copy crosses the split."""
    parent = list(range(len(pairs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sets, index = [_shingles(p["note"]) for p in pairs], {}
    for i, s in enumerate(sets):
        counts = {}
        for g in s:
            for j in index.get(g, ()):
                counts[j] = counts.get(j, 0) + 1
            index.setdefault(g, []).append(i)
        for j, shared in counts.items():
            if shared / min(len(s), len(sets[j])) >= threshold:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(pairs))]


def build_dataset(mt_rows, aci_rows, seed: int = 13) -> dict[str, list[dict]]:
    """mt_rows: (transcription, specialty). aci_rows: (note, official split)."""
    pairs, seen = [], set()
    raw = [(t, "mtsamples", None) for t, spec in mt_rows
           if isinstance(t, str) and str(spec).strip() not in SKIP and not OPERATION.search(t)]
    # A report is filed under several specialties; a radiology listing means the
    # "impression" is an image reading wherever else it appears.
    imaging = {flat(t) for t, spec in mt_rows if isinstance(t, str) and str(spec).strip() == "Radiology"}
    raw = [r for r in raw if flat(r[0]) not in imaging]
    raw += [(n, "aci-bench", s) for n, s in aci_rows]
    for text, source, split in raw:
        pair = make_pair(text, source, split)
        if not pair:
            continue
        key = hashlib.sha1((pair["note"] + pair["target"]).lower().encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            pairs.append(pair)

    groups: dict[int, list[dict]] = {}
    for pair, g in zip(pairs, group_duplicates(pairs)):
        groups.setdefault(g, []).append(pair)
    out = {"train": [], "valid": [], "test": []}
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    for n, g in enumerate(order):
        members = groups[g]
        official = {m["split"] for m in members if m["split"]}
        # ACI-Bench test3 stays held out; its other parts are too useful as
        # training data here, and our derived task has no published scores.
        if "test3" in official:
            name = "test"
        elif "valid" in official:
            name = "valid"
        elif official:
            name = "train"
        else:
            name = ("test", "valid")[n % 10] if n % 10 < 2 else "train"
        # Held-out groups contribute one note each, so copies don't get extra weight.
        out[name] += members if name == "train" else members[:1]
    return out

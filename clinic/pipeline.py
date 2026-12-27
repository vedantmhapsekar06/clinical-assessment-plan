"""Note in, reviewable plan out."""
import re
from uuid import uuid4

from . import rules
from .deid import redact
from .groq_client import GroqError, organise
from .grounding import check, diagnosis_written, normal
from .textprep import parse_output, sentences

FIELDS = [("notes", "HISTORY OF PRESENT ILLNESS"), ("symptoms", "SYMPTOMS"),
          ("diagnosis", "DIAGNOSIS"), ("labs", "RESULTS")]
SECTIONS = ("clinical_assessment", "relevant_findings", "problems", "follow_up")


# A target of 92% or more, which can be harmful in COPD. Groq suggests it often.
_HIGH_OXYGEN = re.compile(r"(?:maintain|keep|target|goal)[^.;]{0,40}(?:≥|>|above|at least|over)\s*9[2-9]\s?%", re.I)


class NothingAvailable(Exception):
    pass


def compose(fields: dict) -> str:
    return "\n\n".join(f"{head}\n{fields[k].strip()}" for k, head in FIELDS if fields.get(k, "").strip())


def item(text, evidence, note, source, *, title="", tag="", suggestion=False) -> dict:
    marked, flags = check(f"{title} {text}", evidence, note, suggestion)
    if rules.mentions(r"\bcopd\b|chronic obstructive", note) and _HIGH_OXYGEN.search(text):
        flags.append("COPD: the usual oxygen target is 88 to 92%")
    return {"id": uuid4().hex[:8], "title": title.strip(), "text": text.strip(), "tag": tag, "evidence": marked,
            "flags": flags, "source": source, "state": "pending"}


# Generous limits: they only bite when the model gets stuck repeating itself.
LIMITS = {"clinical_assessment": 5, "relevant_findings": 30, "problems": 15, "follow_up": 12, "missing_information": 6}


def _without_repeats(answer: dict) -> dict:
    out = dict(answer)
    for section, limit in LIMITS.items():
        seen, kept = set(), []
        for x in answer[section]:
            key = normal(x.get("title") or x.get("text") or x.get("item") or "")
            if key and key not in seen:
                seen.add(key)
                kept.append(x)
        out[section] = kept[:limit]
    return out


def _from_groq(answer: dict, note: str) -> dict:
    answer = _without_repeats(answer)
    return {
        "clinical_assessment": [item(x["text"], x["evidence"], note, "groq") for x in answer["clinical_assessment"]],
        "relevant_findings": [item(x["text"], x["evidence"], note, "groq", tag=x["kind"])
                              for x in answer["relevant_findings"]],
        # The label is decided in code, so the text must not claim it too.
        "problems": [item(re.sub(r"^(?:stated in (?:the )?note|possible)\s*[;:.,]\s*", "", x["summary"], flags=re.I), x["evidence"], note, "groq", title=x["title"], tag=x["certainty"] if diagnosis_written(x["title"], note) else "possible")
                     for x in answer["problems"]],
        "follow_up": [item(x["text"], x["evidence"], note, "groq", suggestion=True) for x in answer["follow_up"]],
    }


def _from_draft(draft: str, note: str) -> dict:
    """Use BioGPT's own sections when Groq is unavailable."""
    got = parse_output(draft)
    problems = []
    for text in got["problems"]:
        title, _, rest = text.partition(". ")
        if len(title) > 120:
            title, rest = "", text
        problems.append(item(rest, [], note, "biogpt", title=title.rstrip(".")))
    return {
        "clinical_assessment": [item(got["assessment"], [], note, "biogpt")] if got["assessment"] else [],
        "relevant_findings": [],
        "problems": problems,
        "follow_up": [item(s, [], note, "biogpt", suggestion=True) for s in sentences(got["follow_up"])],
    }


def generate(fields: dict, biogpt, groq_key: str, groq_models: list[str], ask=organise, library=None) -> dict:
    note, redactions = redact(compose(fields))
    missing = rules.missing_information(note)
    abnormal = rules.abnormal_values(note)
    notices, draft, cases, answer, model = [], "", [], None, ""
    ready = biogpt.state == "ready"

    if groq_key:
        if library is not None:
            try:
                cases = library.similar(note, biogpt)
            except Exception as error:  # a plan without examples is better than none
                notices.append(f"Similar cases could not be searched: {error}")
        if not ready:
            notices.append(("Similar cases were found by shared words only. " if cases else "BioGPT was not used. ") + biogpt.detail)
        try:
            answer, model = ask(note, "", [m["item"] for m in missing], groq_key, groq_models, cases=cases)
            answer = _without_repeats(answer)
        except GroqError as error:
            notices.append(str(error))
    else:
        notices.append("Groq was not used. Add GROQ_API_KEY to .env to turn it on.")

    # BioGPT's own writing is much weaker than Groq's, so it is only the fallback.
    if answer is None:
        if ready:
            try:
                draft = biogpt.draft(note)
            except Exception as error:
                notices.append(f"BioGPT could not draft this note: {error}")
        elif not groq_key:
            notices.append(f"BioGPT was not used. {biogpt.detail}")

    if answer is None and not draft:
        raise NothingAvailable(" ".join(notices))
    if answer is None:
        notices.append("This is BioGPT's own draft. Its statements have no quoted sources, so check each one.")
    plan = _from_groq(answer, note) if answer else _from_draft(draft, note)

    # Every abnormal value the fixed rules can read must be on the page.
    covered = " ".join(normal(i["text"] + " " + " ".join(e["quote"] for e in i["evidence"]))
                       for i in plan["relevant_findings"])
    for a in abnormal:
        if not _mentioned(a, covered):
            tag = "vital" if a["name"] in ("Blood pressure", "Heart rate", "Temperature", "Oxygen saturation",
                                           "Respiratory rate") else "lab"
            found = item(a["text"], [a["quote"]], note, "rule", tag=tag)
            # The rule rescales counts such as 14,200 to 14.2, so its number is not a new claim.
            found["flags"] = [f for f in found["flags"] if not f.startswith("Number")]
            plan["relevant_findings"].append(found)

    listed = {normal(m["item"]) for m in missing}
    gaps = [{**m, "source": "rule"} for m in missing]
    gaps += [{**m, "about": "", "source": "groq"} for m in (answer or {}).get("missing_information", [])
             if not any(set(g.split()) <= set(normal(m["item"]).split()) for g in listed)]
    plan["missing"] = [{"id": uuid4().hex[:8], **g, "resolved": False, "response": ""} for g in gaps]

    return {
        "plan": plan,
        "meta": {
            "note": note, "redactions": redactions, "draft": draft, "notices": notices,
            "cases": cases if answer else [],
            "critical": [a["text"] for a in abnormal if a["critical"]],
            "models": (["BioGPT + LoRA"] if draft or (answer and cases and ready) else []) + ([f"Groq {model}"] if model else []),
        },
    }


def _mentioned(finding: dict, text: str) -> bool:
    quoted = re.findall(r"[\d.,/ ]*\d", finding["quote"])
    values = {finding["value"], quoted[-1].strip(" ,.") if quoted else finding["value"]}
    return any(re.search(rf"(?<![\d.]){re.escape(v.lower())}(?!\d|\.\d)", text) for v in values)


def as_text(case: dict) -> str:
    """Plain text for pasting into a record system."""
    plan, out = case["plan"], []
    if case["status"] == "signed":
        out.append(f"Reviewed and signed by {case['signed_by']} on {case['signed_at'][:16].replace('T', ' ')} UTC")
    else:
        out.append("DRAFT - NOT YET REVIEWED BY A DOCTOR")
    heads = ["CLINICAL ASSESSMENT", "RELEVANT FINDINGS", "PROBLEM-WISE SUMMARY", "FOLLOW-UP CONSIDERATIONS"]
    for key, head in zip(SECTIONS, heads):
        out += ["", head]
        for n, i in enumerate(plan[key], 1):
            lead = f"{n}. " if key == "problems" else "- "
            out.append(lead + ": ".join(p for p in (i["title"], i["text"]) if p))
        if not plan[key]:
            out.append("None recorded")
    answered = [m for m in plan["missing"] if m["resolved"] and m["response"].strip()]
    still = [m["item"] for m in plan["missing"] if not m["resolved"]]
    if answered:
        out += ["", "INFORMATION ADDED ON REVIEW"] + [f"- {m['item']}: {m['response'].strip()}" for m in answered]
    if still:
        out += ["", "NOT DOCUMENTED"] + [f"- {s}" for s in still]
    return "\n".join(out) + "\n"

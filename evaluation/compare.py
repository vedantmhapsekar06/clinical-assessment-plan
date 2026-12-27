"""Compare ways of combining BioGPT and Groq against plans doctors really wrote.

Each held-out note gets a plan from every variant. A different model, which is
not told which variant is which, lists the doctor's key points and marks the
plans that cover each one. Results are cached, so an interrupted run continues.
"""
import json
import os
import random
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import httpx

from clinic import rules
from clinic.groq_client import URL, GroqError, organise
from clinic.pipeline import SECTIONS, _from_groq

WRITER, JUDGE = "openai/gpt-oss-120b", "qwen/qwen3.8-27b"
_STR = {"type": "string"}
JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["points", "errors"],
    "properties": {
        "points": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["point", "doctor_quote", "kind", "covered_by"],
            "properties": {"point": _STR, "doctor_quote": _STR, "kind": {"type": "string", "enum": ["diagnosis", "action"]},
                           "covered_by": {"type": "array", "items": {
                               "type": "object", "additionalProperties": False, "required": ["draft", "draft_quote"],
                               "properties": {"draft": _STR, "draft_quote": _STR}}}}}},
        "errors": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["plan", "error"],
            "properties": {"plan": _STR, "error": _STR}}}}}
JUDGE_PROMPT = """You compare draft clinical plans with the plan the patient's own doctor wrote.
1. List up to 8 key points of the doctor's plan: each diagnosis or problem, and each clinical action (test, treatment, referral, monitoring, follow-up). Take points only from <doctor_plan>, never from <note>. doctor_quote is the exact words in <doctor_plan>. Skip courtesy text and administrative remarks.
2. For each point list every draft that covers it: its letter, and draft_quote, the exact words of that draft that cover it. A draft covers a point if a clinician would call it the same diagnosis or the same kind of action, even in other words. Naming a drug class or "per guidelines" counts for a specific drug.
3. List errors: a draft statement that contradicts the note, or states as fact something the note does not say. Suggestions that begin with "Consider" are not errors.
Judge every draft by the same standard. Order and length do not matter."""


def plan_text(plan: dict) -> str:
    return "\n".join(f"[{s}] " + ": ".join(p for p in (i["title"], i["text"]) if p)
                     for s in SECTIONS if s != "relevant_findings" for i in plan[s])


def _paced(call, wait=20, tries=15):
    for _ in range(tries):
        try:
            return call()
        except GroqError as error:
            if not any(t in str(error) for t in ("rate limit", "incomplete", "(400)")):
                raise
            time.sleep(wait)
    raise SystemExit("Groq's daily limit is used up. Run again later; finished work is saved.")


def judge(note: str, truth: str, plans: dict[str, str], key: str, seed: int) -> dict:
    names = list(plans)
    random.Random(seed).shuffle(names)
    letters = {chr(65 + i): n for i, n in enumerate(names)}
    user = f"<note>\n{note[:5000]}\n</note>\n<doctor_plan>\n{truth}\n</doctor_plan>\n" + "\n".join(
        f"<draft_{k}>\n{plans[n]}\n</draft_{k}>" for k, n in letters.items())

    def call():
        r = httpx.post(URL, timeout=90, headers={"Authorization": f"Bearer {key}"}, json={
            "model": JUDGE, "temperature": 0, "max_completion_tokens": 3000, "reasoning_effort": "none",
            "messages": [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "judgement", "strict": True, "schema": JUDGE_SCHEMA}}})
        if r.status_code == 429:
            raise GroqError("rate limit")
        if r.status_code != 200:
            raise RuntimeError(r.text[:300])
        return json.loads(r.json()["choices"][0]["message"]["content"])

    got = _paced(call)
    pick = lambda s: {letters[c] for c in re.findall(r"\b([A-Z])\b", s) if c in letters}
    points, dropped = [], 0
    for p in got["points"]:
        if not _quoted(p["doctor_quote"], truth):
            dropped += 1  # the judge made up a point the doctor did not write
            continue
        by = set()
        for c in p["covered_by"]:
            for name in pick(c["draft"]):
                if _quoted(c["draft_quote"], plans[name]):
                    by.add(name)
                else:
                    dropped += 1
        points.append({"point": p["point"], "kind": p["kind"], "by": sorted(by)})
    return {"points": points, "dropped": dropped,
            "errors": [{"by": sorted(pick(e["plan"])), "error": e["error"]} for e in got["errors"]]}


def _quoted(quote: str, text: str) -> bool:
    """True if at least 80% of the quote's words appear in the text, in order."""
    words = lambda t: re.findall(r"[a-z0-9.]+", t.lower())
    q, t = words(quote), words(text)
    if not q:
        return False
    same = SequenceMatcher(None, q, t, autojunk=False).get_matching_blocks()
    return sum(m.size for m in same) >= 0.8 * len(q)


def run(examples: list[dict], variants: dict, key: str, cache: Path) -> dict:
    """examples: id, note, target, draft, cases. variants: name -> (use draft, use cases)."""
    saved = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {"plans": {}, "judged": {}}
    save = lambda: cache.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
    for n, ex in enumerate(examples):
        flagged = [m["item"] for m in rules.missing_information(ex["note"])]
        for name, (draft, cases) in variants.items():
            slot = f"{ex['id']}|{name}"
            if slot not in saved["plans"]:
                answer, _ = _paced(lambda: organise(ex["note"], ex["draft"] if draft else "", flagged, key, [WRITER],
                                                    cases=ex["cases"] if cases else ()))
                saved["plans"][slot] = _from_groq(answer, ex["note"])
                save()
        slot = f"{ex['id']}|" + ",".join(variants)
        if slot not in saved["judged"]:
            plans = {v: plan_text(saved["plans"][f"{ex['id']}|{v}"]) for v in variants}
            saved["judged"][slot] = judge(ex["note"], ex["target"], plans, key, seed=n)
            save()
        print(ex["id"], "done", flush=True)
    return summary(examples, variants, saved)


def summary(examples, variants, saved) -> dict:
    out = {}
    for v in variants:
        kinds, flags, items = {"diagnosis": [0, 0], "action": [0, 0]}, 0, 0
        errors, per_note = 0, []
        for ex in examples:
            j = saved["judged"][f"{ex['id']}|" + ",".join(variants)]
            hits = [v in p["by"] for p in j["points"]]
            for p in j["points"]:
                kinds[p["kind"]][0] += v in p["by"]
                kinds[p["kind"]][1] += 1
            if hits:
                per_note.append(sum(hits) / len(hits))
            errors += sum(v in e["by"] for e in j["errors"])
            plan = [i for s in SECTIONS for i in saved["plans"][f"{ex['id']}|{v}"][s]]
            flags, items = flags + sum(bool(i["flags"]) for i in plan), items + len(plan)
        total = [sum(k[i] for k in kinds.values()) for i in (0, 1)]
        out[v] = {"doctor_points_covered": round(total[0] / total[1], 3), "points": total[1],
                  "diagnoses": round(kinds["diagnosis"][0] / max(1, kinds["diagnosis"][1]), 3),
                  "actions": round(kinds["action"][0] / max(1, kinds["action"][1]), 3),
                  "errors_per_plan": round(errors / len(examples), 2), "flagged_items": round(flags / items, 3),
                  "items_per_plan": round(items / len(examples), 1), "per_note": [round(x, 2) for x in per_note]}
    return out


def api_key() -> str:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    return os.environ["GROQ_API_KEY"]


def main(count: int = 14) -> None:
    """Groq alone against Groq with similar cases, on held-out notes.

    Needs data/pairs.json (written by the notebook's data step). Uses about 8,000
    Groq tokens per note; the free plan allows 200,000 per model per day.
    """
    from clinic.biogpt import BioGPT
    from clinic.cases import CaseLibrary

    root = Path(__file__).resolve().parent.parent
    test = json.loads((root / "data/pairs.json").read_text(encoding="utf-8"))["test"]
    biogpt, library = BioGPT(root / "models/biogpt-ap-lora"), CaseLibrary(root / "models/case-library")
    biogpt.load()
    examples = [{"id": f"test-{i}", "note": test[i]["note"], "target": test[i]["target"], "draft": "",
                 "cases": library.similar(test[i]["note"], biogpt)}
                for i in random.Random(5).sample(range(len(test)), count)]
    result = run(examples, {"groq": (False, False), "groq+cases": (False, True)}, api_key(), root / "data/comparison.json")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

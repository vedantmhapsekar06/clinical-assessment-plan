import hashlib
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from clinic.biogpt import fetch
from clinic.groq_client import GroqError, organise
from clinic.pipeline import item
from clinic.server import create_app
from clinic.store import Store

FIELDS = {"label": "A", "notes": "58-year-old man, two days of chest tightness. BP 162/94. Seen by Dr. Mehta.", "labs": "Potassium 6.2. HbA1c 8.9%."}
ANSWER = {
    "clinical_assessment": [{"text": "58-year-old man with chest tightness.", "evidence": ["two days of chest tightness"]}],
    "relevant_findings": [{"text": "BP 162/94", "evidence": ["BP 162/94"], "kind": "vital"},
                          {"text": "Troponin 40", "evidence": ["Troponin 40"], "kind": "lab"}],
    "problems": [{"title": "Possible angina", "summary": "Chest tightness.", "evidence": ["chest tightness"], "certainty": "possible"}],
    "follow_up": [{"text": "Consider an ECG.", "evidence": []}],
    "missing_information": [{"item": "ECG findings", "why": "dup"}, {"item": "Diet history", "why": "Risk."}],
    "rejected_from_draft": [{"text": "Troponin raised", "reason": "Not in the note."}],
}


class Model:
    def __init__(self, state="ready", text="Assessment: Likely angina. Problems: 1) Angina. Stable. Follow-up: Return in 2 weeks."):
        self.state, self.detail, self.text = state, "No trained adapter found.", text

    def draft(self, note):
        return self.text


class Library:
    cases = [{}]

    def similar(self, note, biogpt):
        return [{"note": "Another man with angina", "plan": "Stress test."}]


def client(tmp_path, model=None, key="k", ask=None):
    return TestClient(create_app(Store(tmp_path / "t.db"), model or Model(), key, ask or (lambda *a, **k: (ANSWER, "m")), Library()))


def test_generate_checks_the_answer(tmp_path):
    seen = {}

    def ask(note, draft, flagged, key, models, cases):
        seen.update(note=note, draft=draft, flagged=flagged, cases=cases)
        return ANSWER, "m"

    case = client(tmp_path, ask=ask).post("/api/cases", json=FIELDS).json()
    plan, findings = case["plan"], case["plan"]["relevant_findings"]
    assert "Mehta" not in seen["note"] and seen["draft"] == "" and seen["cases"][0]["plan"] == "Stress test." and "ECG" in seen["flagged"]
    assert findings[0]["flags"] == []
    assert "A quoted source is not in the note" in findings[1]["flags"]
    # Values the model left out are added from the fixed checks, and only those.
    assert [f["text"] for f in findings if f["source"] == "rule"] == [
        "Potassium 6.2 mmol/L is above the typical adult range", "HbA1c 8.9% is above the typical adult range"]
    assert case["meta"]["critical"] == ["Potassium 6.2 mmol/L is above the typical adult range"]
    names = [m["item"] for m in plan["missing"]]
    assert "ECG" in names and "ECG findings" not in names and "Diet history" in names


def test_a_looping_answer_is_cut_down(tmp_path):
    loop = {**ANSWER, "follow_up": [{"text": f"Consider test {n % 40}.", "evidence": []} for n in range(284)]}
    plan = client(tmp_path, ask=lambda *a, **k: (loop, "m")).post("/api/cases", json=FIELDS).json()["plan"]
    texts = [i["text"] for i in plan["follow_up"]]
    assert len(texts) == len(set(texts)) == 12


def test_oxygen_target_in_copd_is_flagged():
    text = "Consider supplemental oxygen to maintain SpO₂ ≥ 92%."
    flag = "COPD: the usual oxygen target is 88 to 92%"
    assert flag in item(text, [], "History of COPD. SpO2 92% now.", "groq", suggestion=True)["flags"]
    assert flag not in item(text, [], "Pneumonia. No COPD. SpO2 92% now.", "groq", suggestion=True)["flags"]


def test_works_with_only_one_model(tmp_path):
    def broken(*a, **k):
        raise GroqError("Groq's rate limit was reached.")

    only_bio = client(tmp_path, ask=broken).post("/api/cases", json=FIELDS).json()
    assert only_bio["plan"]["problems"][0]["title"] == "Angina"
    assert only_bio["plan"]["problems"][0]["flags"] == ["No supporting text from the note"]
    assert any("rate limit" in n for n in only_bio["meta"]["notices"])
    only_groq = client(tmp_path, model=Model("off")).post("/api/cases", json=FIELDS).json()
    assert "shared words only" in only_groq["meta"]["notices"][0] and only_groq["meta"]["models"] == ["Groq m"]
    neither = client(tmp_path, model=Model("off"), key="").post("/api/cases", json=FIELDS)
    assert neither.status_code == 503 and "GROQ_API_KEY" in neither.json()["detail"]


def test_review_sign_and_reopen(tmp_path):
    c = client(tmp_path)
    case = c.post("/api/cases", json=FIELDS).json()
    url, plan = f"/api/cases/{case['id']}", case["plan"]
    assert "NOT YET REVIEWED" in c.get(url + "/text").text
    body = {"revision": 1, "plan": plan, "name": "Dr Test"}
    assert c.post(url + "/sign", json=body).status_code == 422
    plan["problems"][0]["text"] = "Edited by doctor"
    for key in ("clinical_assessment", "relevant_findings", "problems", "follow_up"):
        for i in plan[key]:
            i["state"] = "accepted"
    assert c.put(url, json={"revision": 1, "plan": plan}).json()["revision"] == 2
    assert c.put(url, json={"revision": 1, "plan": plan}).status_code == 409   # stale window
    signed = c.post(url + "/sign", json={**body, "revision": 2}).json()
    assert signed["status"] == "signed"
    text = c.get(url + "/text").text
    assert "signed by Dr Test" in text and "Edited by doctor" in text
    assert c.put(url, json={"revision": 3, "plan": plan}).status_code == 409   # locked
    again = c.post(url + "/reopen", json={"revision": 3}).json()
    assert again["status"] == "draft" and again["signed_by"] == ""
    assert [h["action"] for h in again["history"]] == ["generated", "edited", "signed", "reopened"]
    assert c.delete(url).status_code == 204 and c.get(url).status_code == 404


def test_rejects_short_input_and_foreign_hosts(tmp_path):
    c = client(tmp_path)
    assert c.post("/api/cases", json={"notes": "cough"}).status_code == 422
    assert c.get("/api/cases", headers={"host": "evil.example"}).status_code == 400


def test_check_while_typing_saves_nothing(tmp_path):
    c = client(tmp_path, model=Model("off"), key="")
    got = c.post("/api/check", json=FIELDS).json()
    assert "ECG" in [m["item"] for m in got["missing"]] and got["abnormal"][0]["name"]
    assert c.get("/api/cases").json() == []


def test_download_resumes_and_is_verified(tmp_path):
    data, cut = bytes(range(256)) * 4, set()

    def handle(request):
        start, end = map(int, request.headers["range"][6:].split("-"))
        body = data[start:end + 1]

        def broken():
            yield body[:50]
            raise httpx.ReadError("connection lost")

        first = len(body) > 100 and start not in cut
        cut.add(start)
        return httpx.Response(206, headers={"content-range": f"bytes {start}-{end}/{len(data)}"},
                              content=broken() if first else body)

    def get(name, sha):
        http = httpx.Client(transport=httpx.MockTransport(handle))
        fetch("http://x/w", tmp_path / name, sha, lambda d, t: seen.append((d, t)), http, lambda s: None, pieces=3)

    seen = []
    get("w.bin", hashlib.sha256(data).hexdigest())
    assert (tmp_path / "w.bin").read_bytes() == data and max(seen) == (1024, 1024) and len(cut) > 4
    with pytest.raises(RuntimeError, match="damaged"):
        get("b.bin", "00")
    assert [f.name for f in tmp_path.iterdir()] == ["w.bin"]


def groq(*replies):
    sent, left = [], list(replies)

    def handle(request):
        sent.append(json.loads(request.content))
        code, content, headers = left.pop(0)
        body = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
        return httpx.Response(code, json=body, headers=headers)

    return httpx.Client(transport=httpx.MockTransport(handle)), sent


def test_groq_switches_model_when_limited():
    http, sent = groq((429, "", {"retry-after": "600"}), (200, json.dumps(ANSWER), {}))
    answer, model = organise("note", "", [], "k", ["a", "b"], client=http, sleep=lambda s: None)
    assert answer == ANSWER and model == "b" and sent[0]["response_format"]["json_schema"]["strict"]
    assert "<draft>" not in sent[0]["messages"][1]["content"]


def test_answer_that_misses_the_schema_is_rescued():
    bad = {**ANSWER, "relevant_findings": [{"text": "Stent in 2000", "evidence": [], "kind": "surgery"}]}
    reply = {"error": {"code": "json_validate_failed", "failed_generation": json.dumps(bad)}}
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400, json=reply)))
    answer, _ = organise("n", "", [], "k", ["a"], client=http)
    assert answer["relevant_findings"][0]["kind"] == "other" and answer["problems"] == ANSWER["problems"]


def test_groq_errors_are_plain():
    http, _ = groq((401, "", {}))
    with pytest.raises(GroqError, match="API key"):
        organise("n", "", [], "bad", ["a"], client=http)
    http, _ = groq((200, "{cut", {}), (200, "{cut", {}))
    with pytest.raises(GroqError, match="incomplete"):
        organise("n", "", [], "k", ["a"], client=http)

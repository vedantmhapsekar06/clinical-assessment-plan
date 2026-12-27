"""Web server. Run: python -m uvicorn clinic.server:app --port 8090"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import pipeline, rules
from .biogpt import BioGPT
from .cases import CaseLibrary
from .store import Conflict, Store

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


class Input(BaseModel):
    label: str = Field("", max_length=80)
    notes: str = Field("", max_length=12000)
    symptoms: str = Field("", max_length=4000)
    diagnosis: str = Field("", max_length=4000)
    labs: str = Field("", max_length=6000)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evidence(Strict):
    quote: str
    found: bool


class Item(Strict):
    id: str
    title: str = ""
    text: str = ""
    tag: str = ""
    evidence: list[Evidence] = []
    flags: list[str] = []
    source: Literal["groq", "biogpt", "rule", "doctor"]
    state: Literal["pending", "accepted", "edited"]


class Missing(Strict):
    id: str
    item: str
    why: str = ""
    about: str = ""
    source: Literal["rule", "groq"]
    resolved: bool = False
    response: str = ""


class Plan(Strict):
    clinical_assessment: list[Item]
    relevant_findings: list[Item]
    problems: list[Item]
    follow_up: list[Item]
    missing: list[Missing]


class Save(BaseModel):
    revision: int
    plan: Plan


class Sign(Save):
    name: str = Field(min_length=2, max_length=80)


class Reopen(BaseModel):
    revision: int


def create_app(store: Store | None = None, biogpt=None, groq_key: str | None = None, ask=pipeline.organise,
               library=None) -> FastAPI:
    store = store or Store(Path(os.getenv("CLINIC_DB", ROOT / "data" / "cases.db")))
    biogpt = biogpt or BioGPT(Path(os.getenv("BIOGPT_ADAPTER", ROOT / "models" / "biogpt-ap-lora")))
    library = library if library is not None else CaseLibrary(ROOT / "models" / "case-library")
    key = os.getenv("GROQ_API_KEY", "").strip() if groq_key is None else groq_key
    models = [m.strip() for m in os.getenv("GROQ_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b").split(",") if m.strip()]

    @asynccontextmanager
    async def lifespan(_):
        if hasattr(biogpt, "load_in_background"):
            biogpt.load_in_background()
        yield

    app = FastAPI(title="Assessment & Plan", lifespan=lifespan)
    # Patient data is served without a login, so only this computer may ask for it.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    def find(cid):
        if not (case := store.get(cid)):
            raise HTTPException(404, "This case no longer exists.")
        return case

    def save(*args, **kwargs):
        try:
            return store.update(*args, **kwargs)
        except Conflict:
            raise HTTPException(409, "This case was changed in another window. Reload it to see the latest version.")

    @app.get("/api/status")
    def status():
        scores = biogpt.adapter / "metrics.json" if hasattr(biogpt, "adapter") else None
        return {"biogpt": {"state": biogpt.state, "detail": biogpt.detail,
                           "percent": getattr(biogpt, "percent", None)}, "groq": bool(key), "cases": len(library.cases),
                "scores": json.loads(scores.read_text())["results"] if scores and scores.exists() else None}

    @app.get("/api/examples")
    def examples():
        return json.loads((ROOT / "examples" / "patients.json").read_text(encoding="utf-8"))

    @app.post("/api/check")
    def precheck(body: Input):
        """Fixed checks only. Runs while the doctor types; nothing is saved or sent anywhere."""
        note = pipeline.compose(body.model_dump(exclude={"label"}))
        return {"missing": rules.missing_information(note), "abnormal": rules.abnormal_values(note)}

    @app.post("/api/cases")
    def generate(body: Input):
        fields = body.model_dump(exclude={"label"})
        if len(pipeline.compose(fields)) < 60:
            raise HTTPException(422, "Add more detail. A line or two about the patient is the minimum.")
        try:
            made = pipeline.generate(fields, biogpt, key, models, ask, library)
        except pipeline.NothingAvailable as error:
            raise HTTPException(503, str(error))
        return store.create(body.label.strip() or "Untitled case", fields, made["plan"], made["meta"])

    @app.get("/api/cases")
    def cases():
        return store.all()

    @app.get("/api/cases/{cid}")
    def case(cid: str):
        return find(cid)

    @app.put("/api/cases/{cid}")
    def edit(cid: str, body: Save):
        if find(cid)["status"] == "signed":
            raise HTTPException(409, "This case is signed. Reopen it to make changes.")
        return save(cid, body.revision, body.plan.model_dump())

    @app.post("/api/cases/{cid}/sign")
    def sign(cid: str, body: Sign):
        if find(cid)["status"] == "signed":
            raise HTTPException(409, "This case is already signed.")
        plan = body.plan.model_dump()
        waiting = sum(i["state"] == "pending" for s in pipeline.SECTIONS for i in plan[s])
        if waiting:
            raise HTTPException(422, f"{waiting} item{'s' if waiting > 1 else ''} still need review before signing.")
        if not any(plan[s] for s in pipeline.SECTIONS):
            raise HTTPException(422, "The plan is empty.")
        return save(cid, body.revision, plan, status="signed", action="signed", by=body.name.strip())

    @app.post("/api/cases/{cid}/reopen")
    def reopen(cid: str, body: Reopen):
        return save(cid, body.revision, find(cid)["plan"], action="reopened")

    @app.delete("/api/cases/{cid}", status_code=204)
    def delete(cid: str):
        find(cid)
        store.delete(cid)

    @app.get("/api/cases/{cid}/text", response_class=PlainTextResponse)
    def text(cid: str):
        return pipeline.as_text(find(cid))

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
    return app


app = create_app()

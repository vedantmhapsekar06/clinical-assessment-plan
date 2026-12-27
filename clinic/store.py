"""Cases in a local SQLite file. Every saved version is kept."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class Conflict(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._open()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS cases (
                    id TEXT PRIMARY KEY, label TEXT, created TEXT, updated TEXT, status TEXT, revision INTEGER,
                    input TEXT, plan TEXT, meta TEXT, signed_by TEXT, signed_at TEXT);
                CREATE TABLE IF NOT EXISTS versions (
                    case_id TEXT, revision INTEGER, at TEXT, action TEXT, by TEXT, plan TEXT);
            """)

    def _open(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def create(self, label: str, fields: dict, plan: dict, meta: dict) -> dict:
        cid, now, body = uuid4().hex[:12], _now(), json.dumps(plan)
        with closing(self._open()) as db, db:
            db.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (cid, label, now, now, "draft", 1, json.dumps(fields), body, json.dumps(meta), "", ""))
            db.execute("INSERT INTO versions VALUES (?,?,?,?,?,?)", (cid, 1, now, "generated", "", body))
        return self.get(cid)

    def get(self, cid: str) -> dict | None:
        with closing(self._open()) as db:
            row = db.execute("SELECT * FROM cases WHERE id=?", (cid,)).fetchone()
            if not row:
                return None
            log = db.execute("SELECT revision, at, action, by FROM versions WHERE case_id=? ORDER BY revision",
                             (cid,)).fetchall()
        case = dict(row)
        for key in ("input", "plan", "meta"):
            case[key] = json.loads(case[key])
        return {**case, "history": [dict(v) for v in log]}

    def all(self) -> list[dict]:
        with closing(self._open()) as db:
            return [dict(r) for r in db.execute(
                "SELECT id, label, created, updated, status, signed_by FROM cases ORDER BY updated DESC, rowid DESC")]

    def update(self, cid: str, revision: int, plan: dict, status="draft", action="edited", by="") -> dict:
        """Save only if nobody else saved since `revision` was read."""
        now, body = _now(), json.dumps(plan)
        signed = (by, now) if status == "signed" else ("", "")
        with closing(self._open()) as db, db:
            done = db.execute(
                "UPDATE cases SET plan=?, status=?, updated=?, revision=revision+1, signed_by=?, signed_at=? "
                "WHERE id=? AND revision=?", (body, status, now, *signed, cid, revision))
            if done.rowcount == 0:
                raise Conflict
            db.execute("INSERT INTO versions VALUES (?,?,?,?,?,?)", (cid, revision + 1, now, action, by, body))
        return self.get(cid)

    def delete(self, cid: str) -> bool:
        with closing(self._open()) as db, db:
            db.execute("DELETE FROM versions WHERE case_id=?", (cid,))
            return db.execute("DELETE FROM cases WHERE id=?", (cid,)).rowcount > 0

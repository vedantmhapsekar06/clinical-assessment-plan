"""Find past cases like this one, with the plan their doctor wrote.

Three signals are combined: words shared with the past note, words shared with
its plan (both BM25, ignoring words most notes contain), and how close the notes are in
the trained BioGPT's own representation. Without BioGPT, words alone are used.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

LAYER = 20            # BioGPT layer whose averaged states match cases best on the validation notes
BIOGPT_WEIGHT = 0.5   # relative to each word score; this and COMMON were chosen on validation notes
COMMON = 2.0          # words with a lower rarity score are clinic template wording
_STOP = set("the and with was his her has had for that this are not from have will patient she him were which who been "
            "all but into there also any than then".split())


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOP]


def _scaled(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    spread = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)) or 1.0
    return [(v - mean) / spread for v in values]


def shorten(text: str, limit: int) -> str:
    """Cut the middle of a long text: the start holds the complaint, the end the results."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half].rsplit(" ", 1)[0] + " [...] " + text[-half:].split(" ", 1)[-1]


class CaseLibrary:
    def __init__(self, folder: Path):
        path = folder / "cases.json"
        self.cases = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        self._vectors_path = folder / "vectors.pt"
        self._vectors = None
        self._notes = [Counter(words(c["note"])) for c in self.cases]
        self._plans = [Counter(words(c["target"])) for c in self.cases]
        seen = Counter(w for c in self._notes for w in c)
        self._idf = {w: math.log(1 + (len(self.cases) - n + 0.5) / (n + 0.5)) for w, n in seen.items()}

    def _word_scores(self, note: str, texts: list[Counter]) -> list[float]:
        query = [w for w in set(words(note)) if self._idf.get(w, 0) > COMMON]
        sizes = [sum(c.values()) for c in texts]
        mean = sum(sizes) / len(sizes)
        return [sum(self._idf[w] * c[w] * 2.2 / (c[w] + 1.2 * (0.25 + 0.75 * size / mean)) for w in query if w in c)
                for c, size in zip(texts, sizes)]

    def _biogpt_scores(self, vector) -> list[float]:
        import torch

        if self._vectors is None:
            self._vectors = torch.load(self._vectors_path)
        v = self._vectors
        query = torch.nn.functional.normalize((vector.float().cpu() - v["mean"]) / v["std"], dim=0)
        return (v["vectors"] @ query).tolist()

    def similar(self, note: str, biogpt=None, k: int = 3) -> list[dict]:
        """The k closest cases. Uses BioGPT when it is loaded and its vectors exist."""
        if not self.cases:
            return []
        scores = [a + b for a, b in zip(_scaled(self._word_scores(note, self._notes)), _scaled(self._word_scores(note, self._plans)))]
        if biogpt is not None and biogpt.state == "ready" and self._vectors_path.exists():
            scores = [a + BIOGPT_WEIGHT * b for a, b in zip(scores, _scaled(self._biogpt_scores(biogpt.embed(note, LAYER))))]
        best = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [{"note": shorten(self.cases[i]["note"], 700), "plan": shorten(self.cases[i]["target"], 700)} for i in best]

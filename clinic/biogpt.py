"""Load BioGPT with the trained LoRA adapter and draft a plan locally."""
import hashlib
import importlib.util
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from .textprep import MAX_TARGET, encode_prompt

BASE = "microsoft/biogpt"
REVISION = "eb0d815e95434dc9e3b78f464e52b899bee7d923"
WEIGHTS = "pytorch_model.bin"
WEIGHTS_SHA256 = "11b9d608003652a84595aecee376d5c09156779228639b0ecb147cafb43cd409"


def fetch(url: str, target: Path, sha256: str = "", progress=lambda done, total: None,
          client: httpx.Client | None = None, sleep=time.sleep, tries: int = 30, pieces: int = 8) -> None:
    """Download a file over several connections, continuing where an earlier attempt stopped."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    client = client or httpx.Client(timeout=30, follow_redirects=True)

    def attempt(action):
        """Repeat `action` until it finishes. Only attempts that gained nothing count as failures."""
        failures = 0
        while True:
            try:
                return action()
            except _Interrupted as cut:
                failures = 0 if cut.moved else failures + 1
            except httpx.HTTPError:
                failures += 1
            if failures >= tries:
                raise RuntimeError("the download kept failing. Check the internet connection and restart the app; "
                                   "it will continue from here.")
            sleep(min(30, 2 * failures))

    def find_size():
        r = client.get(url, headers={"Accept-Encoding": "identity", "Range": "bytes=0-0"})
        r.raise_for_status()
        return int(r.headers["content-range"].rpartition("/")[2])

    size = attempt(find_size)
    step = -(-size // pieces)
    spans = [(start, min(start + step, size)) for start in range(0, size, step)]
    # The size of a piece is in its name, so pieces from a different split are never mixed.
    parts = [target.with_name(f"{target.name}.{start}-{end}.part") for start, end in spans]
    done = [p.stat().st_size if p.exists() else 0 for p in parts]

    def piece(n):
        start, end = spans[n]

        def action():
            before = done[n]
            if start + done[n] >= end:
                return
            try:
                with client.stream("GET", url, headers={"Accept-Encoding": "identity",
                                                        "Range": f"bytes={start + done[n]}-{end - 1}"}) as r:
                    r.raise_for_status()
                    if r.status_code != 206:
                        raise RuntimeError("the server does not support resuming.")
                    with parts[n].open("ab") as f:
                        for block in r.iter_bytes():
                            f.write(block)
                            done[n] += len(block)
                            progress(sum(done), size)
                if start + done[n] < end:
                    raise httpx.ReadError("connection closed early")
            except httpx.HTTPError as error:
                raise _Interrupted(done[n] > before) from error

        attempt(action)

    with ThreadPoolExecutor(pieces) as pool:
        list(pool.map(piece, range(len(spans))))

    digest, whole = hashlib.sha256(), target.with_name(target.name + ".whole")
    with whole.open("wb") as out:
        for p in parts:
            with p.open("rb") as f:
                while block := f.read(1 << 22):
                    digest.update(block)
                    out.write(block)
    for p in parts:
        p.unlink()
    if sha256 and digest.hexdigest() != sha256:
        whole.unlink()
        raise RuntimeError("the downloaded file was damaged and has been removed. Restart the app to try again.")
    whole.replace(target)


class _Interrupted(Exception):
    def __init__(self, moved: bool):
        self.moved = moved


class BioGPT:
    def __init__(self, adapter: Path):
        self.adapter = adapter
        self.state, self.detail, self.percent = "off", "", None
        self._lock = threading.Lock()
        self._model = self._tokenizer = None
        packages = ("torch", "transformers", "peft", "sacremoses")
        if not (adapter / "adapter_config.json").exists():
            self.detail = "No trained adapter found. Run the Colab notebook and unzip its result into models/."
        elif absent := [p for p in packages if importlib.util.find_spec(p) is None]:
            self.detail = f"Missing packages: {', '.join(absent)}. Run: pip install -r requirements-model.txt"
        else:
            self.state, self.detail = "loading", "BioGPT is loading."

    def _base(self) -> str:
        """Folder with the base model, downloading it on first use."""
        from huggingface_hub import try_to_load_from_cache

        if isinstance(cached := try_to_load_from_cache(BASE, WEIGHTS, revision=REVISION), str):
            return str(Path(cached).parent)
        folder = self.adapter.parent / "biogpt-base"

        def progress(done, total):
            if total:
                self.percent = int(100 * done / total)
                self.detail = f"Downloading the base model, once only: {done >> 20:,} of {total >> 20:,} MB."

        for name in ("config.json", "vocab.json", "merges.txt"):
            fetch(f"https://huggingface.co/{BASE}/resolve/{REVISION}/{name}", folder / name)
        self.state = "downloading"
        fetch(f"https://huggingface.co/{BASE}/resolve/{REVISION}/{WEIGHTS}", folder / WEIGHTS, WEIGHTS_SHA256, progress)
        self.state, self.detail, self.percent = "loading", "Loading BioGPT into memory.", None
        return str(folder)

    def load(self) -> None:
        if self.state != "loading":
            return
        try:
            base = self._base()  # before the slow imports, so progress shows at once
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(base)
            model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base).float(), str(self.adapter))
            model = model.merge_and_unload().eval()
            if torch.cuda.is_available():
                model = model.half().cuda()
            self._tokenizer, self._model = tokenizer, model
            self.state, self.detail = "ready", f"Running on {'GPU' if torch.cuda.is_available() else 'CPU'}."
        except Exception as error:  # the app still works without it; show why
            self.percent = None
            self.state, self.detail = "error", f"BioGPT failed to load: {error}"

    def load_in_background(self) -> None:
        threading.Thread(target=self.load, daemon=True).start()

    def draft(self, note: str) -> str:
        """Same prompt and greedy decoding as the notebook's test scores."""
        import torch

        with self._lock, torch.no_grad():
            tok, model = self._tokenizer, self._model
            ids = torch.tensor([encode_prompt(tok, note)], device=model.device)
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_TARGET,
                                 num_beams=1, do_sample=False, no_repeat_ngram_size=5,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def embed(self, note: str, layer: int):
        """Average state of one layer over the note: BioGPT's own summary of the patient."""
        import torch

        with self._lock, torch.no_grad():
            ids = torch.tensor([encode_prompt(self._tokenizer, note)], device=self._model.device)
            states = self._model.biogpt(input_ids=ids, output_hidden_states=True).hidden_states
            return states[layer][0].float().mean(0).cpu()

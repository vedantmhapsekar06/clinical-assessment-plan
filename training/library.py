"""Save the training cases, and BioGPT's vector for each note, for the app to search."""
import json
import os

import torch

from textprep import encode_prompt

LAYER = 20  # must match clinic/cases.py


def pack(vectors: torch.Tensor) -> dict:
    mean, std = vectors.mean(0), vectors.std(0) + 1e-6
    return {"vectors": torch.nn.functional.normalize((vectors - mean) / std, dim=1), "mean": mean, "std": std}


def write(cases: list[dict], vectors: torch.Tensor, folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    keep = [{k: c[k] for k in ("note", "target", "source")} for c in cases]
    with open(os.path.join(folder, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(keep, f, ensure_ascii=False)
    torch.save(pack(vectors), os.path.join(folder, "vectors.pt"))


@torch.no_grad()
def save_library(model, tokenizer, cases: list[dict], folder: str) -> None:
    """`cases` must be the training split only, or the test scores become meaningless."""
    model.eval()
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    device, out = next(model.parameters()).device, []
    for c in cases:
        ids = torch.tensor([encode_prompt(tokenizer, c["note"])], device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            states = inner.biogpt(input_ids=ids, output_hidden_states=True).hidden_states
        out.append(states[LAYER][0].float().mean(0).cpu())
    write(cases, torch.stack(out), folder)

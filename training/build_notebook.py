"""Build the Colab notebook from the source files, so the two never drift.

Run:  python training/build_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "training" / "train_biogpt_lora_colab.ipynb"
FILES = [ROOT / "clinic/textprep.py", *(ROOT / "training" / f for f in ("prepare.py", "metrics.py", "train.py", "library.py"))]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def build() -> dict:
    cells = [
        md("""
# BioGPT + LoRA: clinical note → Assessment & Plan

**Before running:** Runtime → Change runtime type → **T4 GPU**. Then Runtime → Run all.

At the end the browser downloads `biogpt-models.zip`. Unzip it into the project's `models/` folder so that
`models/biogpt-ap-lora/adapter_config.json` and `models/case-library/cases.json` exist, and restart the app.

Data: MTSamples and ACI-Bench (public, no real patient identities). Do not upload real patient notes here.
"""),
        code("""
!pip install -q peft sacremoses
import torch
assert torch.cuda.is_available(), "Choose Runtime > Change runtime type > T4 GPU, then run again."
print(torch.__version__, torch.cuda.get_device_name(0))
"""),
        md("## Project code\nThese cells write the same files the app uses."),
    ]
    cells += [code(f"%%writefile {f.name}\n{f.read_text(encoding='utf-8')}") for f in FILES]
    cells += [
        md("## Data\nEverything from the doctor's assessment onward is cut from the input. Near-copies of a note stay on one side of the split."),
        code("""
import collections, json, random
import pandas as pd
from huggingface_hub import hf_hub_download
from prepare import build_dataset

mt = pd.read_csv(hf_hub_download("harishnair04/mtsamples", "mtsamples.csv", repo_type="dataset"))
aci = []
for part in ("virtassist", "aci", "virtscribe"):
    for split in ("train", "valid", "test1", "test2", "test3"):
        frame = pd.read_parquet(hf_hub_download("mkieffer/ACI-Bench", f"{part}/{split}.parquet", repo_type="dataset"))
        aci += [(note, split) for note in frame["note"]]

data = build_dataset(list(zip(mt["transcription"], mt["medical_specialty"])), aci)
for name, rows in data.items():
    print(name, len(rows), dict(collections.Counter(r["source"] for r in rows)))
example = random.Random(1).choice(data["train"])
print("\\nNOTE  ...", example["note"][-400:], "\\n\\nPLAN ", example["target"][:600])
"""),
        md("## Untrained BioGPT, for comparison"),
        code("""
from transformers import AutoModelForCausalLM, AutoTokenizer
from metrics import score
from train import LORA, fit, generate

BASE = "microsoft/biogpt"
tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE).float().cuda()
test_notes = [r["note"] for r in data["test"]]
results = {"base_biogpt": score(generate(model, tokenizer, test_notes, batch_size=8), data["test"])}
results["base_biogpt"]
"""),
        md("## Train\nThe epoch with the lowest validation loss is kept. If you run out of GPU memory, set `batch_size=2, accumulate=4`."),
        code("""
from peft import LoraConfig, PeftModel, get_peft_model

OUT = "biogpt-ap-lora"
model = get_peft_model(model, LoraConfig(**LORA))
model.print_trainable_parameters()
history = fit(model, tokenizer, data["train"], data["valid"], OUT)
"""),
        md("## Score on held-out notes\nThe test notes were not used for training or for choosing the epoch."),
        code("""
del model; torch.cuda.empty_cache()
model = AutoModelForCausalLM.from_pretrained(BASE).float()
model = PeftModel.from_pretrained(model, OUT).cuda()
predictions = generate(model, tokenizer, test_notes)
results["biogpt_lora"] = score(predictions, data["test"])
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump({"results": results, "sizes": {k: len(v) for k, v in data.items()}, "history": history}, f, indent=1)
print(pd.DataFrame(results).T.to_string())
for i in random.Random(2).sample(range(len(predictions)), 3):
    print("\\n" + "=" * 90, "\\nDOCTOR:", data["test"][i]["target"][:700], "\\n\\nMODEL: ", predictions[i][:700])
"""),
        md("## Case library\nBioGPT encodes each **training** note, so the app can find similar patients and show Groq how their doctors planned."),
        code("""
from library import save_library
save_library(model, tokenizer, data["train"], "case-library")
"""),
        md("## Download"),
        code("""
import shutil
from google.colab import files
for folder in (OUT, "case-library"):
    shutil.copytree(folder, f"export/{folder}", dirs_exist_ok=True)
shutil.make_archive("biogpt-models", "zip", "export")
files.download("biogpt-models.zip")
"""),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", OUT)

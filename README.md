# Assessment & Plan drafting

Turns a clinical note, symptoms, diagnosis and lab findings into a draft Assessment & Plan that a doctor reviews, edits and signs.

> Student/portfolio project, not a medical device. Do not use it for real patient care.

![Review page: each problem is shown with the quotes that support it, next to the original note](docs/review-page.jpg)

*A made-up patient. Selecting a quote highlights it in the note.*

## How it works

1. **Identifiers are removed** from the text by pattern. This lowers risk but does not guarantee anonymity.
2. **Fixed checks** list missing information (for example, no ECG for chest pain) and values outside a typical adult range.
3. **BioGPT + LoRA finds similar patients.** It compares the note with 616 past cases, together with shared words, and picks the three closest.
4. **Groq** (`openai/gpt-oss-120b`) reads the note and how those patients' doctors planned, then writes the plan in four sections with an exact quote from the note behind each statement.
5. **Every quote and number is checked** against the note in code. Anything not found is flagged.
6. **The doctor reviews.** Flagged items must be accepted one at a time, and a plan can be signed only when every item has been reviewed. All saved versions are kept.

BioGPT is small (347M parameters, 1,024-token limit) and invents details when it writes, so it writes a plan only if Groq is unavailable. If BioGPT is not set up, similar cases are found by shared words alone. The page says which models were used and shows the similar cases.

## Which combination works best?

Plans were compared with what the patient's own doctor wrote. A separate model (`qwen3.8-27b`), not told which version was which, listed the doctor's key points and the drafts covering each. Code discarded any point or match it could not back with a quote.

Choosing the design, 12 validation notes, writer `gpt-oss-120b`:

| Version | Doctor's points covered |
|---|---|
| Groq alone | 43 of 51 |
| Groq + BioGPT's written draft | 44 of 51 |
| Groq + similar cases | 45 of 51 |

Checking the final design, 14 held-out test notes, writer `gpt-oss-20b`:

| Version | Doctor's points covered | Diagnoses | Actions |
|---|---|---|---|
| Before: BioGPT draft, then Groq | 70 of 101 | 81% | 62% |
| Now: similar cases, then Groq, with a fuller follow-up checklist | 75 of 101 | 81% | 70% |

**These are small differences on few notes.** Five of the six points gained in the second table come from one note, so this does not prove the new design is more accurate. Its clear benefit is speed: seconds instead of up to a minute. The second test used the smaller Groq model because the free daily limit of the larger one ran out. None of the 288 quotes in the new plans came from another patient's case.

For finding similar cases, BioGPT alone reached 28% of the true plan's key words, simple word matching 31%, both with plan wording 34%, and random cases 14%. BioGPT's own contribution is therefore small.

Run it again with `python -m evaluation.compare` (needs `data/pairs.json`).

## Run it

```powershell
.\start.ps1
```

Put a free Groq key from https://console.groq.com/keys in `.env`, then start the app again. It opens at http://localhost:8090.

The trained adapter and the case library are not in this repository. Without them the app still works with Groq alone; the Colab notebook below creates both.

## Train BioGPT on Colab

1. Open `training/train_biogpt_lora_colab.ipynb` in Google Colab and choose the T4 GPU.
2. Run all cells. The last one downloads `biogpt-models.zip`.
3. Unzip it so that `models/biogpt-ap-lora/adapter_config.json` and `models/case-library/cases.json` exist, then run `start.ps1` again.

The notebook is generated. After changing `clinic/textprep.py` or anything in `training/`, run `python training/build_notebook.py`.

### Data

| Source | Train | Validation | Test |
|---|---|---|---|
| [MTSamples](https://huggingface.co/datasets/harishnair04/mtsamples) | 470 | 54 | 65 |
| [ACI-Bench](https://huggingface.co/datasets/mkieffer/ACI-Bench) (CC BY 4.0) | 146 | 20 | 39 |

The input is the note up to the first assessment or plan heading. The target is what the doctor wrote after it, arranged as `Assessment`, `Problems` and `Follow-up`. Near-copies of a note are kept on one side of the split.

The notebook compares the trained adapter with untrained BioGPT on the test notes using ROUGE-L, how often section headings appear, and how many numbers are not in the note. Results are saved in `models/biogpt-ap-lora/metrics.json`.

| Test notes: 104 | ROUGE-L | Has section headings | Numbers not in the note |
|---|---|---|---|
| Untrained BioGPT | 0.068 | 0% | 38% |
| BioGPT + LoRA | 0.180 | 100% | 50% |

Training taught the layout and moved the wording closer to the doctors' plans, but half of the numbers it writes are not in the note. Some are legitimate, such as "return in 2 weeks"; many are invented. This is why Groq writes the plan and BioGPT only finds similar cases.

## Limits

- The missing-information and value checks cover common items for adults, not every condition.
- A quote being in the note does not prove the statement drawn from it is right.
- There is no login. The server only answers requests from this computer, and cases are stored unencrypted in `data/cases.db`.

## Tests

```powershell
python -m pytest -q
```

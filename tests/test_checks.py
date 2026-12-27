import json

import build_notebook
import prepare
from metrics import rouge_l

from clinic import rules
from clinic.deid import redact
from clinic.grounding import check, diagnosis_written, new_numbers, quote_found
from clinic.textprep import MAX_TOTAL, encode_prompt, format_target, parse_output

NOTE = "58-year-old man with type 2 diabetes. Denies chest pain. BP 162/94. Potassium 6.2. HbA1c 8.9%. Creatinine 11.4."


def items(text):
    return {m["item"] for m in rules.missing_information(text)}


# --- grounding ---
def test_quotes_must_be_in_the_note():
    assert quote_found("bp 162/94", NOTE)
    assert not quote_found("BP 120/80", NOTE)
    assert not quote_found("Creatinine 1.4", NOTE)
    assert not quote_found("1.4", NOTE)          # only part of 11.4
    assert not quote_found("Creatinine 11", NOTE)


def test_invented_numbers_are_flagged():
    assert new_numbers("Metformin 850 mg, HbA1c 8.9%", NOTE) == ["850"]
    _, flags = check("Start aspirin 75 mg", [], NOTE, suggestion=True)
    assert flags == ["Number not in the note: 75"]
    assert new_numbers("Consider a 12-lead ECG and vitamin B12", NOTE) == []
    _, flags = check("Stable", [], NOTE)
    assert flags == ["No supporting text from the note"]


def test_quote_marks_do_not_matter_but_apostrophes_stay():
    assert quote_found("the tingling seems 'dull'", 'Then the tingling seems "dull" at night')
    assert quote_found("patient's pain", "The patient's pain is worse")


def test_shortened_quote_is_checked_in_parts():
    marked, flags = check("Man with diabetes", ["58-year-old man ... type 2 diabetes"], NOTE)
    assert [m["found"] for m in marked] == [True, True] and flags == []


def test_inferred_diagnosis_is_not_called_stated():
    assert diagnosis_written("Type 2 diabetes mellitus", NOTE)
    assert not diagnosis_written("Acute kidney injury", NOTE)
    assert diagnosis_written("Iron deficiency anemia", "Iron deficiency anaemia")


# --- missing information ---
def test_missing_information_for_conditions():
    got = items("60-year-old man with chest pain for two days")
    assert {"ECG", "Troponin", "Allergies", "Blood pressure"} <= got
    assert "Patient age" not in got and "Onset or duration of symptoms" not in got


def test_denied_and_family_conditions_do_not_trigger():
    assert "ECG" not in items("Patient denies chest pain.")
    assert "HbA1c" not in items("Father had diabetes.")
    assert "HbA1c" not in items("No history of diabetes.")
    assert "HbA1c" in items("No fever. Type 2 diabetes.")


def test_duration_wording():
    assert "Onset or duration of symptoms" not in items("Two days of chest tightness")
    assert "Onset or duration of symptoms" in items("58-year-old man with chest tightness")


def test_no_known_allergies_counts_as_documented():
    assert "Allergies" not in items("NKDA")


def test_pregnancy_status():
    assert "Pregnancy status" in items("24-year-old woman with abdominal pain")
    assert "Pregnancy status" not in items("70-year-old woman with abdominal pain")
    assert "Pregnancy status" not in items("24-year-old man with abdominal pain")


# --- values ---
def values(text):
    return {(a["name"], a["value"], a["direction"], a["critical"]) for a in rules.abnormal_values(text)}


def test_abnormal_values():
    got = values(NOTE)
    assert ("Potassium", "6.2", "high", True) in got
    assert ("Blood pressure", "162/94", "high", False) in got
    assert ("HbA1c", "8.9", "high", False) in got
    assert not any(n == "Haemoglobin" for n, *_ in got)


def test_values_with_other_units_and_scales():
    assert values("WBC 17,400") == {("White cell count", "17.4", "high", False)}
    assert values("Creatinine 90 µmol/L") == set()
    assert values("Creatinine 9 umol/L") == set()
    assert values("Glucose 5.4 mmol/L") == set()
    assert values("Temp 98.6 F, SpO2 98%, pulse 72, BP 118/76, sodium 140") == set()
    assert values("Takes potassium 10 mEq daily and docusate sodium 100 mg") == set()
    assert values("Potassium 6.4 mEq/L") == {("Potassium", "6.4", "high", True)}
    assert values("SpO2 89%") == {("Oxygen saturation", "89", "low", True)}
    assert values("4-year-old child, pulse 130") == set()


# --- identifiers ---
def test_redaction():
    text, n = redact("Mr. Arjun Rao, MRN 448812, phone 98765 43210, a.rao@mail.com, seen 12/03/2025. BP 120/80, LDL 156.")
    for secret in ("Arjun", "Rao", "448812", "98765", "mail.com", "12/03/2025"):
        assert secret not in text
    assert "BP 120/80, LDL 156." in text and n == 5


# --- training data ---
MT = ("HISTORY OF PRESENT ILLNESS:,  " + "This 60-year-old man has had cough and fever for a week. " * 7 +
      ",LABORATORY DATA:,  WBC is 15.,ASSESSMENT AND PLAN:,1.  Pneumonia.  Start antibiotics.,2.  Dehydration.  Give fluids.")


def test_answer_never_leaks_into_the_input():
    pair = prepare.make_pair(MT, "mtsamples")
    assert pair["target"] == "Problems : 1 ) Pneumonia. Start antibiotics. 2 ) Dehydration. Give fluids."
    assert "WBC is 15" in pair["note"]
    assert "ASSESSMENT" not in pair["note"] and "Pneumonia" not in pair["note"]


def test_separate_assessment_and_plan():
    note = "HPI\n\n" + "Wheezing at night for a month. " * 12 + "\n\nASSESSMENT\n\nAllergic asthma.\n\nPLAN\n\nHe will use an inhaler."
    assert prepare.make_pair(note, "aci-bench")["target"] == "Assessment : Allergic asthma. Follow-up : He will use an inhaler."


def test_near_copies_stay_on_one_side_of_the_split():
    rows = [(MT, "General Medicine"), (MT.replace("WBC is 15", "WBC is 16"), "Consult")]
    data = prepare.build_dataset(rows, [])
    assert sorted(len(v) > 0 for v in data.values()) == [False, False, True]


def test_sections_round_trip():
    text = format_target("Likely angina.", ["Angina. Stable.", "Diabetes. HbA1c 8.9."], "Return in 2 weeks.")
    want = {"assessment": "Likely angina.", "problems": ["Angina. Stable.", "Diabetes. HbA1c 8.9."], "follow_up": "Return in 2 weeks."}
    assert parse_output(text) == want
    # BioGPT's tokenizer gives back tighter spacing.
    assert parse_output(text.replace(" :", ":").replace(" )", ")")) == want
    assert parse_output("Problems: 1) 1. Angina. 2) 2. Diabetes.")["problems"] == ["Angina.", "Diabetes."]
    assert parse_output("free text only")["assessment"] == "free text only"


def test_long_note_keeps_start_and_end():
    class Tok:
        eos_token_id = -1

        def encode(self, s, add_special_tokens=False):
            return s.split()

    ids = encode_prompt(Tok(), " ".join(f"w{i}" for i in range(5000)))
    assert len(ids) <= MAX_TOTAL - 352 and "w0" in ids and "w4999" in ids and ids[-1] == ":"


def test_rouge():
    assert rouge_l("a b c", "a b c") == 1 and rouge_l("x", "a b") == 0


def test_library_layer_matches_the_app():
    import re

    from clinic import cases

    source = (build_notebook.ROOT / "training" / "library.py").read_text(encoding="utf-8")
    assert int(re.search(r"^LAYER = (\d+)", source, re.M)[1]) == cases.LAYER


def test_notebook_matches_source():
    assert json.loads(build_notebook.OUT.read_text(encoding="utf-8")) == build_notebook.build()


# --- similar cases ---
def library(tmp_path):
    from clinic.cases import CaseLibrary

    topics = ["knee pain swelling meniscus", "asthma wheezing inhaler", "renal failure dialysis", "migraine headache aura", "eczema rash itching",
              "cataract vision blur", "gout toe redness", "hernia groin bulge", "anxiety panic sleep", "tonsillitis throat fever"]
    cases = [{"note": f"The patient reports {t} case{n}", "target": f"Plan for {t.split()[0]} number{n}"} for n, t in enumerate(topics * 3)]
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    return CaseLibrary(tmp_path)


def test_similar_cases_match_the_illness_not_the_template(tmp_path):
    got = library(tmp_path).similar("The patient reports wheezing, uses an inhaler")
    assert len(got) == 3 and all("asthma" in c["plan"] for c in got)


def test_no_library_means_no_cases(tmp_path):
    from clinic.cases import CaseLibrary

    assert CaseLibrary(tmp_path / "none").similar("anything") == []

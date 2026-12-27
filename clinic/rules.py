"""Fixed checks that do not depend on a language model.

They answer two questions the same way every time: which expected information
is missing, and which stated values fall outside a typical adult range.
"""
import re

_NEGATED = re.compile(
    r"\b(no|not|denies|denied|without|negative for|never|rule[sd]? out|family history|"
    r"father|mother|brother|sister|grand\w+)\b[^.;\n]{0,60}$", re.I)


def mentions(pattern: str, text: str) -> bool:
    """True if the condition appears and is not denied or a relative's."""
    return any(not _NEGATED.search(text[max(0, m.start() - 80):m.start()])
               for m in re.finditer(pattern, text, re.I))


def age_of(text: str) -> float | None:
    if m := re.search(r"\b(\d{1,2})[- ]?(month|week|day)s?[- ]old\b", text, re.I):
        return int(m[1]) / {"month": 12, "week": 52, "day": 365}[m[2].lower()]
    m = (re.search(r"\b(\d{1,3})\s*[- ]?\s*(?:years?|yrs?|y/?o)\b(?:[- ]?old)?", text, re.I)
         or re.search(r"\bage[d:]?\s*(\d{1,3})\b", text, re.I)
         or re.search(r"\b(\d{1,3})\s?[MF]\b", text))
    return int(m[1]) if m else None


_BP = r"\b(?:bp|blood pressure)\b|\b\d{2,3}\s?/\s?\d{2,3}\s*(?:mm\s?hg)"
_RENAL = r"\bcreatinine|\be?gfr\b|renal function|\bbun\b|\bbmp\b|\bcmp\b"
_SPO2 = r"\bspo2|\bo2 sat|oxygen saturation|\bsat(?:s|uration)\b|room air"
_SMOKE = r"smok|tobacco|pack[- ]year"

# (what is missing, pattern that shows it is documented, why it matters)
GENERAL = [
    ("Patient sex", r"\b(male|female|man|woman|boy|girl|he|she|gentleman|lady)\b|\b\d{1,3}\s?[MF]\b",
     "Changes the differential and reference ranges."),
    ("Onset or duration of symptoms",
     r"\b(?:for|since|x|over|past|last)\b[^.;\n]{0,25}\b(?:hour|day|week|month|year|morning|night|yesterday)|"
     r"\b(?:hour|day|week|month|year)s?\s+(?:ago|history|duration)|\b(?:began|started|onset|chronic|sudden)\b|"
     r"\b(?:\d+|one|two|three|four|five|six|seven|ten|few|several|couple of)[- ](?:hour|day|week|month|year)s?\b(?![- ]old)",
     "Separates acute from chronic causes."),
    ("Allergies", r"allerg|\bnkda\b|\bnka\b", "Needed before any medicine is chosen."),
    ("Current medications",
     r"medication|medicine|\bmeds\b|\btaking\b|\btakes\b|\b\d+(?:\.\d+)?\s?(?:mg|mcg)\b(?!\s?/\s?dl)|\bon (?:metformin|insulin|aspirin|warfarin)",
     "Needed to check interactions, doses and adherence."),
    ("Past medical history", r"history of|past (?:medical )?history|\bpmh\b|\bh/o\b|known case|comorbid|previously healthy",
     "Affects risk and choice of treatment."),
    ("Blood pressure", _BP, "Basic vital sign."),
    ("Heart rate", r"\b(?:hr|heart rate|pulse)\b", "Basic vital sign."),
    ("Temperature", r"\btemp(?:erature)?\b|afebrile|febrile|\d\s?°\s?[CF]\b", "Basic vital sign."),
    ("Physical examination",
     r"\bexam|auscultat|palpat|tender|\blungs?\b[^.\n]{0,20}clear|crackles|rales|wheez|murmur|soft abdomen|abdomen (?:is )?soft",
     "Findings on examination support or weaken each diagnosis."),
]

# (trigger, name, checks)
CONDITIONS = [
    (r"\bdiabet|\bt[12]dm\b|\bdm ?2\b", "diabetes", [
        ("HbA1c", r"\ba1c\b|hba1c|h(?:a)?emoglobin a1c", "Shows control over the last 2 to 3 months."),
        ("Kidney function", _RENAL, "Guides choice and dose of diabetes medicines.")]),
    (r"hypertensi|\bhtn\b", "hypertension", [
        ("Kidney function", _RENAL, "Checks for organ effects and treatment safety."),
        ("Potassium", r"potassium|\bk\+?\s*[:=]?\s*\d\.\d|\bbmp\b|\bcmp\b", "Affected by common blood pressure medicines.")]),
    (r"chest (?:pain|tightness|pressure|discomfort)|angina", "chest pain", [
        ("ECG", r"\be[ck]g\b|electrocardiogra", "First-line test for a cardiac cause."),
        ("Troponin", r"troponin", "Helps assess for heart muscle injury."),
        ("Cardiac risk factors", rf"{_SMOKE}|cholesterol|lipid|family history", "Needed to estimate risk.")]),
    (r"heart failure|\bchf\b|\bhfref\b|\bhfpef\b", "heart failure", [
        ("Weight", r"\bweigh|\b\d{2,3}(?:\.\d)?\s?(?:kg|lbs?)\b", "Tracks fluid status."),
        ("Ejection fraction or echocardiogram", r"ejection fraction|\bl?v?ef\b|echo", "Determines treatment type."),
        ("Kidney function", _RENAL, "Needed for diuretic and other dosing.")]),
    (r"short(?:ness)? of breath|dyspn|breathless|pneumonia|\bcopd\b|asthma", "breathing problems", [
        ("Oxygen saturation", _SPO2, "Shows severity."),
        ("Respiratory rate", r"respiratory rate|\brr\b|respirations?\s*[:=]?\s*\d|breaths", "Shows severity."),
        ("Smoking history", _SMOKE, "Changes risk and differential.")]),
    (r"pneumonia", "pneumonia", [
        ("Chest imaging", r"x-?ray|\bcxr\b|radiograph|\bct\b|chest film", "Supports the diagnosis.")]),
    (r"kidney disease|\bckd\b|kidney injury|\baki\b|renal failure", "kidney disease", [
        ("Creatinine or eGFR", r"creatinine|\be?gfr\b", "Needed for staging and dosing."),
        ("Potassium", r"potassium|\bk\+?\s*[:=]?\s*\d\.\d|\bbmp\b|\bcmp\b", "Can become dangerous without symptoms.")]),
    (r"an(?:a)?emi[ac]", "anaemia", [
        ("Haemoglobin", r"h(?:a)?emoglobin(?! a1c)|\bhgb\b|\bhb\b|h(?:a)?ematocrit", "Shows severity."),
        ("MCV or iron studies", r"\bmcv\b|ferritin|iron", "Points to the cause.")]),
    (r"warfarin|coumadin", "warfarin", [("INR", r"\binr\b", "Shows whether the dose is safe and effective.")]),
    (r"thyroid", "thyroid disease", [("TSH", r"\btsh\b|thyroid function", "Main test of thyroid control.")]),
    (r"depress(?:ion|ed)\b|suicid", "depression", [
        ("Suicide risk assessment", r"suicid|self[- ]harm|\bsi/hi\b", "Safety check for every patient with depression.")]),
    (r"headache|stroke|\btia\b|seizure", "neurological symptoms", [
        ("Neurological examination", r"neuro|cranial nerve|focal deficit|\bgcs\b", "Looks for signs that need urgent imaging.")]),
]


def missing_information(text: str) -> list[dict]:
    out = []
    if age_of(text) is None:
        out.append({"item": "Patient age", "why": "Changes the differential, doses and reference ranges.", "about": ""})
    for item, documented, why in GENERAL:
        if not re.search(documented, text, re.I):
            out.append({"item": item, "why": why, "about": ""})
    for trigger, name, checks in CONDITIONS:
        if mentions(trigger, text):
            for item, documented, why in checks:
                if not re.search(documented, text, re.I) and item not in {o["item"] for o in out}:
                    out.append({"item": item, "why": why, "about": name})
    age = age_of(text)
    if (re.search(r"\b(female|woman|girl|she|lady)\b|\b\d{1,3}\s?F\b", text, re.I) and (age is None or 12 <= age <= 55)
            and mentions(r"abdominal pain|pelvic pain|vaginal bleeding|vomiting", text)
            and not re.search(r"pregnan|\bhcg\b|\blmp\b|hysterectomy|menopaus", text, re.I)):
        out.append({"item": "Pregnancy status", "why": "Changes the differential, imaging and medicines.",
                    "about": "abdominal symptoms"})
    return out


_V = r"(?:\s*(?:is|was|of|at|level|count|[:=,\-(]))*\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
# name, pattern, low, high, critical low, critical high, unit, plausible range
RANGES = [
    ("Haemoglobin", r"(?:\bh(?:a)?emoglobin(?! ?a1c)|\bhgb|\bhb)\b" + _V, 12, 17.5, 7, None, "g/dL", (2, 25)),
    ("White cell count", r"(?:\bwbc|white (?:blood )?cell(?: count)?s?)\b" + _V, 4, 11, 1, 30, "×10⁹/L", (0.1, 200)),
    ("Platelets", r"\b(?:platelets?|plt)\b" + _V, 150, 450, 20, None, "×10⁹/L", (1, 2000)),
    ("Sodium", r"\b(?:sodium|na\+?)(?!\w)" + _V, 135, 145, 120, 160, "mmol/L", (90, 200)),
    ("Potassium", r"\b(?:potassium|k\+?)(?!\w)" + _V, 3.5, 5.1, 2.5, 6.0, "mmol/L", (1, 10)),
    ("Creatinine", r"\b(?:serum )?creatinine\b" + _V, 0.5, 1.3, None, None, "mg/dL", (0.1, 20)),
    ("Glucose", r"\b(?:glucose|blood sugar|fbs|rbs)\b" + _V, 70, 180, 54, 400, "mg/dL", (20, 1500)),
    ("HbA1c", r"\b(?:hba1c|a1c|h(?:a)?emoglobin a1c)\b" + _V, None, 6.4, None, None, "%", (3, 20)),
    ("TSH", r"\btsh\b" + _V, 0.4, 4.5, None, None, "mIU/L", (0, 200)),
    ("CRP", r"\b(?:crp|c-reactive protein)\b" + _V, None, 10, None, None, "mg/L", (0, 700)),
    ("Lactate", r"\b(?:lactate|lactic acid)\b" + _V, None, 2, None, 4, "mmol/L", (0, 30)),
    ("INR", r"\binr\b" + _V, None, 1.2, None, 5, "", (0.5, 20)),
    ("Oxygen saturation", r"(?:\bspo2|\bo2 sats?|\boxygen saturation|\bsaturation)\b" + _V, 95, None, 90, None, "%", (40, 100)),
    ("Heart rate", r"\b(?:hr|heart rate|pulse)\b" + _V, 60, 100, 40, 140, "/min", (20, 300)),
    ("Respiratory rate", r"\b(?:rr|respiratory rate|respirations?)\b" + _V, 12, 20, 8, 30, "/min", (4, 80)),
]


def abnormal_values(text: str) -> list[dict]:
    """Stated values outside a typical adult range. Skipped for children."""
    age = age_of(text)
    if age is not None and age < 18:
        return []
    out = []

    def add(name, value, unit, high, critical, match):
        out.append({"name": name, "value": value, "direction": "high" if high else "low", "critical": critical,
                    "text": f"{name} {value}{'' if unit in ('%', '/min') else ' '}{unit} is {'above' if high else 'below'} "
                            f"the typical adult range".replace("  ", " "),
                    "quote": match.group(0).strip()})

    for name, pattern, low, high, crit_low, crit_high, unit, (floor, ceiling) in RANGES:
        for m in re.finditer(pattern, text, re.I):
            after = text[m.end():m.end() + 12].lower()
            if re.match(r"\s*(?:mg|mcg|meq|g|units?|sec\w*)\b(?!\s*/)", after):
                continue  # a medicine dose ("potassium 10 mEq daily") or a clotting time
            if re.match(r"\s*(mmol/mol|[µu]mol|mg/24|/\d)", after) or (name == "Glucose" and re.match(r"\s*mmol", after)):
                continue  # a different unit from the one the range uses
            value = float(m[1].replace(",", ""))
            if name in ("White cell count", "Platelets") and value > 1000:
                value /= 1000
            if not floor <= value <= ceiling:
                continue
            too_low, too_high = low is not None and value < low, high is not None and value > high
            if too_low or too_high:
                critical = bool((crit_low is not None and value < crit_low) or (crit_high is not None and value >= crit_high))
                add(name, f"{value:g}", unit, too_high, critical, m)
    for m in re.finditer(r"\b(?:bp|blood pressure)\b[^\d\n]{0,15}(\d{2,3})\s?/\s?(\d{2,3})", text, re.I):
        sys_, dia = int(m[1]), int(m[2])
        if sys_ >= 140 or dia >= 90 or sys_ < 90:
            add("Blood pressure", f"{sys_}/{dia}", "mmHg", sys_ >= 90, sys_ >= 180 or dia >= 120 or sys_ < 90, m)
    for m in re.finditer(r"\btemp(?:erature)?\b[^\d\n]{0,8}(\d{2,3}(?:\.\d)?)", text, re.I):
        t = float(m[1])
        c = (t - 32) / 1.8 if t > 80 else t
        if 30 < c < 45 and (c >= 38 or c < 35):
            add("Temperature", f"{t:g}", "°F" if t > 80 else "°C", c >= 38, c >= 40 or c < 35, m)
    seen = set()
    return [o for o in out if (key := (o["name"], o["value"])) not in seen and not seen.add(key)]

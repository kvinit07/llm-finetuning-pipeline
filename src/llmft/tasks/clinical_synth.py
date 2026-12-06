"""Synthetic clinical-note generator with exact ground truth.

Each note is rendered from a sampled structured record, so labels are correct by construction. Difficulty
controls the surface form:

* ``easy``   - full terms, clean structure.
* ``medium`` - abbreviations (HTN, BID, PCN), brand names (Lipitor), shorthand, mixed formats.
* ``hard``   - medium + hard negatives the model must ignore: family history, negated conditions,
  discontinued medications and review-of-systems negatives.

Fake identifiers (MRN, phone, e-mail, DOB, names) are injected into a fraction of notes so the PII scrubber
in the processing stage has something to remove. No real patient data is used anywhere.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from llmft.tasks.clinical import ClinicalExtractionTask, to_target

CONDITIONS: dict[str, list[str]] = {
    "hypertension": ["hypertension", "HTN", "high blood pressure"],
    "type 2 diabetes mellitus": ["type 2 diabetes mellitus", "T2DM", "DM2", "type II diabetes", "NIDDM"],
    "hyperlipidemia": ["hyperlipidemia", "HLD", "high cholesterol", "dyslipidemia"],
    "coronary artery disease": ["coronary artery disease", "CAD", "ischemic heart disease"],
    "atrial fibrillation": ["atrial fibrillation", "AFib", "a-fib", "paroxysmal AF"],
    "congestive heart failure": ["congestive heart failure", "CHF", "heart failure"],
    "asthma": ["asthma", "reactive airway disease"],
    "chronic obstructive pulmonary disease": ["chronic obstructive pulmonary disease", "COPD"],
    "chronic kidney disease": ["chronic kidney disease", "CKD", "CKD stage 3"],
    "hypothyroidism": ["hypothyroidism", "underactive thyroid", "hypothyroid"],
    "gastroesophageal reflux disease": ["gastroesophageal reflux disease", "GERD", "acid reflux"],
    "major depressive disorder": ["major depressive disorder", "MDD", "depression"],
    "generalized anxiety disorder": ["generalized anxiety disorder", "GAD", "anxiety"],
    "osteoarthritis": ["osteoarthritis", "OA", "degenerative joint disease"],
    "obstructive sleep apnea": ["obstructive sleep apnea", "OSA", "sleep apnea"],
    "migraine": ["migraine", "migraines", "migraine headaches"],
}


@dataclass(frozen=True)
class Drug:
    generic: str
    brands: tuple[str, ...]
    doses: tuple[str, ...]
    frequencies: tuple[str, ...]
    condition: str | None


DRUGS: tuple[Drug, ...] = (
    Drug(
        "lisinopril",
        ("Zestril", "Prinivil"),
        ("5 mg", "10 mg", "20 mg", "40 mg"),
        ("once daily",),
        "hypertension",
    ),
    Drug("amlodipine", ("Norvasc",), ("2.5 mg", "5 mg", "10 mg"), ("once daily",), "hypertension"),
    Drug("losartan", ("Cozaar",), ("25 mg", "50 mg", "100 mg"), ("once daily",), "hypertension"),
    Drug("hydrochlorothiazide", ("HCTZ",), ("12.5 mg", "25 mg"), ("once daily",), "hypertension"),
    Drug(
        "metformin",
        ("Glucophage",),
        ("500 mg", "850 mg", "1000 mg"),
        ("twice daily", "once daily"),
        "type 2 diabetes mellitus",
    ),
    Drug(
        "glipizide",
        ("Glucotrol",),
        ("5 mg", "10 mg"),
        ("once daily", "twice daily"),
        "type 2 diabetes mellitus",
    ),
    Drug(
        "insulin glargine",
        ("Lantus", "Basaglar"),
        ("10 units", "20 units", "32 units"),
        ("at bedtime",),
        "type 2 diabetes mellitus",
    ),
    Drug(
        "atorvastatin",
        ("Lipitor",),
        ("10 mg", "20 mg", "40 mg", "80 mg"),
        ("at bedtime", "once daily"),
        "hyperlipidemia",
    ),
    Drug("rosuvastatin", ("Crestor",), ("5 mg", "10 mg", "20 mg"), ("once daily",), "hyperlipidemia"),
    Drug("simvastatin", ("Zocor",), ("20 mg", "40 mg"), ("at bedtime",), "hyperlipidemia"),
    Drug("aspirin", ("ASA",), ("81 mg",), ("once daily",), "coronary artery disease"),
    Drug("clopidogrel", ("Plavix",), ("75 mg",), ("once daily",), "coronary artery disease"),
    Drug(
        "metoprolol",
        ("Lopressor", "Toprol XL"),
        ("25 mg", "50 mg", "100 mg"),
        ("twice daily", "once daily"),
        "atrial fibrillation",
    ),
    Drug("apixaban", ("Eliquis",), ("2.5 mg", "5 mg"), ("twice daily",), "atrial fibrillation"),
    Drug("warfarin", ("Coumadin",), ("2 mg", "5 mg"), ("once daily",), "atrial fibrillation"),
    Drug(
        "furosemide",
        ("Lasix",),
        ("20 mg", "40 mg"),
        ("once daily", "twice daily"),
        "congestive heart failure",
    ),
    Drug(
        "carvedilol",
        ("Coreg",),
        ("6.25 mg", "12.5 mg", "25 mg"),
        ("twice daily",),
        "congestive heart failure",
    ),
    Drug("albuterol", ("ProAir", "Ventolin"), ("2 puffs",), ("as needed", "every 6 hours"), "asthma"),
    Drug("fluticasone", ("Flovent",), ("2 puffs",), ("twice daily",), "asthma"),
    Drug("tiotropium", ("Spiriva",), ("18 mcg",), ("once daily",), "chronic obstructive pulmonary disease"),
    Drug(
        "levothyroxine",
        ("Synthroid", "Levoxyl"),
        ("50 mcg", "75 mcg", "88 mcg", "100 mcg"),
        ("once daily",),
        "hypothyroidism",
    ),
    Drug("omeprazole", ("Prilosec",), ("20 mg", "40 mg"), ("once daily",), "gastroesophageal reflux disease"),
    Drug("pantoprazole", ("Protonix",), ("40 mg",), ("once daily",), "gastroesophageal reflux disease"),
    Drug("sertraline", ("Zoloft",), ("50 mg", "100 mg"), ("once daily",), "major depressive disorder"),
    Drug("bupropion", ("Wellbutrin",), ("150 mg", "300 mg"), ("once daily",), "major depressive disorder"),
    Drug("escitalopram", ("Lexapro",), ("10 mg", "20 mg"), ("once daily",), "generalized anxiety disorder"),
    Drug("meloxicam", ("Mobic",), ("7.5 mg", "15 mg"), ("once daily",), "osteoarthritis"),
    Drug("sumatriptan", ("Imitrex",), ("50 mg", "100 mg"), ("as needed",), "migraine"),
    Drug("acetaminophen", ("Tylenol",), ("500 mg", "650 mg"), ("as needed", "every 6 hours"), None),
    Drug("gabapentin", ("Neurontin",), ("100 mg", "300 mg"), ("three times daily", "at bedtime"), None),
    Drug("vitamin d3", ("cholecalciferol",), ("1000 units", "2000 units"), ("once daily",), None),
)

FREQUENCIES: dict[str, list[str]] = {
    "once daily": ["daily", "QD", "once a day", "qday", "every morning"],
    "twice daily": ["BID", "b.i.d.", "twice a day", "2x/day"],
    "three times daily": ["TID", "t.i.d.", "three times a day"],
    "at bedtime": ["QHS", "qhs", "nightly at bedtime"],
    "as needed": ["PRN", "prn", "as needed"],
    "every 6 hours": ["q6h", "Q6H", "every 6 hrs"],
}

ALLERGENS: dict[str, list[str]] = {
    "penicillin": ["penicillin", "PCN"],
    "sulfonamides": ["sulfa", "sulfa drugs"],
    "codeine": ["codeine"],
    "latex": ["latex"],
    "shellfish": ["shellfish"],
    "peanuts": ["peanuts"],
    "ibuprofen": ["ibuprofen", "Motrin"],
    "amoxicillin": ["amoxicillin"],
    "morphine": ["morphine"],
    "iodinated contrast": ["IV contrast", "iodinated contrast", "contrast dye"],
}
REACTIONS = ["hives", "rash", "anaphylaxis", "GI upset", "swelling", "itching"]
NO_ALLERGY = ["NKDA", "No known drug allergies", "Allergies: none known", "No known allergies"]

COMPLAINTS: dict[str, tuple[str, list[str]]] = {
    "chest pain": ("symptom", ["chest pain", "CP", "chest discomfort", "chest tightness"]),
    "shortness of breath": ("symptom", ["shortness of breath", "SOB", "dyspnea", "difficulty breathing"]),
    "cough": ("symptom", ["cough", "persistent cough", "productive cough"]),
    "headache": ("symptom", ["headache", "HA", "headaches"]),
    "abdominal pain": ("symptom", ["abdominal pain", "abd pain", "stomach pain"]),
    "dizziness": ("symptom", ["dizziness", "lightheadedness", "dizzy spells"]),
    "fatigue": ("symptom", ["fatigue", "feeling tired all the time", "low energy"]),
    "back pain": ("symptom", ["back pain", "low back pain", "LBP"]),
    "fever": ("symptom", ["fever", "fevers", "subjective fevers"]),
    "palpitations": ("symptom", ["palpitations", "racing heart", "heart fluttering"]),
    "joint pain": ("symptom", ["joint pain", "arthralgias", "achy joints"]),
    "medication refill": ("visit", ["medication refill", "med refill", "refills"]),
    "follow-up visit": ("visit", ["follow-up visit", "routine follow-up", "routine f/u", "f/u"]),
}

RELATIVES = ["mother", "father", "brother", "sister", "maternal grandmother", "paternal uncle"]
DISCONTINUE_REASONS = ["GI upset", "a persistent cough", "dizziness", "muscle aches", "a rash", "cost"]
PLANS = [
    "continue current medications",
    "check CBC and BMP",
    "follow up in 3 months",
    "lifestyle counseling provided",
    "return precautions reviewed",
    "recheck vitals at next visit",
]
FIRST_NAMES = [
    "James",
    "Maria",
    "Robert",
    "Linda",
    "Michael",
    "Patricia",
    "David",
    "Jennifer",
    "Wei",
    "Aisha",
]
LAST_NAMES = ["Smith", "Garcia", "Johnson", "Nguyen", "Brown", "Patel", "Miller", "Davis", "Okafor", "Chen"]
STYLES = ("narrative", "soap", "bullet", "triage")


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _join(items: list[str]) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + f", and {items[-1]}"


class ClinicalNoteGenerator:
    def __init__(
        self, seed: int = 42, difficulty_mix: dict[str, float] | None = None, pii_rate: float = 0.25
    ):
        self.rng = random.Random(seed)
        self.difficulty_mix = difficulty_mix or {"easy": 0.3, "medium": 0.4, "hard": 0.3}
        self.pii_rate = pii_rate
        self.task = ClinicalExtractionTask()

    # ------------------------------------------------------------------------------------- sampling

    def _sample_record(self, difficulty: str) -> dict[str, Any]:
        rng = self.rng
        lenient = difficulty != "easy"
        age = None if lenient and rng.random() < 0.08 else rng.randint(18, 92)
        sex = None if lenient and rng.random() < 0.08 else rng.choice(["male", "female"])
        complaint = rng.choice(list(COMPLAINTS))
        conditions = rng.sample(list(CONDITIONS), rng.choices([0, 1, 2, 3, 4], weights=[1, 3, 4, 3, 2])[0])

        meds: list[dict[str, Any]] = []
        used: set[str] = set()
        for condition in conditions:
            options = [d for d in DRUGS if d.condition == condition and d.generic not in used]
            if options and rng.random() < 0.85:
                meds.append(self._sample_med(rng.choice(options), lenient))
                used.add(meds[-1]["name"])
        if rng.random() < 0.2:
            extra = rng.choice([d for d in DRUGS if d.condition is None])
            if extra.generic not in used:
                meds.append(self._sample_med(extra, lenient))

        allergies = rng.sample(list(ALLERGENS), rng.choices([0, 1, 2], weights=[5, 3, 1])[0])
        p_vital = 0.9 if difficulty == "easy" else 0.75
        systolic = rng.randint(98, 178)
        vitals = {
            "blood_pressure": f"{systolic}/{rng.randint(58, min(108, systolic - 25))}"
            if rng.random() < p_vital
            else None,
            "heart_rate": rng.randint(52, 118) if rng.random() < p_vital else None,
            "temperature_f": round(rng.uniform(97.0, 101.8), 1) if rng.random() < p_vital else None,
            "spo2": rng.randint(89, 100) if rng.random() < p_vital else None,
        }
        smoking = rng.choices(["current", "former", "never", None], weights=[2, 2, 4, 2])[0]
        return {
            "age": age,
            "sex": sex,
            "chief_complaint": complaint,
            "conditions": conditions,
            "medications": meds,
            "allergies": allergies,
            "vitals": vitals,
            "smoking_status": smoking,
        }

    def _sample_med(self, drug: Drug, lenient: bool) -> dict[str, Any]:
        rng = self.rng
        dose = None if lenient and rng.random() < 0.05 else rng.choice(drug.doses)
        frequency = None if lenient and rng.random() < 0.1 else rng.choice(drug.frequencies)
        return {"name": drug.generic, "dose": dose, "frequency": frequency}

    # ------------------------------------------------------------------------------------ rendering

    def _demographics(self, age: int | None, sex: str | None, abbreviate: bool, style: str) -> str:
        rng = self.rng
        if age is None and sex is None:
            return "Patient"
        if age is None:
            return rng.choice([f"Adult {sex}", f"{_cap(sex)} patient"])
        if sex is None:
            return rng.choice([f"{age}-year-old patient", f"{age} y/o patient"])
        letter = "M" if sex == "male" else "F"
        noun = rng.choice(["man", "male"] if sex == "male" else ["woman", "female"])
        if style == "triage":
            return rng.choice([f"{age}{letter}", f"{age} y/o {letter}"])
        if abbreviate:
            return rng.choice(
                [f"{age} y/o {letter}", f"{age}yo {letter}", f"{age} YO {sex}", f"{age}-year-old {noun}"]
            )
        return rng.choice([f"{age}-year-old {noun}", f"{age} year old {noun}"])

    def _condition(self, name: str, abbreviate: bool) -> str:
        surfaces = CONDITIONS[name]
        return self.rng.choice(surfaces) if abbreviate else surfaces[0]

    def _medication(self, med: dict[str, Any], abbreviate: bool) -> str:
        rng = self.rng
        drug = next(d for d in DRUGS if d.generic == med["name"])
        name = drug.generic
        if abbreviate and rng.random() < 0.35:
            brand = rng.choice(drug.brands)
            name = rng.choice([brand, f"{brand} ({drug.generic})"])
        elif rng.random() < 0.3:
            name = _cap(name)
        parts = [name]
        if med["dose"]:
            number, unit = med["dose"].split(" ", 1)
            parts.append(
                rng.choice([med["dose"], f"{number}{unit}"])
                if abbreviate and unit in {"mg", "mcg"}
                else med["dose"]
            )
        if med["frequency"]:
            parts.append(rng.choice(FREQUENCIES[med["frequency"]]) if abbreviate else med["frequency"])
        return " ".join(parts)

    def _allergy(self, name: str, abbreviate: bool) -> str:
        rng = self.rng
        surface = rng.choice(ALLERGENS[name]) if abbreviate else name
        if rng.random() < 0.4:
            surface += rng.choice([f" ({rng.choice(REACTIONS)})", f" - {rng.choice(REACTIONS)}"])
        return surface

    def _complaint(self, name: str, abbreviate: bool) -> tuple[str, str]:
        kind, surfaces = COMPLAINTS[name]
        return kind, (self.rng.choice(surfaces) if abbreviate else surfaces[0])

    def _vitals(self, vitals: dict[str, Any], abbreviate: bool) -> str | None:
        rng = self.rng
        parts = []
        if bp := vitals["blood_pressure"]:
            parts.append(
                rng.choice([f"BP {bp}", f"BP: {bp} mmHg", f"blood pressure {bp}"])
                if abbreviate
                else f"BP {bp} mmHg"
            )
        if (hr := vitals["heart_rate"]) is not None:
            parts.append(
                rng.choice([f"HR {hr}", f"HR: {hr} bpm", f"pulse {hr}", f"P {hr}"])
                if abbreviate
                else f"HR {hr} bpm"
            )
        if (temp := vitals["temperature_f"]) is not None:
            parts.append(
                rng.choice([f"T {temp:.1f}F", f"Temp {temp:.1f} F", f"temp {temp:.1f}°F"])
                if abbreviate
                else f"temperature {temp:.1f} F"
            )
        if (spo2 := vitals["spo2"]) is not None:
            parts.append(
                rng.choice([f"SpO2 {spo2}%", f"O2 sat {spo2}% on RA", f"SpO2: {spo2}% RA"])
                if abbreviate
                else f"SpO2 {spo2}%"
            )
        return ", ".join(parts) if parts else None

    def _smoking(self, status: str | None) -> str | None:
        rng = self.rng
        if status == "current":
            return rng.choice(
                ["Current smoker, 1 ppd.", "Smokes half a pack per day.", "Active tobacco use."]
            )
        if status == "former":
            return rng.choice(
                [
                    f"Former smoker, quit in {rng.randint(1995, 2023)}.",
                    "Ex-smoker.",
                    f"Quit smoking {rng.randint(2, 30)} years ago.",
                ]
            )
        if status == "never":
            return rng.choice(
                ["Never smoker.", "Denies tobacco use.", "No history of tobacco use.", "Nonsmoker."]
            )
        return None

    def _distractors(self, record: dict[str, Any]) -> list[str]:
        """Hard negatives: facts in the note that must NOT appear in the extracted record."""
        rng = self.rng
        sentences = []
        others = [c for c in CONDITIONS if c not in record["conditions"]]
        rng.shuffle(others)
        if others and rng.random() < 0.8:
            relative = rng.choice(RELATIVES)
            sentences.append(
                rng.choice(
                    [
                        f"Family history notable for {relative} with {self._condition(others[0], True)}.",
                        f"FHx: {relative} - {self._condition(others[0], True)}.",
                    ]
                )
            )
        if len(others) > 1 and rng.random() < 0.7:
            sentences.append(
                rng.choice(
                    [
                        f"Denies history of {self._condition(others[1], True)}.",
                        f"No h/o {self._condition(others[1], True)}.",
                    ]
                )
            )
        current = {m["name"] for m in record["medications"]}
        stopped = [d for d in DRUGS if d.generic not in current]
        if stopped and rng.random() < 0.7:
            drug = rng.choice(stopped)
            name = rng.choice([drug.generic, *drug.brands])
            sentences.append(
                rng.choice(
                    [
                        f"Previously on {name}, stopped due to {rng.choice(DISCONTINUE_REASONS)}.",
                        f"{_cap(name)} was discontinued {rng.randint(2, 18)} months ago.",
                        f"No longer taking {name}.",
                    ]
                )
            )
        symptoms = [
            s for s, (kind, _) in COMPLAINTS.items() if kind == "symptom" and s != record["chief_complaint"]
        ]
        if rng.random() < 0.6:
            negatives = [COMPLAINTS[s][1][0] for s in rng.sample(symptoms, 2)]
            sentences.append(f"ROS negative for {negatives[0]} and {negatives[1]}.")
        return sentences

    def _pii(self, record: dict[str, Any]) -> tuple[list[str], list[str]]:
        rng = self.rng
        header, footer = [], []
        if rng.random() < 0.6:
            header.append(f"Patient: {rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}")
        if rng.random() < 0.7:
            line = f"MRN: {rng.randint(10**6, 10**8 - 1):08d}"
            if record["age"] is not None and rng.random() < 0.5:
                line += f" | DOB: {rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/{2026 - record['age']}"
            header.append(line)
        if rng.random() < 0.5:
            footer.append(
                f"Callback number ({rng.randint(201, 989)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}."
            )
        if rng.random() < 0.3:
            footer.append(
                f"Email on file: {rng.choice(FIRST_NAMES).lower()}{rng.randint(1, 99)}@example.com."
            )
        return header, footer

    def _render(self, record: dict[str, Any], difficulty: str) -> tuple[str, str]:
        rng = self.rng
        abbreviate = difficulty != "easy"
        style = rng.choice(STYLES if abbreviate else ("narrative", "bullet"))
        demo = self._demographics(record["age"], record["sex"], abbreviate, style)
        kind, complaint = self._complaint(record["chief_complaint"], abbreviate)
        days = rng.randint(1, 14)
        conditions = [self._condition(c, abbreviate) for c in record["conditions"]]
        meds = [self._medication(m, abbreviate) for m in record["medications"]]
        allergies = [self._allergy(a, abbreviate) for a in record["allergies"]]
        if allergies:
            allergy_text = rng.choice(
                [f"Allergies: {', '.join(allergies)}.", f"Allergic to {_join(allergies)}."]
            )
        else:
            allergy_text = rng.choice([*NO_ALLERGY, ""]) if abbreviate else "No known drug allergies."
            allergy_text = allergy_text and allergy_text.rstrip(".") + "."
        vitals = self._vitals(record["vitals"], abbreviate)
        smoking = self._smoking(record["smoking_status"])
        extras = self._distractors(record) if difficulty == "hard" else []
        plan = f"Plan: {', '.join(rng.sample(PLANS, 2))}."

        if style == "bullet":
            lines = [f"CC: {complaint}" + (f" x {days} days" if kind == "symptom" and abbreviate else "")]
            lines.append("PMH:" + ("".join(f"\n- {c}" for c in conditions) if conditions else " none"))
            lines.append("Medications:" + ("".join(f"\n- {m}" for m in meds) if meds else " none"))
            if allergy_text:
                lines.append(allergy_text)
            if smoking:
                lines.append(f"Social: {smoking}")
            lines.extend(extras)
            if vitals:
                lines.append(f"Vitals: {vitals}")
            lines.append(plan)
            body = f"{demo}.\n" + "\n".join(lines)
        elif style == "triage":
            parts = [f"{demo} c/o {complaint}" + (f" x{days}d" if kind == "symptom" else "") + "."]
            parts.append(f"hx {', '.join(conditions)}." if conditions else "no PMH.")
            parts.append(f"meds: {', '.join(meds)}." if meds else "meds: none.")
            if allergy_text:
                parts.append(allergy_text)
            if smoking:
                parts.append(smoking)
            parts.extend(extras)
            if vitals:
                parts.append(f"VS: {vitals}.")
            body = " ".join(parts)
        elif style == "soap":
            subjective = [
                f"{demo} "
                + (f"c/o {complaint} x {days} days." if kind == "symptom" else f"here for {complaint}.")
            ]
            subjective.append(f"PMHx: {', '.join(conditions)}." if conditions else "No significant PMHx.")
            subjective.append(f"Meds: {'; '.join(meds)}." if meds else "Meds: none.")
            if allergy_text:
                subjective.append(allergy_text)
            if smoking:
                subjective.append(smoking)
            subjective.extend(extras)
            objective = f"O: {vitals}." if vitals else "O: vitals not recorded."
            body = f"S: {' '.join(subjective)}\n{objective}\nA/P: {plan.removeprefix('Plan: ')}"
        else:
            opener = (
                f"{demo} presents with {complaint} for the past {days} days."
                if kind == "symptom"
                else f"{demo} presents for {complaint}."
            )
            sentences = [opener]
            if conditions:
                sentences.append(
                    rng.choice(
                        ["Past medical history is significant for", "PMH significant for", "History of"]
                    )
                    + f" {_join(conditions)}."
                )
            else:
                sentences.append("No significant past medical history.")
            sentences.append(
                f"Current medications include {_join(meds)}." if meds else "Takes no medications."
            )
            if allergy_text:
                sentences.append(allergy_text)
            if smoking:
                sentences.append(smoking)
            sentences.extend(extras)
            if vitals:
                sentences.append(rng.choice(["On exam,", "Vitals:"]) + f" {vitals}.")
            sentences.append(plan)
            body = " ".join(sentences)
        return body, style

    # ---------------------------------------------------------------------------------------- public

    def generate(self, index: int) -> dict[str, Any]:
        rng = self.rng
        difficulty = rng.choices(list(self.difficulty_mix), weights=list(self.difficulty_mix.values()))[0]
        record = self._sample_record(difficulty)
        body, style = self._render(record, difficulty)
        has_pii = rng.random() < self.pii_rate
        if has_pii:
            header, footer = self._pii(record)
            body = "\n".join([*header, body, *footer])
        return {
            "id": f"clinical-{index:06d}",
            "messages": self.task.build_messages(body, to_target(record)),
            "meta": {
                "source": "synthetic",
                "generator": "clinical_notes",
                "difficulty": difficulty,
                "style": style,
                "has_pii": has_pii,
            },
        }


def generate_clinical_notes(num_examples: int, seed: int = 42, **params: Any) -> list[dict[str, Any]]:
    generator = ClinicalNoteGenerator(seed=seed, **params)
    return [generator.generate(i) for i in range(num_examples)]

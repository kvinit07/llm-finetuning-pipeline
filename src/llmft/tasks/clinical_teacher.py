"""LLM-teacher data generation for clinical extraction, with programmatic verification.

Template notes are precise but repetitive. A hosted teacher model (e.g. ``openai/gpt-oss-20b`` on Groq) writes
far more natural notes, but LLM-written data can't be trusted blindly. The recipe here keeps the label exact:

1. Sample a ground-truth record (the same sampler the template generator uses), plus hard negatives.
2. Ask the teacher to write a note that states exactly those facts in a requested style.
3. **Verify** the note against the record before accepting it. Every fact must be present; numbers must be
   exact; dose and frequency must sit next to the right drug; no unlisted drug, condition, allergen or vital may
   appear; unknown age, sex and smoking must stay unstated. Rejections are counted by reason for the dataset card.

Accepted notes are paired with the *sampled record* as the target, so labels stay correct by construction.
Verification checks content, not framing: it cannot prove that a family-history condition was not phrased as the
patient's own, which is why the teacher prompt is explicit about it.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from llmft.config import RemoteSettings
from llmft.tasks.clinical import ClinicalExtractionTask, to_target
from llmft.tasks.clinical_synth import (
    ALLERGENS,
    COMPLAINTS,
    CONDITIONS,
    DRUGS,
    RELATIVES,
    ClinicalNoteGenerator,
)
from llmft.utils import get_logger

log = get_logger("teacher")

TEACHER_SYSTEM = (
    "You are a clinician writing realistic, de-identified documentation for a machine-learning training set. "
    "Follow the provided facts exactly and never add facts that were not provided."
)
STYLE_GUIDE = {
    "narrative": "a narrative outpatient progress note (one or two short paragraphs)",
    "soap": "a SOAP note with S:, O: and A/P: sections",
    "bullet": "a problem-oriented note with short headings and bullet points",
    "triage": "a terse emergency-department triage note in telegraphic shorthand",
}

CONDITION_SYNONYMS: dict[str, list[str]] = {
    name: sorted(set(surfaces) | extra)
    for name, surfaces in CONDITIONS.items()
    for extra in [
        {
            "hypertension": {"HTN"},
            "type 2 diabetes mellitus": {
                "type 2 diabetes",
                "type II diabetes",
                "diabetes mellitus type 2",
                "T2DM",
                "DM2",
                "DMII",
                "DM II",
                "type 2 DM",
                "T2D",
                "NIDDM",
            },
            "hyperlipidemia": {"hypercholesterolemia"},
            "coronary artery disease": {"coronary disease"},
            "atrial fibrillation": {"afib", "a fib", "AF"},
            "congestive heart failure": {"HFrEF", "HFpEF"},
            "chronic kidney disease": {"chronic renal insufficiency"},
            "gastroesophageal reflux disease": {"reflux"},
            "osteoarthritis": {"DJD"},
        }.get(name, set())
    ]
}
COMPLAINT_SYNONYMS: dict[str, list[str]] = {
    name: sorted({name, *surfaces, *extra})
    for name, (_, surfaces) in COMPLAINTS.items()
    for extra in [
        {
            "chest pain": {"chest pressure"},
            "shortness of breath": {"short of breath", "breathlessness"},
            "headache": {"head pain"},
            "abdominal pain": {"belly pain", "abdominal discomfort"},
            "dizziness": {"dizzy", "lightheaded"},
            "fatigue": {"tired", "tiredness", "exhaustion"},
            "back pain": {"lumbar pain"},
            "fever": {"febrile"},
            "palpitations": {"heart racing", "fluttering"},
            "joint pain": {"arthralgia", "joint aches"},
            "medication refill": {"refill"},
            "follow-up visit": {"follow-up", "follow up", "followup", "routine visit", "check-up", "checkup"},
        }.get(name, set())
    ]
}
DRUG_SYNONYMS: dict[str, list[str]] = {
    d.generic: sorted(
        {
            d.generic,
            *d.brands,
            *{"insulin glargine": {"glargine"}, "vitamin d3": {"vitamin D", "vit D", "vitamin D3"}}.get(
                d.generic, set()
            ),
        }
    )
    for d in DRUGS
}
ALLERGEN_SYNONYMS: dict[str, list[str]] = {
    name: sorted(
        {
            name,
            *surfaces,
            *{
                "penicillin": {"penicillins"},
                "sulfonamides": {"sulfonamide"},
                "ibuprofen": {"Advil"},
                "peanuts": {"peanut"},
                "iodinated contrast": {"contrast dye", "IV contrast"},
            }.get(name, set()),
        }
    )
    for name, surfaces in ALLERGENS.items()
}
FREQUENCY_SYNONYMS: dict[str, list[str]] = {
    "once daily": [
        "once daily",
        "daily",
        "qd",
        "q.d.",
        "once a day",
        "every day",
        "every morning",
        "qam",
        "each morning",
        "in the morning",
        "qday",
        "once-daily",
    ],
    "twice daily": [
        "twice daily",
        "bid",
        "b.i.d.",
        "twice a day",
        "2x/day",
        "2x daily",
        "two times daily",
        "two times a day",
        "every 12 hours",
        "q12h",
    ],
    "three times daily": [
        "three times daily",
        "tid",
        "t.i.d.",
        "three times a day",
        "3x/day",
        "3x daily",
        "every 8 hours",
        "q8h",
    ],
    "at bedtime": [
        "at bedtime",
        "qhs",
        "q.h.s.",
        "nightly",
        "every night",
        "before bed",
        "at night",
        "each night",
    ],
    "as needed": ["as needed", "prn", "p.r.n.", "as necessary", "when needed"],
    "every 6 hours": ["every 6 hours", "q6h", "every six hours", "every 6 hrs", "q6hr"],
}
SMOKING_KEYWORDS = {
    "current": [
        "current smoker",
        "currently smokes",
        "smokes",
        "ppd",
        "pack per day",
        "packs per day",
        "active tobacco",
        "cigarettes daily",
        "active smoker",
    ],
    "former": [
        "former smoker",
        "ex-smoker",
        "quit smoking",
        "quit tobacco",
        "quit in",
        "previously smoked",
        "remote tobacco",
        "remote smoking",
        "stopped smoking",
        "former tobacco",
    ],
    "never": [
        "never smok",
        "nonsmoker",
        "non-smoker",
        "denies tobacco",
        "denies smoking",
        "no tobacco",
        "no history of tobacco",
        "no history of smoking",
        "never used tobacco",
        "lifelong nonsmoker",
    ],
}
_SMOKING_ANY = re.compile(r"smok|tobacco|cigarette|\bppd\b|vap(e|ing)", re.I)
_VITAL_MENTIONS = {
    "blood_pressure": re.compile(r"\b(BP|blood pressure)\b[:\s]*(of\s*)?\d", re.I),
    "heart_rate": re.compile(r"\b(HR|pulse|heart rate)\b[:\s]*(of\s*)?\d|\d\s*bpm\b", re.I),
    "temperature_f": re.compile(r"\b(T|temp|temperature)\b[:\s]*(of\s*)?\d", re.I),
    "spo2": re.compile(r"\b(SpO2|O2 sat|sat|saturation|oxygen saturation|pulse ox)\b[:\s]*(of\s*)?\d", re.I),
}
_VITAL_LABELS = {
    "heart_rate": r"(?:HR|pulse|heart rate|P)",
    "temperature_f": r"(?:T|temp|temperature|febrile to)",
    "spo2": r"(?:SpO2|O2 sat|sat|saturation|oxygen saturation|pulse ox)",
}
_AGE_WORDS = r"(?:years?[- ]old|yrs?[- ]old|y/?o\b|yo\b|y\.o\.)"
_AGE_MENTION = re.compile(rf"\b\d{{1,3}}\s*-?\s*{_AGE_WORDS}|\baged?\s*:?\s*\d", re.I)
_SEX_WORDS = {
    "male": re.compile(r"\b(male|man|gentleman|he|him|his)\b", re.I),
    "female": re.compile(r"\b(female|woman|lady|she|her|hers)\b", re.I),
}
_DOSE_PATTERN = re.compile(r"\d+(?:\.\d+)?\s*(?:mg|mcg|units?|puffs?|g)\b", re.I)


def _pattern(phrases: list[str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9])(?:{alternatives})(?![A-Za-z0-9])", re.I)


def _has_number(text: str, value: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(value)}(?!\d)", text) is not None


def _age_stated(text: str, age: int) -> bool:
    return bool(
        re.search(rf"(?<!\d){age}\s*-?\s*(?:{_AGE_WORDS}|[MF]\b|year)", text, re.I)
        or re.search(rf"\baged?\s*:?\s*{age}(?!\d)", text, re.I)
    )


def _vital_stated(text: str, vital: str, value: str) -> bool:
    if vital == "blood_pressure":
        return _has_number(text, value)
    number = rf"(?<![\d.]){re.escape(value)}(?!\d)"
    near_label = re.search(rf"\b{_VITAL_LABELS[vital]}\b\D{{0,20}}{number}", text, re.I)
    unit = {"heart_rate": r"\s*bpm\b", "temperature_f": r"\s*°?\s*F\b", "spo2": r"\s*%"}[vital]
    return bool(near_label or re.search(number + unit, text, re.I))


_DRUG_PATTERNS = {name: _pattern(s) for name, s in DRUG_SYNONYMS.items()}
_CONDITION_PATTERNS = {name: _pattern(s) for name, s in CONDITION_SYNONYMS.items()}
_ALLERGEN_PATTERNS = {name: _pattern(s) for name, s in ALLERGEN_SYNONYMS.items()}
_FREQUENCY_PATTERNS = {name: _pattern(s) for name, s in FREQUENCY_SYNONYMS.items()}


@dataclass
class TeacherJob:
    index: int
    record: dict[str, Any]
    difficulty: str
    style: str
    days: int
    distractors: dict[str, Any] = field(default_factory=dict)
    messages: list[dict[str, str]] = field(default_factory=list)


# ------------------------------------------------------------------------------------------- prompting


def _fact_lines(job: TeacherJob) -> list[str]:
    r = job.record
    age = f"{r['age']}-year-old" if r["age"] is not None else "age NOT stated (do not mention age)"
    sex = r["sex"] or "sex NOT stated (avoid gendered words and he/she pronouns)"
    kind = COMPLAINTS[r["chief_complaint"]][0]
    complaint = r["chief_complaint"] + (f" for {job.days} days" if kind == "symptom" else "")
    lines = [
        f"- Patient: {age}, {sex}",
        f"- Reason for visit: {complaint}",
        f"- Active conditions: {'; '.join(r['conditions']) or 'none (state no significant history)'}",
    ]
    if r["medications"]:
        lines.append(
            "- Current medications (write each dose and frequency exactly as given; when a value is "
            "'not stated', do not mention one):"
        )
        lines += [
            f"  - {m['name']}: dose {m['dose'] or 'not stated'}, frequency {m['frequency'] or 'not stated'}"
            for m in r["medications"]
        ]
    else:
        lines.append("- Current medications: none")
    lines.append(
        f"- Allergies: {'; '.join(r['allergies'])}"
        if r["allergies"]
        else "- Allergies: no known drug allergies (say so, or leave allergies out)"
    )
    v = r["vitals"]
    vitals = [
        f"BP {v['blood_pressure']}" if v["blood_pressure"] else "",
        f"HR {v['heart_rate']}" if v["heart_rate"] is not None else "",
        f"temperature {v['temperature_f']:.1f} F" if v["temperature_f"] is not None else "",
        f"SpO2 {v['spo2']}%" if v["spo2"] is not None else "",
    ]
    vitals = [x for x in vitals if x]
    lines.append(
        f"- Vital signs (report only these, with exactly these values): {', '.join(vitals)}"
        if vitals
        else "- Vital signs: none recorded (do not report any)"
    )
    lines.append(
        f"- Smoking: {r['smoking_status']} smoker"
        if r["smoking_status"]
        else "- Smoking: do NOT mention smoking or tobacco"
    )
    return lines


def _demographics_instruction(record: dict[str, Any]) -> str:
    age, sex = record["age"], record["sex"]
    if age is not None and sex is not None:
        return f"Open the note with the patient's age and sex (e.g. '{age}-year-old {sex}' or '{age} y/o {sex[0].upper()}')."
    if age is not None:
        return f"Open the note with the patient's age ('{age}-year-old patient') and do not reveal the sex."
    if sex is not None:
        return f"Open the note by stating the patient is {sex}, without giving an age."
    return "Do not state the patient's age or sex anywhere."


def build_teacher_messages(job: TeacherJob) -> list[dict[str, str]]:
    shorthand = (
        "plain clinical English with full terms; avoid abbreviations and brand names"
        if job.difficulty == "easy"
        else "typical clinician shorthand: abbreviations (e.g. HTN, DM2, BID, PRN, NKDA), brand names where "
        "natural (e.g. Lipitor) and terse phrasing"
    )
    parts = [
        f"Write {STYLE_GUIDE[job.style]}.",
        f"Writing style: {shorthand}.",
        _demographics_instruction(job.record),
        "",
        "Facts (use ALL of them; add no other diagnoses, medications, allergies, vital signs or smoking "
        "details):",
        *_fact_lines(job),
    ]
    if job.distractors:
        d = job.distractors
        relative, condition = d["family"]
        parts += [
            "",
            "Also mention these, making it clear they are NOT the patient's active problems or current "
            "medications:",
            f"- family history: {relative} has {condition}",
            f"- the patient denies any history of {d['negated']}",
            f"- {d['discontinued']} was discontinued in the past",
        ]
    parts += [
        "",
        "Length: 60-180 words. Output only the note text: no title, no patient name, no dates, no "
        "identifiers, no commentary.",
    ]
    return [{"role": "system", "content": TEACHER_SYSTEM}, {"role": "user", "content": "\n".join(parts)}]


# ----------------------------------------------------------------------------------------- verification


_PRE_DOSE = re.compile(r"(\d+(?:\.\d+)?\s*(?:mg|mcg|units?|puffs?)\s*(?:of\s+)?)$", re.I)


def _medication_windows(text: str, name: str) -> list[tuple[str, str]]:
    """``(pre, post)`` context for each mention of a drug.

    ``pre`` is a dose phrase written immediately before the name ("500 mg of metformin"), else empty. ``post`` runs
    to the next drug mention, newline or 100 characters, so another drug's dose or frequency is never attributed.
    """
    starts = sorted(m.start() for p in _DRUG_PATTERNS.values() for m in p.finditer(text))
    windows = []
    for match in _DRUG_PATTERNS[name].finditer(text):
        pre = _PRE_DOSE.search(text[max(0, match.start() - 30) : match.start()])
        end = min([s for s in starts if s > match.start()] + [match.start() + 100])
        newline = text.find("\n", match.end())
        windows.append(
            (pre.group(1) if pre else "", text[match.start() : min(end, newline) if newline != -1 else end])
        )
    return windows


def _frequency_ok(window: str, expected: str | None) -> bool:
    if expected is None:
        return not any(p.search(window) for p in _FREQUENCY_PATTERNS.values())
    found = list(_FREQUENCY_PATTERNS[expected].finditer(window))
    if not found:
        return False
    remainder = window
    for match in found:  # blank out the expected phrase so "daily" inside "twice daily" isn't a conflict
        remainder = (
            remainder[: match.start()] + " " * (match.end() - match.start()) + remainder[match.end() :]
        )
    return not any(p.search(remainder) for name, p in _FREQUENCY_PATTERNS.items() if name != expected)


def _dose_ok(window: str, dose: str | None) -> bool:
    if dose is None:
        return _DOSE_PATTERN.search(window) is None
    number = dose.split(" ", 1)[0]
    candidates = [number, number.replace("000", ",000") if number.endswith("000") else number]
    if number == "2":
        candidates.append("two")
    return any(
        _has_number(window, c) if c[0].isdigit() else re.search(rf"\b{c}\b", window, re.I) for c in candidates
    )


def verify_note(note: str, record: dict[str, Any], distractors: dict[str, Any] | None = None) -> list[str]:
    """Return the reasons a teacher-written note is unusable (empty list = accepted)."""
    problems: list[str] = []
    distractors = distractors or {}
    words = len(note.split())
    if not 12 <= words <= 350:
        problems.append(f"length: {words} words")

    age, sex = record["age"], record["sex"]
    if age is not None and not _age_stated(note, age):
        problems.append("age_missing")
    if age is None and _AGE_MENTION.search(note):
        problems.append("age_hallucinated")
    if sex is None and any(p.search(note) for p in _SEX_WORDS.values()):
        problems.append("sex_hallucinated")
    if sex is not None:
        letter = "M" if sex == "male" else "F"
        own = _SEX_WORDS[sex].search(note) or (
            age is not None and re.search(rf"(?<!\d){age}\s*-?\s*(?:y/?o|yo|y\.o\.)?\s*{letter}\b", note)
        )
        other = _SEX_WORDS["female" if sex == "male" else "male"].search(note)
        if not own:
            problems.append("sex_missing")
        if other:
            problems.append("sex_contradicted")

    if not _pattern(COMPLAINT_SYNONYMS[record["chief_complaint"]]).search(note):
        problems.append("complaint_missing")

    allowed_conditions = set(record["conditions"])
    if distractors:
        allowed_conditions |= {distractors["family"][1], distractors["negated"]}
    for condition in record["conditions"]:
        if not _CONDITION_PATTERNS[condition].search(note):
            problems.append(f"condition_missing: {condition}")
    for condition, pattern in _CONDITION_PATTERNS.items():
        if condition not in allowed_conditions and pattern.search(note):
            problems.append(f"condition_hallucinated: {condition}")

    allowed_drugs = {m["name"] for m in record["medications"]} | (
        {distractors["discontinued"]} if distractors else set()
    )
    for med in record["medications"]:
        windows = _medication_windows(note, med["name"])
        if not windows:
            problems.append(f"medication_missing: {med['name']}")
        elif not any(_dose_ok(pre + post, med["dose"]) for pre, post in windows):
            problems.append(f"dose_mismatch: {med['name']}")
        elif not any(_frequency_ok(post, med["frequency"]) for _, post in windows):
            problems.append(f"frequency_mismatch: {med['name']}")
    for drug, pattern in _DRUG_PATTERNS.items():
        if drug not in allowed_drugs and pattern.search(note):
            problems.append(f"medication_hallucinated: {drug}")

    for allergen, pattern in _ALLERGEN_PATTERNS.items():
        present = pattern.search(note) is not None
        if allergen in record["allergies"] and not present:
            problems.append(f"allergy_missing: {allergen}")
        if allergen not in record["allergies"] and present:
            problems.append(f"allergy_hallucinated: {allergen}")

    vitals = record["vitals"]
    expected_values = {
        "blood_pressure": vitals["blood_pressure"],
        "heart_rate": None if vitals["heart_rate"] is None else str(vitals["heart_rate"]),
        "temperature_f": None if vitals["temperature_f"] is None else f"{vitals['temperature_f']:.1f}",
        "spo2": None if vitals["spo2"] is None else str(vitals["spo2"]),
    }
    for vital, value in expected_values.items():
        if value is None:
            if _VITAL_MENTIONS[vital].search(note):
                problems.append(f"vital_hallucinated: {vital}")
        elif not (
            _vital_stated(note, vital, value)
            or (vital == "temperature_f" and value.endswith(".0") and _vital_stated(note, vital, value[:-2]))
        ):
            problems.append(f"vital_missing: {vital}")

    status, lowered = record["smoking_status"], note.lower()
    if status is None:
        if _SMOKING_ANY.search(note):
            problems.append("smoking_hallucinated")
    else:
        if not any(k in lowered for k in SMOKING_KEYWORDS[status]):
            problems.append("smoking_missing")
        if any(k in lowered for s, kws in SMOKING_KEYWORDS.items() if s != status for k in kws):
            problems.append("smoking_contradicted")

    if distractors:
        missing = [
            name
            for name, found in (
                ("family_history", _CONDITION_PATTERNS[distractors["family"][1]].search(note)),
                ("negated_condition", _CONDITION_PATTERNS[distractors["negated"]].search(note)),
                ("discontinued_drug", _DRUG_PATTERNS[distractors["discontinued"]].search(note)),
            )
            if not found
        ]
        problems += [f"distractor_missing: {m}" for m in missing]
    return problems


# ------------------------------------------------------------------------------------------- generation


def _sample_distractors(rng: random.Random, record: dict[str, Any]) -> dict[str, Any]:
    others = [c for c in CONDITIONS if c not in record["conditions"]]
    rng.shuffle(others)
    current = {m["name"] for m in record["medications"]}
    stopped = [d.generic for d in DRUGS if d.generic not in current]
    return {
        "family": (rng.choice(RELATIVES), others[0]),
        "negated": others[1],
        "discontinued": rng.choice(stopped),
    }


def make_jobs(start: int, count: int, generator: ClinicalNoteGenerator) -> list[TeacherJob]:
    rng = generator.rng
    jobs = []
    for index in range(start, start + count):
        difficulty = rng.choices(
            list(generator.difficulty_mix), weights=list(generator.difficulty_mix.values())
        )[0]
        record = generator._sample_record(difficulty)
        style = rng.choice(list(STYLE_GUIDE) if difficulty != "easy" else ["narrative", "bullet"])
        job = TeacherJob(
            index,
            record,
            difficulty,
            style,
            rng.randint(1, 14),
            _sample_distractors(rng, record) if difficulty == "hard" else {},
        )
        job.messages = build_teacher_messages(job)
        jobs.append(job)
    return jobs


def _call_teacher(client: Any, jobs: list[TeacherJob], seed: int) -> list[Any]:
    return client.complete_many(
        [j.messages for j in jobs], cache_tags=[f"teacher-{seed}-{j.index}" for j in jobs]
    )


def generate_with_teacher(
    num_examples: int,
    seed: int = 42,
    teacher: RemoteSettings | None = None,
    difficulty_mix: dict[str, float] | None = None,
    oversample: float = 1.3,
    max_rounds: int = 4,
    **_: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate ``num_examples`` verified teacher-written notes (or as many as the round budget allows)."""
    from llmft.remote import RemoteChatClient

    client = RemoteChatClient(teacher or RemoteSettings(temperature=0.8))
    generator = ClinicalNoteGenerator(seed=seed, difficulty_mix=difficulty_mix, pii_rate=0.0)
    task = ClinicalExtractionTask()
    accepted: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    attempts, next_index = 0, 0
    for round_no in range(max_rounds):
        needed = num_examples - len(accepted)
        if needed <= 0:
            break
        jobs = make_jobs(
            next_index, math.ceil(needed * oversample) if round_no == 0 else needed * 2, generator
        )
        next_index += len(jobs)
        log.info("teacher round %d: %d requests to %s", round_no + 1, len(jobs), client.name)
        accepted_before = len(accepted)
        for job, output in zip(jobs, _call_teacher(client, jobs, seed), strict=True):
            attempts += 1
            if output.finish_reason != "stop":
                reasons[f"finish_{output.finish_reason}"] += 1
                continue
            problems = verify_note(output.text, job.record, job.distractors)
            if problems:
                reasons.update({p.split(":")[0] for p in problems})
                continue
            accepted.append(
                {
                    "id": f"teacher-{job.index:06d}",
                    "messages": task.build_messages(output.text, to_target(job.record)),
                    "meta": {
                        "source": "llm_synthetic",
                        "teacher": client.name,
                        "difficulty": job.difficulty,
                        "style": job.style,
                    },
                }
            )
            if len(accepted) == num_examples:
                break
        if len(accepted) == accepted_before and len(jobs) >= 10:
            log.warning("teacher produced no usable notes this round; stopping to avoid wasting requests")
            break
    stats = {
        "teacher": client.name,
        "requested": num_examples,
        "attempts": attempts,
        "accepted": len(accepted),
        "acceptance_rate": round(len(accepted) / attempts, 3) if attempts else 0.0,
        "rejection_reasons": dict(reasons.most_common()),
        "usage": {k: round(v, 1) for k, v in client.usage.items()},
    }
    log.info("teacher accepted %d/%d notes (%.0f%%)", len(accepted), attempts, 100 * stats["acceptance_rate"])
    return accepted, stats

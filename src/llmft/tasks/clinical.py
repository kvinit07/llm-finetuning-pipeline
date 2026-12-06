"""Clinical note -> structured JSON extraction task (schema, prompt and scoring)."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from llmft.tasks.base import Task

GROUPS = (
    "demographics",
    "chief_complaint",
    "conditions",
    "medications",
    "allergies",
    "vitals",
    "smoking_status",
)


class Medication(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    dose: str | None
    frequency: str | None


class Vitals(BaseModel):
    model_config = ConfigDict(extra="forbid")
    blood_pressure: str | None
    heart_rate: int | None
    temperature_f: float | None
    spo2: int | None


class ClinicalRecord(BaseModel):
    """The output contract. Every key is required (nullable), extra keys are rejected."""

    model_config = ConfigDict(extra="forbid")
    age: int | None
    sex: Literal["male", "female"] | None
    chief_complaint: str | None
    conditions: list[str]
    medications: list[Medication]
    allergies: list[str]
    vitals: Vitals
    smoking_status: Literal["current", "former", "never"] | None


SYSTEM_PROMPT = (
    "You are a clinical information extraction engine. Read the clinical note and return ONLY a JSON object "
    "with exactly these keys:\n"
    '{"age": int|null, "sex": "male"|"female"|null, "chief_complaint": str|null, "conditions": [str], '
    '"medications": [{"name": str, "dose": str|null, "frequency": str|null}], "allergies": [str], '
    '"vitals": {"blood_pressure": "SYS/DIA"|null, "heart_rate": int|null, "temperature_f": float|null, '
    '"spo2": int|null}, "smoking_status": "current"|"former"|"never"|null}\n'
    "Rules: include only the patient's active conditions and current medications (exclude family history, "
    "negated findings and discontinued drugs); use full lowercase condition names (e.g. HTN -> hypertension) "
    'and lowercase generic drug names (e.g. Lipitor -> atorvastatin); write doses like "500 mg" and '
    'frequencies like "twice daily"; allergies are lowercase substances ([] if none known); use a short '
    "lowercase chief complaint; use null when a value is not stated."
)


def to_target(record: Mapping[str, Any]) -> str:
    """Canonical serialisation used as the training target."""
    return json.dumps(ClinicalRecord.model_validate(record).model_dump(), ensure_ascii=False)


# ------------------------------------------------------------------------------------------ parsing

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> tuple[Any | None, str | None]:
    """Best-effort JSON extraction from raw model output (handles code fences and leading chatter)."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    candidates.append(text.strip())
    error = "no JSON object found"
    for candidate in candidates:
        try:
            return json.loads(candidate), None
        except json.JSONDecodeError as exc:
            error = f"invalid JSON: {exc.msg}"
    return None, error


def _norm_text(value: Any) -> str | None:
    if value is None or isinstance(value, (dict, list)):
        return None
    text = re.sub(r"\s+", " ", str(value).strip().lower()).rstrip(".").strip()
    return text or None


def _norm_dose(value: Any) -> str | None:
    text = _norm_text(value)
    return re.sub(r"(\d)\s*([a-z])", r"\1 \2", text) if text else None


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(match.group()) if match else None


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def record_facts(obj: Any) -> set[tuple[str, str, str]]:
    """Flatten a (possibly malformed) record into ``(group, key, value)`` facts for set-based scoring.

    Medications contribute one fact for the name plus one each for dose and frequency, so a model that
    gets the drug right but the dose wrong still earns partial credit.
    """
    facts: set[tuple[str, str, str]] = set()
    if not isinstance(obj, Mapping):
        return facts
    if (age := _number(obj.get("age"))) is not None:
        facts.add(("demographics", "age", str(round(age))))
    if sex := _norm_text(obj.get("sex")):
        facts.add(("demographics", "sex", sex))
    if complaint := _norm_text(obj.get("chief_complaint")):
        facts.add(("chief_complaint", "chief_complaint", complaint))
    for condition in _as_list(obj.get("conditions")):
        if name := _norm_text(condition):
            facts.add(("conditions", "condition", name))
    for med in _as_list(obj.get("medications")):
        if isinstance(med, Mapping):
            name = _norm_text(med.get("name"))
            if not name:
                continue
            facts.add(("medications", "name", name))
            if dose := _norm_dose(med.get("dose")):
                facts.add(("medications", f"{name}.dose", dose))
            if frequency := _norm_text(med.get("frequency")):
                facts.add(("medications", f"{name}.frequency", frequency))
        elif name := _norm_text(med):
            facts.add(("medications", "name", name))
    for allergy in _as_list(obj.get("allergies")):
        if name := _norm_text(allergy):
            facts.add(("allergies", "allergy", name))
    vitals = obj.get("vitals") if isinstance(obj.get("vitals"), Mapping) else {}
    if (bp := re.search(r"(\d{2,3})\s*/\s*(\d{2,3})", str(vitals.get("blood_pressure") or ""))) is not None:
        facts.add(("vitals", "blood_pressure", f"{bp.group(1)}/{bp.group(2)}"))
    if (hr := _number(vitals.get("heart_rate"))) is not None:
        facts.add(("vitals", "heart_rate", str(round(hr))))
    if (temp := _number(vitals.get("temperature_f"))) is not None:
        facts.add(("vitals", "temperature_f", f"{temp:.1f}"))
    if (spo2 := _number(vitals.get("spo2"))) is not None:
        facts.add(("vitals", "spo2", str(round(spo2))))
    if smoking := _norm_text(obj.get("smoking_status")):
        facts.add(("smoking_status", "smoking_status", smoking))
    return facts


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else (1.0 if fp == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


class ClinicalExtractionTask(Task):
    name = "clinical_extraction"
    headline_metric = "f1"
    system_prompt = SYSTEM_PROMPT

    def format_user(self, text: str) -> str:
        return f"Clinical note:\n{text}"

    def score(self, prediction: str, reference: str) -> dict[str, Any]:
        gold_obj, gold_error = extract_json(reference)
        if gold_error:
            raise ValueError(f"reference is not valid JSON: {gold_error}")
        pred_obj, error = extract_json(prediction)
        schema_valid = False
        if pred_obj is not None:
            try:
                ClinicalRecord.model_validate(pred_obj)
                schema_valid = True
            except ValidationError as exc:
                error = f"schema: {exc.errors()[0]['loc']} {exc.errors()[0]['msg']}"
        gold, pred = record_facts(gold_obj), record_facts(pred_obj)
        counts = {
            group: [
                len({f for f in pred & gold if f[0] == group}),
                len({f for f in pred - gold if f[0] == group}),
                len({f for f in gold - pred if f[0] == group}),
            ]
            for group in GROUPS
        }
        return {
            "json_valid": pred_obj is not None and isinstance(pred_obj, Mapping),
            "schema_valid": schema_valid,
            "exact_match": pred_obj is not None and pred == gold,
            "counts": counts,
            "missing": sorted("|".join(f) for f in gold - pred),
            "extra": sorted("|".join(f) for f in pred - gold),
            "error": error,
        }

    def aggregate(self, scores: list[dict[str, Any]]) -> dict[str, float]:
        n = len(scores)
        if n == 0:
            return {"n": 0}
        metrics: dict[str, float] = {
            "n": n,
            "json_valid": sum(s["json_valid"] for s in scores) / n,
            "schema_valid": sum(s["schema_valid"] for s in scores) / n,
            "exact_match": sum(s["exact_match"] for s in scores) / n,
        }
        total = [0, 0, 0]
        for group in GROUPS:
            tp = sum(s["counts"][group][0] for s in scores)
            fp = sum(s["counts"][group][1] for s in scores)
            fn = sum(s["counts"][group][2] for s in scores)
            total = [total[0] + tp, total[1] + fp, total[2] + fn]
            metrics[f"f1_{group}"] = _prf(tp, fp, fn)[2]
        metrics["precision"], metrics["recall"], metrics["f1"] = _prf(*total)
        return metrics

    def label_stats(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        conditions: Counter[str] = Counter()
        meds: Counter[str] = Counter()
        n_cond, n_meds, no_allergy = [], [], 0
        for record in records:
            obj, _ = extract_json(record["messages"][-1]["content"])
            if not isinstance(obj, Mapping):
                continue
            conditions.update(obj.get("conditions", []))
            meds.update(m.get("name") for m in obj.get("medications", []) if isinstance(m, Mapping))
            n_cond.append(len(obj.get("conditions", [])))
            n_meds.append(len(obj.get("medications", [])))
            no_allergy += not obj.get("allergies")
        n = max(len(n_cond), 1)
        return {
            "avg_conditions": round(sum(n_cond) / n, 2),
            "avg_medications": round(sum(n_meds) / n, 2),
            "pct_no_allergies": round(100 * no_allergy / n, 1),
            "top_conditions": conditions.most_common(8),
            "top_medications": meds.most_common(8),
        }

import json

import pytest

from llmft.tasks import get_task
from llmft.tasks.clinical import extract_json, record_facts
from llmft.tasks.generic import rouge_l, token_f1

GOLD = {
    "age": 58,
    "sex": "male",
    "chief_complaint": "chest pain",
    "conditions": ["hypertension", "type 2 diabetes mellitus"],
    "medications": [{"name": "metformin", "dose": "500 mg", "frequency": "twice daily"}],
    "allergies": [],
    "vitals": {"blood_pressure": "150/92", "heart_rate": 88, "temperature_f": 98.6, "spo2": None},
    "smoking_status": "former",
}
REF = json.dumps(GOLD)
task = get_task("clinical_extraction")


def _with(**changes):
    return json.dumps({**GOLD, **changes})


def test_perfect_prediction_scores_one():
    score = task.score(REF, REF)
    assert score["json_valid"] and score["schema_valid"] and score["exact_match"]
    metrics = task.aggregate([score])
    assert metrics["f1"] == metrics["exact_match"] == 1.0


def test_json_is_recovered_from_chatty_or_fenced_output():
    for wrapped in (f"Sure! Here is the record:\n```json\n{REF}\n```", f"Output: {REF} Hope this helps."):
        assert task.score(wrapped, REF)["exact_match"]


def test_formatting_differences_are_normalised():
    variant = _with(
        sex="Male",
        vitals={**GOLD["vitals"], "temperature_f": "98.6", "heart_rate": "88"},
        medications=[{"name": "Metformin", "dose": "500mg", "frequency": "Twice daily."}],
    )
    assert task.score(variant, REF)["exact_match"]


def test_wrong_dose_gets_partial_credit():
    score = task.score(
        _with(medications=[{"name": "metformin", "dose": "1000 mg", "frequency": "twice daily"}]), REF
    )
    assert not score["exact_match"]
    tp, fp, fn = score["counts"]["medications"]
    assert (tp, fp, fn) == (2, 1, 1)  # name + frequency right, dose wrong


def test_hallucinated_condition_lowers_precision_only():
    score = task.score(_with(conditions=[*GOLD["conditions"], "asthma"]), REF)
    metrics = task.aggregate([score])
    assert metrics["recall"] == 1.0 and metrics["precision"] < 1.0
    assert "conditions|condition|asthma" in score["extra"]


def test_invalid_json_scores_zero_recall():
    score = task.score('{"age": 58, "sex": ', REF)
    assert not score["json_valid"] and score["error"].startswith("invalid JSON")
    assert task.aggregate([score])["recall"] == 0.0


def test_schema_violation_is_reported_but_facts_still_count():
    broken = dict(GOLD)
    broken.pop("allergies")
    score = task.score(json.dumps(broken), REF)
    assert score["json_valid"] and not score["schema_valid"] and score["error"].startswith("schema")
    assert score["exact_match"]  # no facts were lost: allergies was empty


def test_record_facts_handles_garbage_types():
    facts = record_facts(
        {
            "age": "unknown",
            "conditions": "hypertension",
            "medications": ["aspirin", {"dose": "1"}],
            "vitals": "n/a",
        }
    )
    assert facts == {("medications", "name", "aspirin")}
    assert extract_json("no json here") == (None, "invalid JSON: Expecting value")


def test_micro_f1_aggregates_counts_across_examples():
    perfect = task.score(REF, REF)
    empty = task.score("{}", REF)
    metrics = task.aggregate([perfect, empty])
    n_facts = sum(perfect["counts"][g][0] for g in perfect["counts"])
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == pytest.approx(n_facts / (2 * n_facts))


def test_generic_text_metrics():
    assert token_f1("The cat sat", "cat sat") == 1.0
    assert rouge_l("x b c d", "x c d") == pytest.approx(2 * 0.75 * 1.0 / 1.75)
    generic = get_task("generic_text")
    assert generic.aggregate([generic.score("Paris.", "paris")])["exact_match"] == 1.0

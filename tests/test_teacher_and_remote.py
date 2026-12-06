"""LLM teacher (dataset creation) and remote-model evaluation, fully offline.

The "remote" provider is this repo's own OpenAI-compatible server running in-process, so the exact client code
used against Groq is exercised end-to-end without network access or API keys.
"""

import functools
import json

import openai
import pytest
from fastapi.testclient import TestClient

import llmft.tasks.clinical_teacher as teacher
from llmft.config import DatasetBuildConfig, RemoteSettings, ServeConfig
from llmft.data.builder import build_dataset
from llmft.deploy.server import Engine, create_app
from llmft.eval.report import write_leaderboard
from llmft.eval.runner import evaluate
from llmft.inference import Generation, load_for_inference
from llmft.remote import RemoteChatClient, RemoteError
from llmft.tasks.clinical_synth import ClinicalNoteGenerator
from llmft.utils import load_env_file

RECORD = {
    "age": 58,
    "sex": "male",
    "chief_complaint": "chest pain",
    "conditions": ["hypertension", "type 2 diabetes mellitus"],
    "medications": [
        {"name": "metformin", "dose": "500 mg", "frequency": "twice daily"},
        {"name": "lisinopril", "dose": "10 mg", "frequency": "once daily"},
    ],
    "allergies": ["penicillin"],
    "vitals": {"blood_pressure": "150/92", "heart_rate": 88, "temperature_f": 98.6, "spo2": 97},
    "smoking_status": "former",
}
GOOD = (
    "58-year-old man presents with chest pain for 2 days. History of HTN and type 2 diabetes. Takes Glucophage "
    "500 mg BID and lisinopril 10 mg daily. Allergic to PCN (hives). Former smoker, quit in 2010. Vitals: "
    "BP 150/92, HR 88, T 98.6F, SpO2 97% on room air. Plan: continue current medications."
)
DISTRACTORS = {
    "family": ("father", "coronary artery disease"),
    "negated": "asthma",
    "discontinued": "simvastatin",
}


# ------------------------------------------------------------------------------------------ verification


def test_verifier_accepts_every_correct_template_note():
    gen = ClinicalNoteGenerator(seed=3, pii_rate=0.0)
    for difficulty in ("easy", "medium"):
        for _ in range(300):
            record = gen._sample_record(difficulty)
            note, _ = gen._render(record, difficulty)
            assert teacher.verify_note(note, record) == [], note


def test_verifier_accepts_a_faithful_teacher_note():
    assert teacher.verify_note(GOOD, RECORD) == []
    hard = (
        GOOD + " Family history of CAD in his father. Denies history of asthma. Simvastatin was discontinued."
    )
    assert teacher.verify_note(hard, RECORD, DISTRACTORS) == []


@pytest.mark.parametrize(
    ("note", "record_changes", "expected"),
    [
        (GOOD.replace("150/92", "140/90"), {}, "vital_missing: blood_pressure"),
        (GOOD + " Started aspirin 81 mg daily.", {}, "medication_hallucinated: aspirin"),
        (GOOD.replace("BID", "TID"), {}, "frequency_mismatch: metformin"),
        (GOOD.replace("500 mg", "850 mg"), {}, "dose_mismatch: metformin"),
        (GOOD.replace("HTN and ", ""), {}, "condition_missing: hypertension"),
        (GOOD + " Also has asthma.", {}, "condition_hallucinated: asthma"),
        (GOOD + " Sulfa allergy.", {}, "allergy_hallucinated: sulfonamides"),
        (GOOD.replace("Former smoker, quit in 2010. ", ""), {}, "smoking_missing"),
        (GOOD, {"smoking_status": None}, "smoking_hallucinated"),
        (GOOD, {"age": None}, "age_hallucinated"),
        (GOOD.replace("58-year-old man", "58-year-old woman"), {}, "sex_contradicted"),
        (GOOD.replace("HR 88, ", ""), {}, "vital_missing: heart_rate"),
    ],
)
def test_verifier_rejects_unfaithful_notes(note, record_changes, expected):
    assert expected in teacher.verify_note(note, {**RECORD, **record_changes})


def test_hard_notes_must_contain_their_distractors():
    problems = teacher.verify_note(GOOD, RECORD, DISTRACTORS)
    assert {p for p in problems if p.startswith("distractor_missing")} == {
        "distractor_missing: family_history",
        "distractor_missing: negated_condition",
        "distractor_missing: discontinued_drug",
    }


def test_teacher_prompt_states_every_fact():
    gen = ClinicalNoteGenerator(seed=0, pii_rate=0.0, difficulty_mix={"hard": 1.0})
    job = teacher.make_jobs(0, 1, gen)[0]
    prompt = job.messages[1]["content"]
    for med in job.record["medications"]:
        assert med["name"] in prompt
    assert job.distractors["discontinued"] in prompt and "NOT the patient's" in prompt


# ------------------------------------------------------------------------------------------- generation

FAKE_TEACHER = RemoteSettings(provider="local", model="fake-teacher", cache_dir=None)


def _template_teacher(client, jobs, seed):
    renderer = ClinicalNoteGenerator(seed=0, pii_rate=0.0)
    return [Generation(renderer._render(j.record, j.difficulty)[0], 10, 10, "stop") for j in jobs]


def test_teacher_generation_keeps_verified_notes_with_exact_labels(monkeypatch):
    monkeypatch.setattr(teacher, "_call_teacher", _template_teacher)
    records, stats = teacher.generate_with_teacher(
        12, seed=1, teacher=FAKE_TEACHER, difficulty_mix={"easy": 0.5, "medium": 0.5}
    )
    assert len(records) == 12 and stats["accepted"] == 12 and stats["acceptance_rate"] == 1.0
    target = json.loads(records[0]["messages"][-1]["content"])
    assert set(target) >= {"age", "conditions", "medications", "vitals"}
    assert records[0]["meta"]["source"] == "llm_synthetic"


def test_useless_teacher_is_stopped_early(monkeypatch):
    calls = []

    def garbage(client, jobs, seed):
        calls.append(len(jobs))
        return [Generation("lorem ipsum", 1, 1, "stop") for _ in jobs]

    monkeypatch.setattr(teacher, "_call_teacher", garbage)
    records, stats = teacher.generate_with_teacher(20, seed=1, teacher=FAKE_TEACHER)
    assert records == [] and len(calls) == 1 and stats["rejection_reasons"]["length"] == calls[0]


def test_dataset_build_reports_teacher_yield(monkeypatch, tmp_path):
    monkeypatch.setattr(teacher, "_call_teacher", _template_teacher)
    stats = build_dataset(
        DatasetBuildConfig(
            name="mixed",
            output_dir=tmp_path / "mixed",
            sources=[
                {"type": "synthetic", "generator": "clinical_notes", "num_examples": 40},
                {
                    "type": "llm_synthetic",
                    "generator": "clinical_notes",
                    "num_examples": 20,
                    "params": {"difficulty_mix": {"easy": 0.5, "medium": 0.5}},
                    "teacher": FAKE_TEACHER.model_dump(),
                },
            ],
        )
    )
    assert stats["sources"][1]["accepted"] == 20
    assert "teacher `local:fake-teacher`: 20/" in (tmp_path / "mixed" / "dataset_card.md").read_text()


# ---------------------------------------------------------------------------------------- remote models


@pytest.fixture(scope="module")
def served(overfit_run, tiny_models):
    run_dir = overfit_run("qwen")
    cfg = ServeConfig(
        base_model=str(tiny_models["qwen"]), adapters={"clinical": str(run_dir / "adapter")}, device="cpu"
    )
    lm = load_for_inference(cfg.base_model, cfg.adapters, device="cpu")
    with TestClient(create_app(Engine(lm, cfg))) as client:
        yield client


@pytest.fixture
def route_sdk_to(monkeypatch):
    def _route(client):
        monkeypatch.setattr(openai, "OpenAI", functools.partial(openai.OpenAI, http_client=client))

    return _route


def test_remote_evaluation_scores_an_api_model_like_a_local_one(
    served, route_sdk_to, overfit_dataset, tmp_path
):
    route_sdk_to(served)
    settings = RemoteSettings(
        provider="local", model="clinical", max_tokens=200, cache_dir=tmp_path / "cache"
    )
    report = evaluate(
        remote=settings, dataset_dir=overfit_dataset, output_dir=tmp_path / "eval" / "local" / "test"
    )
    assert report["model"] == "local:clinical" and report["method"] == "api"
    assert report["variants"]["zero_shot"]["metrics"]["f1"] == 1.0  # the served adapter memorised these notes
    assert report["usage"]["requests"] == 4
    again = evaluate(
        remote=settings, dataset_dir=overfit_dataset, output_dir=tmp_path / "eval" / "local" / "test"
    )
    assert (
        again["usage"].get("requests", 0) == 0 and again["usage"]["cache_hits"] == 4
    )  # re-runs cost nothing
    board = write_leaderboard([], tmp_path / "board.md", reference_root=tmp_path / "eval")
    assert "Reference models" in board and "local:clinical" in board


def test_configuration_errors_fail_fast(served, route_sdk_to, overfit_dataset, tmp_path, monkeypatch):
    route_sdk_to(served)
    with pytest.raises(RemoteError, match="NotFoundError"):
        evaluate(
            remote=RemoteSettings(provider="local", model="missing", cache_dir=None),
            dataset_dir=overfit_dataset,
            output_dir=tmp_path / "out",
        )
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RemoteError, match="GROQ_API_KEY"):
        RemoteChatClient(RemoteSettings(provider="groq"))


def test_env_file_loads_without_overriding_the_shell(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("# secrets\nexport LLMFT_T1=one\nLLMFT_T2='two'\nLLMFT_T3=file\n")
    monkeypatch.setenv("LLMFT_T3", "shell")
    for key in ("LLMFT_T1", "LLMFT_T2"):
        monkeypatch.delenv(key, raising=False)
    assert sorted(load_env_file(tmp_path / ".env")) == ["LLMFT_T1", "LLMFT_T2"]
    import os

    assert (os.environ["LLMFT_T1"], os.environ["LLMFT_T2"], os.environ["LLMFT_T3"]) == ("one", "two", "shell")
    for key in ("LLMFT_T1", "LLMFT_T2"):
        monkeypatch.delenv(key)


# ------------------------------------------------------------------------------------------ azure openai

AZURE_ENV = {
    "AZURE_OPENAI_ENDPOINT": "https://gateway.example/api/1.0",
    "OPENAI_API_VERSION": "2025-01-01-preview",
    "GPT_DEPLOYMENT_NAME": "gpt-test_2026-01-01",
    "HCP_AUTH_URL": "https://gateway.example/oauth2/token",
    "HCP_CLIENT_ID": "client-id",
    "HCP_CLIENT_SECRET": "client-secret",
    "HCP_AUTH_SCOPE": "https://gateway.example/.default",
    "AZURE_OPENAI_PROJECT_ID": "project-9",
}


@pytest.fixture
def azure_env(monkeypatch):
    for key in (
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_LLM_ENDPOINT",
        "AZURE_OPENAI_DEPLOYMENT",
        "OAUTH_TOKEN_URL",
        "OAUTH_CLIENT_ID",
        "OAUTH_CLIENT_SECRET",
        "OAUTH_SCOPE",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in AZURE_ENV.items():
        monkeypatch.setenv(key, value)


def test_azure_provider_uses_oauth_token_project_header_and_drops_unsupported_params(azure_env):
    import urllib.parse

    import httpx

    seen: dict = {"token_requests": 0, "chat": []}

    def gateway(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/oauth2/token"):
            seen["token_requests"] += 1
            form = dict(urllib.parse.parse_qsl(request.content.decode()))
            assert form == {
                "grant_type": "client_credentials",
                "client_id": "client-id",
                "client_secret": "client-secret",
                "scope": "https://gateway.example/.default",
            }
            return httpx.Response(200, json={"access_token": "token-123", "expires_in": 3600})
        body = json.loads(request.content)
        seen["chat"].append((str(request.url), request.headers, body))
        if "temperature" in body:  # what GPT-5-class deployments answer
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported value: 'temperature' does not support 0 with this model.",
                        "type": "invalid_request_error",
                        "param": "temperature",
                        "code": "unsupported_value",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    client = RemoteChatClient(
        RemoteSettings(provider="azure", temperature=0.0, cache_dir=None, concurrency=1),
        http_client=httpx.Client(transport=httpx.MockTransport(gateway)),
    )
    outputs = client.complete_many([[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]])
    assert [o.text for o in outputs] == ['{"ok": true}'] * 2 and client.name == "azure:gpt-test_2026-01-01"
    url, headers, body = seen["chat"][-1]
    assert url.startswith(
        "https://gateway.example/api/1.0/openai/deployments/gpt-test_2026-01-01/chat/completions"
    )
    assert "api-version=2025-01-01-preview" in url
    assert headers.get("authorization") == "Bearer token-123" and headers.get("x-project-id") == "project-9"
    assert "temperature" not in body and client._dropped == {"temperature"}
    assert seen["token_requests"] == 1  # cached across requests until close to expiry


def test_azure_provider_reports_missing_configuration(azure_env, monkeypatch):
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT")
    with pytest.raises(RemoteError, match="AZURE_OPENAI_ENDPOINT"):
        RemoteChatClient(RemoteSettings(provider="azure"))
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://gateway.example/api/1.0")
    monkeypatch.delenv("HCP_CLIENT_SECRET")
    with pytest.raises(RemoteError, match="OAuth client credentials"):
        RemoteChatClient(RemoteSettings(provider="azure"))


def test_verifier_reads_hyphenated_age_sex_shorthand():
    # seen in real teacher output: "27-y/o F to ED with chest pain ..."
    female = {**RECORD, "age": 27, "sex": "female"}
    assert "sex_missing" not in teacher.verify_note(GOOD.replace("58-year-old man", "27-y/o F"), female)

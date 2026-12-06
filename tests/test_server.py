import json

import pytest
from fastapi.testclient import TestClient

from llmft.config import ServeConfig
from llmft.deploy.server import Engine, create_app
from llmft.inference import load_for_inference
from llmft.utils import read_jsonl

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def client(overfit_run, tiny_models):
    run_dir = overfit_run("qwen")
    cfg = ServeConfig(
        base_model=str(tiny_models["qwen"]),
        adapters={"clinical": str(run_dir / "adapter")},
        device="cpu",
        default_max_tokens=200,
        max_input_tokens=2048,
        api_key_env="LLMFT_TEST_API_KEY",
    )
    lm = load_for_inference(cfg.base_model, cfg.adapters, device="cpu")
    with TestClient(create_app(Engine(lm, cfg))) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def example(overfit_dataset):
    return read_jsonl(overfit_dataset / "test.jsonl", limit=1)[0]


def _note(example) -> str:
    return example["messages"][1]["content"].removeprefix("Clinical note:\n")


def test_health_and_model_listing(client):
    assert client.get("/health").json()["models"] == ["base", "clinical"]
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["base", "clinical"]


def test_extract_returns_validated_record(client, example):
    body = client.post("/v1/extract", json={"note": _note(example)}).json()
    assert body["valid"] and body["errors"] == []
    assert body["record"] == json.loads(example["messages"][-1]["content"])
    assert body["usage"]["completion_tokens"] > 0


def test_chat_routes_between_adapter_and_base(client, example):
    payload = {"messages": example["messages"][:-1], "max_tokens": 200}
    tuned = client.post("/v1/chat/completions", json={**payload, "model": "clinical"}).json()
    base = client.post("/v1/chat/completions", json={**payload, "model": "base"}).json()
    assert tuned["object"] == "chat.completion" and tuned["choices"][0]["finish_reason"] == "stop"
    assert tuned["choices"][0]["message"]["content"] == example["messages"][-1]["content"]
    assert base["choices"][0]["message"]["content"] != tuned["choices"][0]["message"]["content"]
    usage = tuned["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_streaming_matches_non_streaming(client, example):
    payload = {"model": "clinical", "messages": example["messages"][:-1], "max_tokens": 200}
    expected = client.post("/v1/chat/completions", json=payload).json()["choices"][0]["message"]["content"]
    with client.stream("POST", "/v1/chat/completions", json={**payload, "stream": True}) as response:
        lines = [line for line in response.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text.strip() == expected
    assert (
        chunks[-1]["choices"][0]["finish_reason"] == "stop" and chunks[-1]["usage"]["completion_tokens"] > 0
    )


def test_openai_python_client_is_compatible(client, example):
    openai = pytest.importorskip("openai")
    sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="unused", http_client=client)
    response = sdk.chat.completions.create(
        model="clinical", messages=example["messages"][:-1], max_tokens=200
    )
    assert response.choices[0].message.content == example["messages"][-1]["content"]
    with pytest.raises(openai.NotFoundError):
        sdk.chat.completions.create(model="missing", messages=[{"role": "user", "content": "hi"}])


def test_errors_use_openai_envelope(client):
    missing = client.post(
        "/v1/chat/completions", json={"model": "nope", "messages": [{"role": "user", "content": "x"}]}
    )
    assert missing.status_code == 404 and missing.json()["error"]["type"] == "invalid_request_error"
    invalid = client.post("/v1/chat/completions", json={"messages": []})
    assert invalid.status_code == 400 and "messages" in invalid.json()["error"]["message"]
    too_long = client.post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "word " * 5000}]}
    )
    assert too_long.status_code == 400 and "limit" in too_long.json()["error"]["message"]


def test_api_key_is_enforced_when_configured(client, monkeypatch):
    monkeypatch.setenv("LLMFT_TEST_API_KEY", "s3cret")
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200  # liveness stays open for orchestrators


def test_concurrent_requests_never_cross_adapters(client, example):
    from concurrent.futures import ThreadPoolExecutor

    expected = example["messages"][-1]["content"]
    payload = {"messages": example["messages"][:-1], "max_tokens": 200}

    def call(i: int) -> tuple[str, str]:
        model = "clinical" if i % 2 == 0 else "base"
        if i % 3 == 0:
            with client.stream(
                "POST", "/v1/chat/completions", json={**payload, "model": model, "stream": True}
            ) as r:
                lines = [ln for ln in r.iter_lines() if ln.startswith("data: {")]
            text = "".join(json.loads(ln[6:])["choices"][0]["delta"].get("content", "") for ln in lines)
            return model, text.strip()
        body = client.post("/v1/chat/completions", json={**payload, "model": model}).json()
        return model, body["choices"][0]["message"]["content"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(call, range(12)))
    assert all(text == expected for model, text in results if model == "clinical")
    assert all(text != expected for model, text in results if model == "base")


def test_abandoned_stream_cancels_generation_and_releases_the_model(client, example):
    import time

    engine = client.app.state.engine
    conversation = [{"role": "user", "content": "hello"}]  # the tiny base never emits a stop token
    started = time.time()
    engine.generate("base", conversation, 1500, 0.0, 1.0)
    full_run = time.time() - started

    stream = engine.stream("base", conversation, 1500, 0.0, 1.0)
    started = time.time()
    assert isinstance(next(stream), str)
    stream.close()  # what the server does when the HTTP client disconnects
    assert time.time() - started < full_run / 2
    assert not engine.lock.locked()
    assert engine.generate("clinical", example["messages"][:-1], 200, 0.0, 1.0).finish_reason == "stop"


def test_metrics_and_ui(client):
    client.get("/v1/models")
    text = client.get("/metrics").text
    assert "llmft_requests_total" in text and "llmft_completion_tokens_total" in text
    assert '"clinical"' in client.get("/").text

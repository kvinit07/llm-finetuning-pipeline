"""OpenAI-compatible inference server with multi-adapter (multi-LoRA) routing.

One base model is loaded once; each fine-tuned adapter is exposed as its own ``model`` id and selected per
request, so several fine-tunes share one GPU. ``"base"`` always serves the untouched base model.

Endpoints: ``GET /health``, ``GET /v1/models``, ``POST /v1/chat/completions`` (incl. SSE streaming),
``POST /v1/extract`` (schema-validated clinical extraction), ``GET /metrics`` (Prometheus), ``GET /`` (demo UI).
"""

from __future__ import annotations

import hmac
import json
import os
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llmft.config import ServeConfig
from llmft.inference import Generation, Generator, LoadedModel, adapter_context, load_for_inference
from llmft.tasks import get_task
from llmft.tasks.clinical import ClinicalRecord, extract_json
from llmft.utils import get_logger

log = get_logger("server")

BASE_MODEL_ID = "base"


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")  # tolerate OpenAI fields we don't implement (n=1, user, ...)
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    stream: bool = False


class ExtractRequest(BaseModel):
    note: str = Field(min_length=1, max_length=20_000)
    model: str | None = None


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, int], int] = defaultdict(int)
        self.latency_sum: dict[str, float] = defaultdict(float)
        self.latency_count: dict[str, int] = defaultdict(int)
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def observe(self, endpoint: str, status: int, seconds: float, gen: Generation | None = None) -> None:
        with self._lock:
            self.requests[(endpoint, status)] += 1
            self.latency_sum[endpoint] += seconds
            self.latency_count[endpoint] += 1
            if gen is not None:
                self.prompt_tokens += gen.prompt_tokens
                self.completion_tokens += gen.completion_tokens

    def render(self) -> str:
        with self._lock:
            lines = [
                "# HELP llmft_requests_total Requests by endpoint and HTTP status.",
                "# TYPE llmft_requests_total counter",
            ]
            lines += [
                f'llmft_requests_total{{endpoint="{e}",status="{s}"}} {n}'
                for (e, s), n in sorted(self.requests.items())
            ]
            lines += [
                "# HELP llmft_request_latency_seconds Request latency.",
                "# TYPE llmft_request_latency_seconds summary",
            ]
            for endpoint in sorted(self.latency_count):
                lines.append(
                    f'llmft_request_latency_seconds_sum{{endpoint="{endpoint}"}} {self.latency_sum[endpoint]:.6f}'
                )
                lines.append(
                    f'llmft_request_latency_seconds_count{{endpoint="{endpoint}"}} {self.latency_count[endpoint]}'
                )
            lines += [
                "# TYPE llmft_prompt_tokens_total counter",
                f"llmft_prompt_tokens_total {self.prompt_tokens}",
                "# TYPE llmft_completion_tokens_total counter",
                f"llmft_completion_tokens_total {self.completion_tokens}",
            ]
            return "\n".join(lines) + "\n"


class Engine:
    """Thread-safe facade over the model: one generation at a time (adapter state is global to the model)."""

    def __init__(self, lm: LoadedModel, cfg: ServeConfig):
        self.lm = lm
        self.cfg = cfg
        self.generator = Generator(lm)
        self.lock = threading.Lock()
        self.task = get_task(cfg.task)
        self.model_ids = [BASE_MODEL_ID, *lm.adapters]
        self.default_model = cfg.default_model or (lm.adapters[0] if lm.adapters else BASE_MODEL_ID)
        if self.default_model not in self.model_ids:
            raise ValueError(f"default_model {self.default_model!r} is not one of {self.model_ids}")
        self.metrics = Metrics()

    def adapter_for(self, model_id: str | None) -> str | None:
        model_id = model_id or self.default_model
        if model_id not in self.model_ids:
            raise HTTPException(404, detail=f"model {model_id!r} not found; available: {self.model_ids}")
        return None if model_id == BASE_MODEL_ID else model_id

    def max_tokens(self, requested: int | None) -> int:
        return min(requested or self.cfg.default_max_tokens, self.cfg.max_tokens_limit)

    def check_prompt(self, conversation: list[dict[str, str]]) -> int:
        n = self.generator.prompt_tokens(conversation)
        if n > self.cfg.max_input_tokens:
            raise HTTPException(
                400, detail=f"prompt has {n} tokens; the limit is {self.cfg.max_input_tokens}"
            )
        return n

    def generate(
        self,
        model_id: str | None,
        conversation: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Generation:
        adapter = self.adapter_for(model_id)
        # Tokenisation happens under the lock too: HF fast tokenizers mutate padding state per call and raise
        # "Already borrowed" when used concurrently from several threads.
        with self.lock, adapter_context(self.lm, adapter):
            self.check_prompt(conversation)
            return self.generator.generate(
                [conversation], max_new_tokens=max_tokens, temperature=temperature, top_p=top_p
            )[0]

    def stream(
        self,
        model_id: str | None,
        conversation: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Iterator[str | Generation]:
        adapter = self.adapter_for(model_id)
        with self.lock:  # validate before the response starts so errors are still proper HTTP statuses
            self.check_prompt(conversation)

        def _locked() -> Iterator[str | Generation]:
            with self.lock, adapter_context(self.lm, adapter):
                chunks = self.generator.stream(
                    conversation, max_new_tokens=max_tokens, temperature=temperature, top_p=top_p
                )
                try:
                    yield from chunks
                finally:
                    chunks.close()  # cancels generation if the client went away mid-stream

        return _locked()


def _error(status: int, message: str) -> JSONResponse:
    kind = "invalid_request_error" if status < 500 else "server_error"
    return JSONResponse({"error": {"message": message, "type": kind, "code": status}}, status_code=status)


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(
        title="llmft inference server",
        version="0.1.0",
        description="OpenAI-compatible serving for fine-tuned Llama 3 / Qwen / Mistral adapters.",
    )
    app.state.engine = engine

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, exc: HTTPException):
        return _error(exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {"loc": (), "msg": "invalid request"}
        return _error(400, f"{'.'.join(str(p) for p in first['loc'] if p != 'body')}: {first['msg']}")

    @app.exception_handler(Exception)
    async def _unexpected_error(request: Request, exc: Exception):
        log.exception("unhandled error on %s", request.url.path)
        return _error(500, f"internal error: {exc.__class__.__name__}")

    def require_key(request: Request) -> None:
        expected = os.environ.get(engine.cfg.api_key_env)
        if not expected:
            return
        provided = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(provided.encode(), expected.encode()):
            raise HTTPException(401, detail="invalid or missing API key")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "models": engine.model_ids,
            "default_model": engine.default_model,
            "device": engine.lm.hw.device,
            "family": engine.lm.resolved.family.name,
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return engine.metrics.render()

    @app.get("/v1/models", dependencies=[Depends(require_key)])
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": m, "object": "model", "owned_by": "llmft"} for m in engine.model_ids],
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(require_key)])
    def chat_completions(req: ChatCompletionRequest):
        started = time.time()
        conversation = [m.model_dump() for m in req.messages]
        model_id = req.model or engine.default_model
        max_tokens = engine.max_tokens(req.max_completion_tokens or req.max_tokens)
        completion_id, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(started)
        try:
            if req.stream:
                chunks = engine.stream(req.model, conversation, max_tokens, req.temperature, req.top_p)
                return StreamingResponse(
                    _sse(chunks, completion_id, created, model_id, engine, started),
                    media_type="text/event-stream",
                )
            gen = engine.generate(req.model, conversation, max_tokens, req.temperature, req.top_p)
        except HTTPException as exc:
            engine.metrics.observe("chat", exc.status_code, time.time() - started)
            raise
        engine.metrics.observe("chat", 200, time.time() - started, gen)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": gen.text},
                    "finish_reason": gen.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "total_tokens": gen.prompt_tokens + gen.completion_tokens,
            },
        }

    @app.post("/v1/extract", dependencies=[Depends(require_key)])
    def extract(req: ExtractRequest) -> dict[str, Any]:
        if engine.task.name != "clinical_extraction":
            raise HTTPException(400, detail=f"/v1/extract is not available for task {engine.task.name!r}")
        started = time.time()
        model_id = req.model or engine.default_model
        try:
            gen = engine.generate(
                req.model, engine.task.build_messages(req.note), engine.cfg.default_max_tokens, 0.0, 1.0
            )
        except HTTPException as exc:
            engine.metrics.observe("extract", exc.status_code, time.time() - started)
            raise
        obj, error = extract_json(gen.text)
        errors = [error] if error else []
        record = None
        if obj is not None:
            try:
                record = ClinicalRecord.model_validate(obj).model_dump()
            except ValidationError as exc:
                errors = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
        engine.metrics.observe("extract", 200, time.time() - started, gen)
        return {
            "model": model_id,
            "valid": record is not None,
            "record": record,
            "errors": errors,
            "raw": None if record is not None else gen.text,
            "usage": {"prompt_tokens": gen.prompt_tokens, "completion_tokens": gen.completion_tokens},
            "latency_ms": round(1000 * (time.time() - started), 1),
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX_HTML.replace("__MODELS__", json.dumps(engine.model_ids)).replace(
            "__DEFAULT__", json.dumps(engine.default_model)
        )

    return app


def _sse(
    chunks: Iterator[str | Generation],
    completion_id: str,
    created: int,
    model_id: str,
    engine: Engine,
    started: float,
) -> Iterator[str]:
    def event(delta: dict[str, Any], finish: str | None = None, usage: dict[str, int] | None = None) -> str:
        payload: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if usage:
            payload["usage"] = usage
        return f"data: {json.dumps(payload)}\n\n"

    final: Generation | None = None
    try:
        yield event({"role": "assistant"})
        for chunk in chunks:
            if isinstance(chunk, Generation):
                final = chunk
            else:
                yield event({"content": chunk})
        usage = None
        if final is not None:
            usage = {
                "prompt_tokens": final.prompt_tokens,
                "completion_tokens": final.completion_tokens,
                "total_tokens": final.prompt_tokens + final.completion_tokens,
            }
        yield event({}, final.finish_reason if final else "stop", usage)
        yield "data: [DONE]\n\n"
    finally:
        chunks.close()  # type: ignore[attr-defined]
        engine.metrics.observe("chat_stream", 200, time.time() - started, final)


def build_engine(cfg: ServeConfig) -> Engine:
    lm = load_for_inference(
        cfg.base_model,
        cfg.adapters,
        family=cfg.family,
        device=cfg.device,
        dtype=cfg.dtype,
        load_in_4bit=cfg.load_in_4bit,
        revision=cfg.revision,
        trust_remote_code=cfg.trust_remote_code,
    )
    return Engine(lm, cfg)


def serve(cfg: ServeConfig) -> None:
    import uvicorn

    engine = build_engine(cfg)
    if not os.environ.get(cfg.api_key_env) and cfg.host not in {"127.0.0.1", "localhost"}:
        log.warning(
            "serving on %s without an API key; set %s to require bearer auth", cfg.host, cfg.api_key_env
        )
    log.info("serving %s on http://%s:%d", engine.model_ids, cfg.host, cfg.port)
    uvicorn.run(create_app(engine), host=cfg.host, port=cfg.port, log_level="info")


_INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>llmft · clinical extraction</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1b1f24}
 h1{font-size:1.4rem} textarea{width:100%;box-sizing:border-box;height:11rem;font:0.9rem ui-monospace,monospace;padding:.6rem}
 select,button,input{font-size:1rem;padding:.4rem .7rem;margin:.4rem .4rem .4rem 0}
 pre{background:#f4f6f8;padding:1rem;overflow:auto;border-radius:6px;min-height:6rem}
 .ok{color:#1a7f37}.bad{color:#cf222e} label{font-size:.85rem;color:#57606a}
</style></head><body>
<h1>Clinical note &rarr; structured JSON</h1>
<label for="note">Clinical note</label>
<textarea id="note">58 y/o M c/o CP x2d. hx HTN, DM2. meds: lisinopril 10mg QD, Glucophage 500mg BID. NKDA.
FHx: father - CAD. Former smoker. VS: BP 150/92, HR 88, T 98.6F, SpO2 97% RA.</textarea>
<div><label for="model">Model</label> <select id="model"></select>
<input id="key" type="password" placeholder="API key (optional)" aria-label="API key">
<button id="go">Extract</button> <span id="status" role="status"></span></div>
<pre id="out" aria-live="polite"></pre>
<script>
const models = __MODELS__, def = __DEFAULT__, sel = document.getElementById('model');
models.forEach(m => { const o = document.createElement('option'); o.value = o.textContent = m; o.selected = m === def; sel.append(o); });
document.getElementById('go').onclick = async () => {
  const status = document.getElementById('status'), out = document.getElementById('out');
  status.textContent = 'running…'; status.className = '';
  const headers = {'Content-Type': 'application/json'}, key = document.getElementById('key').value;
  if (key) headers['Authorization'] = 'Bearer ' + key;
  const res = await fetch('/v1/extract', {method: 'POST', headers,
    body: JSON.stringify({note: document.getElementById('note').value, model: sel.value})});
  const body = await res.json();
  status.textContent = res.ok ? (body.valid ? `valid · ${body.latency_ms} ms` : 'invalid output') : `error ${res.status}`;
  status.className = res.ok && body.valid ? 'ok' : 'bad';
  out.textContent = JSON.stringify(res.ok ? (body.record ?? body) : body, null, 2);
};
</script></body></html>
"""

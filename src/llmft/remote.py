"""Client for hosted chat models: Groq, OpenAI, Azure OpenAI (API key or OAuth), vLLM or the llmft server.

Used in two places:

* **Dataset creation** - a large hosted model (e.g. ``openai/gpt-oss-20b`` on Groq) acts as a *teacher* that
  writes realistic notes from ground-truth records (see ``llmft.tasks.clinical_teacher``).
* **Evaluation** - the same hosted model is scored as a reference baseline with the exact task scorer used for
  fine-tuned models, so "small fine-tune vs. big API model" is an apples-to-apples comparison.

Responses are cached on disk keyed by the full request, so re-running a build or an evaluation never re-spends
tokens. Credentials come only from environment variables (or a git-ignored ``.env``), never from config files.
Parameters a model rejects as unsupported (e.g. ``temperature`` on GPT-5-class reasoning models) are dropped and the
request retried, so one config works across providers.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmft.config import RemoteSettings
from llmft.inference import Generation
from llmft.utils import get_logger, slugify

log = get_logger("remote")


@dataclass(frozen=True)
class Provider:
    base_url: str | None
    api_key_env: str
    model_env: str | None
    default_model: str | None = None


PROVIDERS: dict[str, Provider] = {
    "groq": Provider("https://api.groq.com/openai/v1", "GROQ_API_KEY", "GROQ_MODEL", "openai/gpt-oss-20b"),
    "openai": Provider("https://api.openai.com/v1", "OPENAI_API_KEY", "OPENAI_MODEL"),
    "local": Provider("http://127.0.0.1:8000/v1", "LLMFT_API_KEY", "LLMFT_MODEL"),
    "custom": Provider(None, "LLM_API_KEY", "LLM_MODEL"),
}


class RemoteError(RuntimeError):
    pass


class _Cache:
    """Append-only JSONL cache of completed requests (thread-safe)."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._entries[entry["key"]] = entry

    def get(self, key: str) -> dict[str, Any] | None:
        return self._entries.get(key)

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._entries[key] = {"key": key, **value}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(self._entries[key], ensure_ascii=False) + "\n")


def _describe(exc: Exception) -> str:
    text = str(exc)
    if "<html" in text.lower() or "zscaler" in text.lower():
        return "the request was answered by an HTML page: a corporate proxy/firewall is blocking this API"
    return f"{exc.__class__.__name__}: {text[:300]}"


def _env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


class ClientCredentialsToken:
    """OAuth2 client-credentials bearer token (Entra ID or an enterprise API gateway), cached until near expiry.

    Passed to the SDK as ``azure_ad_token_provider``, which calls it before every request; the token endpoint is
    only hit when the cached token is within ``refresh_margin`` seconds of expiring.
    """

    def __init__(
        self,
        token_url: str,
        client_id: str,
        client_secret: str,
        scope: str,
        grant_type: str = "client_credentials",
        http_client: Any = None,
        refresh_margin: float = 60.0,
    ):
        self.token_url, self.scope, self.grant_type = token_url, scope, grant_type
        self._client_id, self._client_secret = client_id, client_secret
        self._http = http_client
        self.refresh_margin = refresh_margin
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expires_at = 0.0
        self.fetches = 0

    def __call__(self) -> str:
        with self._lock:
            if self._token and time.time() < self._expires_at - self.refresh_margin:
                return self._token
            import httpx

            data = {
                "grant_type": self.grant_type,
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "scope": self.scope,
            }
            client = self._http or httpx.Client(timeout=30.0)
            try:
                response = client.post(self.token_url, data=data)
            finally:
                if self._http is None:
                    client.close()
            if response.status_code in (401, 403):
                raise RemoteError(
                    f"the token endpoint rejected the client credentials (HTTP {response.status_code})"
                )
            if response.status_code != 200 or "access_token" not in response.text:
                raise RemoteError(
                    f"token request failed (HTTP {response.status_code}): {_describe(Exception(response.text))}"
                )
            body = response.json()
            self._token = body["access_token"]
            self._expires_at = time.time() + float(body.get("expires_in", 300))
            self.fetches += 1
            return self._token


class RemoteChatClient:
    def __init__(self, settings: RemoteSettings, http_client: Any = None):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError("remote models need `pip install 'llmft[remote]'`") from exc
        self.settings = settings
        self.usage: Counter[str] = Counter()
        self._usage_lock = threading.Lock()
        self._dropped: set[str] = set()
        if settings.provider == "azure":
            self._init_azure(settings, http_client)
            return
        provider = PROVIDERS[settings.provider]
        self.base_url = settings.base_url or provider.base_url
        if not self.base_url:
            raise RemoteError("provider 'custom' needs base_url")
        key_env = settings.api_key_env or provider.api_key_env
        api_key = os.environ.get(key_env)
        if not api_key:
            if settings.provider != "local":
                raise RemoteError(
                    f"set {key_env} in the environment (or in .env) to use provider '{settings.provider}'"
                )
            api_key = "unused"
        self.model = settings.model or (os.environ.get(provider.model_env) if provider.model_env else None)
        self.model = self.model or provider.default_model
        if not self.model:
            raise RemoteError(f"no model configured for provider '{settings.provider}'")
        self.name = f"{settings.provider}:{self.model}"
        client_kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "api_key": api_key,
            "timeout": settings.timeout,
            "max_retries": settings.max_retries,
        }
        if http_client is not None:
            client_kwargs["http_client"] = http_client
        self._client = OpenAI(**client_kwargs)
        self._init_cache()

    def _init_azure(self, settings: RemoteSettings, http_client: Any) -> None:
        """Azure OpenAI deployment, authenticated with an API key or OAuth client credentials.

        Environment (first match wins): endpoint ``AZURE_OPENAI_ENDPOINT`` (``AZURE_OPENAI_LLM_ENDPOINT`` when
        ``reasoning_effort`` is set and it exists), ``OPENAI_API_VERSION``, deployment ``AZURE_OPENAI_DEPLOYMENT`` /
        ``GPT_DEPLOYMENT_NAME``, ``AZURE_OPENAI_API_KEY`` *or* ``OAUTH_TOKEN_URL``/``HCP_AUTH_URL``,
        ``OAUTH_CLIENT_ID``/``HCP_CLIENT_ID``, ``OAUTH_CLIENT_SECRET``/``HCP_CLIENT_SECRET``,
        ``OAUTH_SCOPE``/``HCP_AUTH_SCOPE``; optional ``AZURE_OPENAI_PROJECT_ID`` sent as ``project_header``.
        """
        from openai import AzureOpenAI

        endpoint = settings.base_url or (
            _env("AZURE_OPENAI_LLM_ENDPOINT") if settings.reasoning_effort else None
        )
        endpoint = endpoint or _env("AZURE_OPENAI_ENDPOINT")
        api_version = settings.api_version or _env("OPENAI_API_VERSION", "AZURE_OPENAI_API_VERSION")
        self.model = settings.model or _env("AZURE_OPENAI_DEPLOYMENT", "GPT_DEPLOYMENT_NAME")
        missing = [
            name
            for name, value in (
                ("AZURE_OPENAI_ENDPOINT", endpoint),
                ("OPENAI_API_VERSION", api_version),
                ("AZURE_OPENAI_DEPLOYMENT", self.model),
            )
            if not value
        ]
        if missing:
            raise RemoteError(f"azure provider needs {', '.join(missing)} (environment or .env)")
        kwargs: dict[str, Any] = {
            "azure_endpoint": endpoint,
            "api_version": api_version,
            "timeout": settings.timeout,
            "max_retries": settings.max_retries,
        }
        if project := _env("AZURE_OPENAI_PROJECT_ID"):
            kwargs["default_headers"] = {settings.project_header: project}
        if api_key := _env(settings.api_key_env or "AZURE_OPENAI_API_KEY"):
            kwargs["api_key"] = api_key
        else:
            oauth = {
                "token_url": _env("OAUTH_TOKEN_URL", "HCP_AUTH_URL"),
                "client_id": _env("OAUTH_CLIENT_ID", "HCP_CLIENT_ID"),
                "client_secret": _env("OAUTH_CLIENT_SECRET", "HCP_CLIENT_SECRET"),
                "scope": _env("OAUTH_SCOPE", "HCP_AUTH_SCOPE"),
            }
            if not all(oauth.values()):
                raise RemoteError(
                    "azure provider needs AZURE_OPENAI_API_KEY or OAuth client credentials "
                    "(OAUTH_TOKEN_URL, OAUTH_CLIENT_ID, OAUTH_CLIENT_SECRET, OAUTH_SCOPE)"
                )
            self.token_provider = ClientCredentialsToken(
                **oauth,
                grant_type=_env("OAUTH_GRANT_TYPE", "HCP_AUTH_GRANT_TYPE") or "client_credentials",
                http_client=http_client,
            )
            kwargs["azure_ad_token_provider"] = self.token_provider
        if http_client is not None:
            kwargs["http_client"] = http_client
        self._client = AzureOpenAI(**kwargs)
        self.base_url = endpoint
        self.name = f"azure:{self.model}"
        self._init_cache()

    def _init_cache(self) -> None:
        settings = self.settings
        self._cache = (
            _Cache(Path(settings.cache_dir) / f"{slugify(self.name)}.jsonl") if settings.cache_dir else None
        )

    _OPTIONAL_PARAMS = ("temperature", "reasoning_effort", "response_format")

    def _request(
        self, messages: list[dict[str, str]], max_tokens: int | None, temperature: float | None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": max_tokens or self.settings.max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if self.settings.reasoning_effort:
            body["reasoning_effort"] = self.settings.reasoning_effort
        if self.settings.json_mode:
            body["response_format"] = {"type": "json_object"}
        for param in self._dropped:
            body.pop(param, None)
        return body

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        cache_tag: str = "",
    ) -> Generation:
        from openai import BadRequestError

        temperature = self.settings.temperature if temperature is None else temperature
        for _attempt in range(4):
            body = self._request(messages, max_tokens, temperature)
            key = hashlib.sha256(
                json.dumps([self.base_url, cache_tag, body], sort_keys=True).encode()
            ).hexdigest()
            if self._cache and (hit := self._cache.get(key)):
                self._count("cache_hits", 1)
                return Generation(
                    hit["text"], hit["prompt_tokens"], hit["completion_tokens"], hit["finish_reason"]
                )
            started = time.time()
            try:
                response = self._client.chat.completions.create(**body)
                break
            except BadRequestError as exc:
                param = getattr(exc, "param", None) or next(
                    (p for p in self._OPTIONAL_PARAMS if p in str(exc)), None
                )
                if param not in self._OPTIONAL_PARAMS or param not in body:
                    raise
                with self._usage_lock:
                    if param not in self._dropped:
                        log.warning("%s does not support %r; retrying without it", self.name, param)
                    self._dropped.add(param)
        else:  # pragma: no cover - every optional parameter was rejected
            raise RemoteError(f"{self.name}: request rejected even without optional parameters")
        choice = response.choices[0]
        usage = response.usage
        generation = Generation(
            text=(choice.message.content or "").strip(),
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            finish_reason="stop" if choice.finish_reason == "stop" else str(choice.finish_reason),
        )
        self._count("requests", 1)
        self._count("prompt_tokens", generation.prompt_tokens)
        self._count("completion_tokens", generation.completion_tokens)
        self._count("api_seconds", time.time() - started)
        if self._cache and generation.finish_reason == "stop":
            self._cache.put(
                key,
                {
                    "text": generation.text,
                    "prompt_tokens": generation.prompt_tokens,
                    "completion_tokens": generation.completion_tokens,
                    "finish_reason": "stop",
                },
            )
        return generation

    def complete_many(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        cache_tags: list[str] | None = None,
    ) -> list[Generation]:
        """Complete many conversations concurrently, preserving order.

        Configuration errors (bad key, unknown model, blocked network) abort immediately; transient failures that
        survive the SDK's retries become ``finish_reason="error"`` results so one bad request can't sink a run.
        """
        from openai import AuthenticationError, BadRequestError, NotFoundError, PermissionDeniedError

        fatal = (AuthenticationError, PermissionDeniedError, NotFoundError, BadRequestError)
        tags = cache_tags or [""] * len(conversations)
        done = [0]
        progress_lock = threading.Lock()

        def _one(i: int) -> Generation:
            try:
                result = self.complete(
                    conversations[i], max_tokens=max_tokens, temperature=temperature, cache_tag=tags[i]
                )
            except fatal as exc:
                raise RemoteError(f"{self.name}: {_describe(exc)}") from exc
            except Exception as exc:
                log.warning("request %d failed after retries: %s", i, _describe(exc))
                self._count("errors", 1)
                result = Generation("", 0, 0, "error")
            with progress_lock:
                done[0] += 1
                if done[0] % 25 == 0 or done[0] == len(conversations):
                    log.info("  %s: %d/%d", self.name, done[0], len(conversations))
            return result

        with ThreadPoolExecutor(max_workers=self.settings.concurrency) as pool:
            futures = [pool.submit(_one, i) for i in range(len(conversations))]
            try:
                return [future.result() for future in futures]
            except RemoteError:
                for future in futures:
                    future.cancel()  # don't keep spending requests after a configuration error
                raise

    def _count(self, key: str, value: float) -> None:
        with self._usage_lock:
            self.usage[key] += value

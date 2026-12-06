"""Inference engine shared by evaluation, merge verification and the API server."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import (
    GenerationConfig,
    PreTrainedTokenizerBase,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from llmft.config import QuantizationSettings
from llmft.data.formatting import ChatFormatter
from llmft.hardware import Hardware, Precision, detect_hardware, resolve_precision
from llmft.models.loading import ResolvedModel, load_model, load_tokenizer, resolve_model, stop_token_ids
from llmft.utils import get_logger

log = get_logger("inference")


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str  # "stop" | "length"


@dataclass
class LoadedModel:
    model: torch.nn.Module
    tokenizer: PreTrainedTokenizerBase
    formatter: ChatFormatter
    resolved: ResolvedModel
    hw: Hardware
    precision: Precision
    stop_ids: list[int]
    adapters: list[str] = field(default_factory=list)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device


def adapter_peft_type(path: str | Path) -> str:
    return json.loads((Path(path) / "adapter_config.json").read_text())["peft_type"]


def load_for_inference(
    base: str,
    adapters: dict[str, str] | None = None,
    *,
    family: str = "auto",
    device: str = "auto",
    dtype: str = "auto",
    load_in_4bit: bool = False,
    quantization: QuantizationSettings | None = None,
    attn_implementation: str | None = "sdpa",
    tokenizer_source: str | Path | None = None,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> LoadedModel:
    """Load a base model plus any number of PEFT adapters (switchable at request time)."""
    adapters = adapters or {}
    types = {name: adapter_peft_type(path) for name, path in adapters.items()}
    if len(set(types.values())) > 1:
        raise ValueError(f"adapters of different PEFT types cannot share one base model: {types}")
    hw = detect_hardware(device)
    precision = resolve_precision(hw, dtype)
    resolved = resolve_model(base, family, revision, trust_remote_code)
    tokenizer = load_tokenizer(resolved, source=tokenizer_source)
    model = load_model(
        resolved,
        hw,
        precision,
        quantize_4bit=load_in_4bit,
        quantization=quantization,
        attn_implementation=attn_implementation,
        for_training=False,
    )
    if adapters:
        (first, first_path), *rest = adapters.items()
        model = PeftModel.from_pretrained(model, first_path, adapter_name=first, is_trainable=False)
        for name, path in rest:
            model.load_adapter(path, adapter_name=name, is_trainable=False)
        model.set_adapter(first)
        log.info("loaded adapters %s (%s)", list(adapters), next(iter(types.values())))
    model.eval()
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        formatter=ChatFormatter(tokenizer, resolved.family),
        resolved=resolved,
        hw=hw,
        precision=precision,
        stop_ids=stop_token_ids(tokenizer, resolved.family, model),
        adapters=list(adapters),
    )


class Generator:
    def __init__(self, lm: LoadedModel):
        self.lm = lm

    def generation_config(
        self, max_new_tokens: int, temperature: float = 0.0, top_p: float = 1.0
    ) -> GenerationConfig:
        # Every sampling knob is pinned: transformers fills unset fields from the model's own generation_config
        # (e.g. Qwen ships repetition_penalty=1.1, which corrupts greedy JSON), so evaluation would otherwise
        # silently use different decoding settings per model family.
        sample = temperature > 0
        return GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=sample,
            temperature=temperature if sample else 1.0,
            top_p=top_p if sample else 1.0,
            top_k=0 if sample else 50,  # 0 disables top-k sampling; 50 is the neutral default for greedy
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            eos_token_id=self.lm.stop_ids,
            pad_token_id=self.lm.tokenizer.pad_token_id,
            bos_token_id=self.lm.tokenizer.bos_token_id,
        )

    def _encode(self, conversations: list[list[dict[str, str]]]) -> dict[str, torch.Tensor]:
        tokenizer = self.lm.tokenizer
        prompts = [self.lm.formatter.render_prompt(c) for c in conversations]
        tokenizer.padding_side = (
            "left"  # decoder-only batching: pad on the left so generation continues the prompt
        )
        try:
            enc = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
        finally:
            tokenizer.padding_side = "right"
        return {k: v.to(self.lm.device) for k, v in enc.items()}

    def prompt_tokens(self, conversation: list[dict[str, str]]) -> int:
        return len(self.lm.formatter.encode_prompt(conversation))

    @torch.inference_mode()
    def generate(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> list[Generation]:
        enc = self._encode(conversations)
        output = self.lm.model.generate(
            **enc, generation_config=self.generation_config(max_new_tokens, temperature, top_p)
        )
        new_tokens = output[:, enc["input_ids"].shape[1] :].tolist()
        stops = set(self.lm.stop_ids)
        results = []
        for row, mask in zip(new_tokens, enc["attention_mask"].tolist(), strict=True):
            end = next((i for i, tok in enumerate(row) if tok in stops), None)
            kept = row if end is None else row[:end]
            results.append(
                Generation(
                    text=self.lm.tokenizer.decode(kept, skip_special_tokens=True).strip(),
                    prompt_tokens=int(sum(mask)),
                    completion_tokens=len(kept),
                    finish_reason="length" if end is None else "stop",
                )
            )
        return results

    def stream(
        self,
        conversation: list[dict[str, str]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Iterator[str | Generation]:
        """Yield decoded text deltas as they are generated, then a final :class:`Generation` summary.

        ``generate`` runs on a worker thread. If the consumer stops iterating (e.g. the HTTP client disconnects),
        a stopping criterion cancels generation and the worker is joined before returning, so callers holding a
        model lock never release it while the GPU is still busy.
        """
        enc = self._encode([conversation])
        prompt_len = enc["input_ids"].shape[1]
        streamer = TextIteratorStreamer(
            self.lm.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=600
        )
        cancel = threading.Event()
        result: dict[str, Any] = {}

        class _Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full(
                    (input_ids.shape[0],), cancel.is_set(), dtype=torch.bool, device=input_ids.device
                )

        def _run() -> None:
            try:
                with torch.inference_mode():
                    result["output"] = self.lm.model.generate(
                        **enc,
                        generation_config=self.generation_config(max_new_tokens, temperature, top_p),
                        streamer=streamer,
                        stopping_criteria=StoppingCriteriaList([_Cancel()]),
                    )
            except BaseException as exc:  # surfaced to the consumer below
                result["error"] = exc
                streamer.end()

        worker = threading.Thread(target=_run, daemon=True)
        worker.start()
        try:
            for chunk in streamer:
                if chunk:
                    yield chunk
        finally:
            cancel.set()
            worker.join()
        if "error" in result:
            raise result["error"]
        row = result["output"][0, prompt_len:].tolist()
        stops = set(self.lm.stop_ids)
        end = next((i for i, tok in enumerate(row) if tok in stops), None)
        yield Generation(
            text="",
            prompt_tokens=prompt_len,
            completion_tokens=len(row) if end is None else end,
            finish_reason="length" if end is None else "stop",
        )


def adapter_context(lm: LoadedModel, adapter: str | None):
    """Context manager selecting an adapter, or disabling all adapters when ``adapter`` is None."""
    import contextlib

    if not lm.adapters:
        return contextlib.nullcontext()
    if adapter is None:
        return lm.model.disable_adapter()
    lm.model.set_adapter(adapter)
    return contextlib.nullcontext()


def load_run(
    run_dir: str | Path, *, device: str | None = None, adapter_name: str = "finetuned"
) -> tuple[LoadedModel, Any]:
    """Load a training run's base model (re-quantised for QLoRA runs) with its adapter attached."""
    from llmft.config import TrainConfig, load_config

    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml", TrainConfig)
    lm = load_for_inference(
        cfg.model.name_or_path,
        {adapter_name: str(run_dir / "adapter")},
        family=cfg.model.family,
        device=device or cfg.device,
        dtype=cfg.model.dtype,
        load_in_4bit=cfg.method == "qlora",
        quantization=cfg.quantization,
        attn_implementation=cfg.model.attn_implementation,
        tokenizer_source=run_dir / "adapter",
        revision=cfg.model.revision,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    return lm, cfg

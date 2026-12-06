"""Resolve, load and prepare tokenizers and models for training and inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedTokenizerBase,
)

from llmft.config import QuantizationSettings
from llmft.hardware import Hardware, Precision, bitsandbytes_status, device_map_for, resolve_compute_dtype
from llmft.models.registry import PRESETS, FamilySpec, ModelPreset, detect_family, get_family
from llmft.utils import get_logger

log = get_logger("models")


@dataclass(frozen=True)
class ResolvedModel:
    path: str
    family: FamilySpec
    preset: ModelPreset | None
    revision: str | None = None
    trust_remote_code: bool = False

    @property
    def display_name(self) -> str:
        return self.preset.key if self.preset else Path(self.path).name or self.path


def resolve_model(
    name_or_path: str, family: str = "auto", revision: str | None = None, trust_remote_code: bool = False
) -> ResolvedModel:
    preset = PRESETS.get(name_or_path)
    path = preset.repo_id if preset else name_or_path
    if family != "auto":
        spec = get_family(family)
    elif preset:
        spec = get_family(preset.family)
    else:
        config = AutoConfig.from_pretrained(path, revision=revision, trust_remote_code=trust_remote_code)
        vocab: dict[str, int] = {}
        if config.model_type == "llama":
            vocab = AutoTokenizer.from_pretrained(
                path, revision=revision, trust_remote_code=trust_remote_code
            ).get_vocab()
        spec = detect_family(config.model_type, vocab)
        log.info("detected model family '%s' for %s (model_type=%s)", spec.name, path, config.model_type)
    return ResolvedModel(path, spec, preset, revision, trust_remote_code)


def prepare_tokenizer(tokenizer: PreTrainedTokenizerBase, family: FamilySpec) -> PreTrainedTokenizerBase:
    """Install a chat template if missing and choose a pad token without resizing the embedding matrix."""
    if not tokenizer.chat_template:
        if family.chat_template is None:
            raise ValueError(
                "tokenizer has no chat template and the model family is unknown; set model.family"
            )
        log.info("tokenizer has no chat template; using the %s template", family.display)
        tokenizer.chat_template = family.chat_template
    if tokenizer.pad_token is None:
        vocab = tokenizer.get_vocab()
        candidate = next((tok for tok in family.pad_candidates if tok in vocab), None)
        tokenizer.pad_token = candidate or tokenizer.eos_token
        log.info("pad token set to %r", tokenizer.pad_token)
    tokenizer.padding_side = "right"
    return tokenizer


def load_tokenizer(resolved: ResolvedModel, source: str | Path | None = None) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(
        str(source or resolved.path),
        revision=None if source else resolved.revision,
        trust_remote_code=resolved.trust_remote_code,
    )
    return prepare_tokenizer(tokenizer, resolved.family)


def stop_token_ids(tokenizer: PreTrainedTokenizerBase, family: FamilySpec, model: Any = None) -> list[int]:
    """All token ids that should end generation (eos + end-of-turn tokens + generation_config eos)."""
    ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    vocab = tokenizer.get_vocab()
    ids.update(vocab[tok] for tok in family.stop_tokens if tok in vocab)
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if gen_eos is not None:
        ids.update([gen_eos] if isinstance(gen_eos, int) else gen_eos)
    return sorted(ids)


def load_model(
    resolved: ResolvedModel,
    hw: Hardware,
    precision: Precision,
    *,
    quantize_4bit: bool = False,
    quantization: QuantizationSettings | None = None,
    attn_implementation: str | None = "sdpa",
    for_training: bool = True,
) -> torch.nn.Module:
    kwargs: dict[str, Any] = {
        "dtype": precision.model_dtype,
        "device_map": device_map_for(hw),
        "revision": resolved.revision,
        "trust_remote_code": resolved.trust_remote_code,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    if quantize_4bit:
        ok, message = bitsandbytes_status()
        if not ok:
            raise RuntimeError(f"QLoRA needs bitsandbytes: {message}")
        quantization = quantization or QuantizationSettings()
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quantization.quant_type,
            bnb_4bit_use_double_quant=quantization.double_quant,
            bnb_4bit_compute_dtype=resolve_compute_dtype(hw, quantization.compute_dtype),
        )
    log.info(
        "loading %s (%s%s) on %s",
        resolved.path,
        precision.name,
        ", 4-bit NF4" if quantize_4bit else "",
        hw.device,
    )
    model = AutoModelForCausalLM.from_pretrained(resolved.path, **kwargs)
    model.config.use_cache = not for_training
    return model


def read_adapter_base(adapter_dir: str | Path) -> str:
    """Base model recorded by PEFT in ``adapter_config.json``."""
    return json.loads((Path(adapter_dir) / "adapter_config.json").read_text())["base_model_name_or_path"]

"""Model families (Llama 3, Qwen, Mistral) and curated presets.

A *family* captures everything that differs between architectures for fine-tuning: LoRA/IA3 target modules,
which token to use for padding, which tokens end a turn, the chat template and template quirks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

LLAMA_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# Official Meta-Llama-3-Instruct template (Llama 3.1+ ship a superset with tool use and a date header).
LLAMA3_CHAT_TEMPLATE = (
    "{% set loop_messages = messages %}{% for message in loop_messages %}"
    "{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'"
    "+ message['content'] | trim + '<|eot_id|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}"
    "{% endif %}{{ content }}{% endfor %}{% if add_generation_prompt %}"
    "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
)

# Qwen2.5 ChatML template (tool-calling branches omitted).
QWEN_CHAT_TEMPLATE = (
    "{%- if messages[0]['role'] == 'system' %}"
    "{{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}"
    "{%- else %}"
    "{{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }}"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{%- if (message.role == 'user') or (message.role == 'system' and not loop.first) or (message.role == 'assistant') %}"
    "{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"
)

# Mistral-7B-Instruct-v0.3 template (tool branches omitted). Note the quirk preserved from the original: the
# system prompt is only emitted inside the *last* user turn, so a rendered training example
# [system, user, assistant] silently loses its system prompt. `ChatFormatter` detects this and merges the
# system prompt into the user turn itself, matching what Mistral sees at inference time.
MISTRAL_CHAT_TEMPLATE = (
    "{%- if messages[0]['role'] == 'system' %}"
    "{%- set system_message = messages[0]['content'] %}{%- set loop_messages = messages[1:] %}"
    "{%- else %}{%- set loop_messages = messages %}{%- endif %}"
    "{{- bos_token }}"
    "{%- for message in loop_messages %}"
    "{%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
    "{{- raise_exception('After the optional system message, conversation roles must alternate user/assistant/user/assistant/...') }}"
    "{%- endif %}"
    "{%- if message['role'] == 'user' %}"
    "{%- if loop.last and system_message is defined %}"
    "{{- '[INST] ' + system_message + '\n\n' + message['content'] + '[/INST]' }}"
    "{%- else %}{{- '[INST] ' + message['content'] + '[/INST]' }}{%- endif %}"
    "{%- elif message['role'] == 'assistant' %}"
    "{{- ' ' + message['content'] | trim + eos_token }}"
    "{%- else %}"
    "{{- raise_exception('Only user and assistant roles are supported, with the exception of an initial optional system message!') }}"
    "{%- endif %}"
    "{%- endfor %}"
)


@dataclass(frozen=True)
class FamilySpec:
    name: str
    display: str
    model_types: tuple[str, ...]
    lora_targets: tuple[str, ...] | str = LLAMA_PROJ
    ia3_targets: tuple[str, ...] = ("k_proj", "v_proj", "down_proj")
    ia3_feedforward: tuple[str, ...] = ("down_proj",)
    pad_candidates: tuple[str, ...] = ()
    stop_tokens: tuple[str, ...] = ()
    chat_template: str | None = None
    template_kwargs: dict[str, Any] = field(default_factory=dict)


FAMILIES: dict[str, FamilySpec] = {
    "llama3": FamilySpec(
        name="llama3",
        display="Llama 3",
        model_types=("llama",),
        # Reserved tokens make safe pads: they never appear in text and are masked from the loss.
        pad_candidates=("<|finetune_right_pad_id|>", "<|reserved_special_token_0|>"),
        stop_tokens=("<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"),
        chat_template=LLAMA3_CHAT_TEMPLATE,
        # Llama 3.1+ templates stamp "Today Date" into the system header; pin it so train == inference.
        template_kwargs={"date_string": "26 Jul 2024"},
    ),
    "qwen": FamilySpec(
        name="qwen",
        display="Qwen",
        model_types=("qwen2", "qwen3"),
        pad_candidates=("<|endoftext|>",),
        stop_tokens=("<|im_end|>", "<|endoftext|>"),
        chat_template=QWEN_CHAT_TEMPLATE,
        # Qwen3 is a hybrid reasoning model; extraction targets have no <think> trace. Ignored by Qwen2.5.
        template_kwargs={"enable_thinking": False},
    ),
    "mistral": FamilySpec(
        name="mistral",
        display="Mistral",
        model_types=("mistral",),
        pad_candidates=("<pad>", "<unk>"),
        stop_tokens=("</s>",),
        chat_template=MISTRAL_CHAT_TEMPLATE,
    ),
    "generic": FamilySpec(
        name="generic",
        display="Generic causal LM",
        model_types=(),
        lora_targets="all-linear",
    ),
}


@dataclass(frozen=True)
class ModelPreset:
    key: str
    repo_id: str
    family: str
    params_b: float
    gated: bool
    license: str
    notes: str = ""


PRESETS: dict[str, ModelPreset] = {
    p.key: p
    for p in (
        ModelPreset(
            "llama3-8b-instruct", "meta-llama/Meta-Llama-3-8B-Instruct", "llama3", 8.0, True, "llama3"
        ),
        ModelPreset(
            "llama3.1-8b-instruct", "meta-llama/Llama-3.1-8B-Instruct", "llama3", 8.0, True, "llama3.1"
        ),
        ModelPreset(
            "llama3.2-1b-instruct",
            "meta-llama/Llama-3.2-1B-Instruct",
            "llama3",
            1.2,
            True,
            "llama3.2",
            "fast iteration; fits Apple Silicon / 8 GB GPUs with LoRA",
        ),
        ModelPreset(
            "llama3.2-3b-instruct", "meta-llama/Llama-3.2-3B-Instruct", "llama3", 3.2, True, "llama3.2"
        ),
        ModelPreset(
            "qwen2.5-0.5b-instruct",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "qwen",
            0.5,
            False,
            "apache-2.0",
            "fastest real model; good for CPU/MPS demos",
        ),
        ModelPreset("qwen2.5-1.5b-instruct", "Qwen/Qwen2.5-1.5B-Instruct", "qwen", 1.5, False, "apache-2.0"),
        ModelPreset("qwen2.5-3b-instruct", "Qwen/Qwen2.5-3B-Instruct", "qwen", 3.1, False, "qwen-research"),
        ModelPreset("qwen2.5-7b-instruct", "Qwen/Qwen2.5-7B-Instruct", "qwen", 7.6, False, "apache-2.0"),
        ModelPreset("qwen3-1.7b", "Qwen/Qwen3-1.7B", "qwen", 1.7, False, "apache-2.0", "thinking disabled"),
        ModelPreset("qwen3-8b", "Qwen/Qwen3-8B", "qwen", 8.2, False, "apache-2.0", "thinking disabled"),
        ModelPreset(
            "mistral-7b-instruct-v0.3",
            "mistralai/Mistral-7B-Instruct-v0.3",
            "mistral",
            7.2,
            True,
            "apache-2.0",
        ),
        ModelPreset(
            "mistral-nemo-12b-instruct",
            "mistralai/Mistral-Nemo-Instruct-2407",
            "mistral",
            12.2,
            True,
            "apache-2.0",
            "QLoRA recommended (24 GB GPU)",
        ),
    )
}


def get_family(name: str) -> FamilySpec:
    try:
        return FAMILIES[name]
    except KeyError:
        raise ValueError(f"unknown model family {name!r}; available: {sorted(FAMILIES)}") from None


def detect_family(model_type: str | None, vocab: dict[str, int] | None = None) -> FamilySpec:
    """Map a Hugging Face ``config.model_type`` (plus tokenizer vocab) to a family."""
    vocab = vocab or {}
    if model_type == "llama":
        # The Llama architecture is shared by Llama 2, Llama 3 and many derivatives; only Llama 3 has
        # header/eot control tokens.
        return FAMILIES["llama3"] if "<|eot_id|>" in vocab else FAMILIES["generic"]
    for spec in FAMILIES.values():
        if model_type in spec.model_types:
            return spec
    return FAMILIES["generic"]

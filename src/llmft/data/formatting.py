"""Chat formatting, completion-only loss masking and batching for supervised fine-tuning.

Loss masking: only the final assistant turn (plus the template's end-of-turn token) contributes to the loss.
Every training sequence is built as ``tokens(inference prompt) + tokens(completion)``, so the masked prefix is
byte-for-byte what the model receives at inference time - even for templates whose generation prompt is not a
string prefix of the rendered conversation, and for tokenizers that would merge a token across the boundary.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

from llmft.models.registry import FamilySpec
from llmft.utils import get_logger

log = get_logger("formatting")

IGNORE_INDEX = -100
_PROBE = [
    {"role": "system", "content": "llmft-system-probe"},
    {"role": "user", "content": "llmft-user-probe"},
    {"role": "assistant", "content": "llmft-assistant-probe"},
]


class FormattingError(ValueError):
    pass


class ChatFormatter:
    """Renders conversations exactly the same way for training, evaluation and serving."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, family: FamilySpec):
        self.tokenizer = tokenizer
        self.family = family
        self.template_kwargs = dict(family.template_kwargs)
        self.merge_system = self._needs_system_merge()
        if self.merge_system:
            log.info(
                "chat template drops or rejects system turns; merging system prompt into the first user turn"
            )
        self._warned_prefix = False

    def _render(self, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, **self.template_kwargs
        )

    def _needs_system_merge(self) -> bool:
        try:
            full = self._render(_PROBE, add_generation_prompt=False)
            prompt = self._render(_PROBE[:-1], add_generation_prompt=True)
        except Exception:  # e.g. templates that raise on a system role
            return True
        return "llmft-system-probe" not in full or "llmft-system-probe" not in prompt

    def prepare(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        if self.merge_system and msgs and msgs[0]["role"] == "system":
            system = msgs.pop(0)["content"]
            idx = next((i for i, m in enumerate(msgs) if m["role"] == "user"), None)
            if idx is None:
                raise FormattingError("conversation has a system prompt but no user turn")
            msgs[idx] = {"role": "user", "content": f"{system}\n\n{msgs[idx]['content']}"}
        return msgs

    def render_prompt(self, messages: list[dict[str, str]]) -> str:
        msgs = self.prepare(messages)
        if msgs and msgs[-1]["role"] == "assistant":
            msgs = msgs[:-1]
        return self._render(msgs, add_generation_prompt=True)

    def encode_prompt(self, messages: list[dict[str, str]]) -> list[int]:
        return self.tokenizer(self.render_prompt(messages), add_special_tokens=False)["input_ids"]

    def encode_example(self, messages: list[dict[str, str]], max_length: int) -> dict[str, list[int]] | None:
        """Tokenise one conversation with labels on the final assistant turn only.

        The token sequence is always ``encode_prompt(messages) + completion_tokens``, so the masked prefix is
        exactly what the model sees at inference. Joint tokenisation is kept when it preserves that prefix; when
        BPE would merge a token across the prompt/completion boundary, the two parts are tokenised separately.

        Returns ``None`` when the example does not fit in ``max_length`` - targets are never truncated, since
        a model trained on half a JSON object learns to emit half a JSON object.
        """
        msgs = self.prepare(messages)
        if not msgs or msgs[-1]["role"] != "assistant":
            raise FormattingError("the last message must be the assistant turn to learn")
        prompt = self._render(msgs[:-1], add_generation_prompt=True)
        full = self._render(msgs, add_generation_prompt=False)
        if full.startswith(prompt):
            completion = full[len(prompt) :]
        else:
            # Template renders past assistant turns differently from its generation prompt: train on the
            # inference prompt followed by the content and the template's end-of-turn suffix.
            start = full.rfind(msgs[-1]["content"].strip())
            if start < 0:
                raise FormattingError("assistant content not found in the rendered conversation")
            completion = full[start:]
            if not self._warned_prefix:
                log.warning(
                    "chat template is not prefix-consistent; training on the inference prompt + completion"
                )
                self._warned_prefix = True
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        joint = self.tokenizer(prompt + completion, add_special_tokens=False)["input_ids"]
        if joint[: len(prompt_ids)] == prompt_ids:
            completion_ids = joint[len(prompt_ids) :]
        else:
            completion_ids = self.tokenizer(completion, add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + completion_ids
        if len(input_ids) > max_length or not completion_ids:
            return None
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [IGNORE_INDEX] * len(prompt_ids) + completion_ids,
        }


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, examples: list[dict[str, list[int]]]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.examples[idx]

    @classmethod
    def from_records(
        cls, records: list[dict[str, Any]], formatter: ChatFormatter, max_length: int
    ) -> tuple[SFTDataset, dict[str, Any]]:
        examples, too_long = [], 0
        for record in records:
            encoded = formatter.encode_example(record["messages"], max_length)
            if encoded is None:
                too_long += 1
            else:
                examples.append(encoded)
        lengths = sorted(len(e["input_ids"]) for e in examples)
        target = [sum(label != IGNORE_INDEX for label in e["labels"]) for e in examples]
        stats = {
            "records": len(records),
            "examples": len(examples),
            "dropped_too_long": too_long,
            "tokens_total": sum(lengths),
            "tokens_trainable": sum(target),
            "length_p50": lengths[len(lengths) // 2] if lengths else 0,
            "length_p95": lengths[min(len(lengths) - 1, int(0.95 * len(lengths)))] if lengths else 0,
            "length_max": lengths[-1] if lengths else 0,
            "target_tokens_mean": round(statistics.fmean(target), 1) if target else 0,
        }
        if too_long:
            log.warning(
                "dropped %d/%d examples longer than max_seq_length=%d", too_long, len(records), max_length
            )
        return cls(examples), stats


@dataclass
class CompletionCollator:
    """Right-pads a batch; padded label positions are ignored by the loss."""

    pad_token_id: int
    pad_to_multiple_of: int | None = 8

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        longest = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            longest = math.ceil(longest / self.pad_to_multiple_of) * self.pad_to_multiple_of
        batch: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            pad = longest - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [self.pad_token_id] * pad)
            batch["attention_mask"].append(f["attention_mask"] + [0] * pad)
            batch["labels"].append(f["labels"] + [IGNORE_INDEX] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}

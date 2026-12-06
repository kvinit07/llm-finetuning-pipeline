"""Load raw data from heterogeneous sources and normalise it to canonical chat records."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from llmft.config import SourceConfig
from llmft.tasks import get_generator
from llmft.utils import iter_jsonl

_SHAREGPT_ROLES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}


def _with_system(messages: list[dict[str, str]], system_prompt: str | None) -> list[dict[str, str]]:
    if system_prompt and (not messages or messages[0]["role"] != "system"):
        return [{"role": "system", "content": system_prompt}, *messages]
    return messages


def to_messages(row: dict[str, Any], src: SourceConfig) -> list[dict[str, str]]:
    """Convert one raw row in ``src.format`` to a list of chat messages."""
    if src.format == "messages":
        messages = [{"role": str(m["role"]), "content": str(m["content"])} for m in row["messages"]]
    elif src.format == "alpaca":
        prompt = str(row["instruction"]).strip()
        if str(row.get("input") or "").strip():
            prompt += "\n\n" + str(row["input"]).strip()
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": str(row["output"])}]
    elif src.format == "prompt_completion":
        messages = [
            {"role": "user", "content": str(row[src.prompt_column])},
            {"role": "assistant", "content": str(row[src.completion_column])},
        ]
    elif src.format == "sharegpt":
        messages = [
            {
                "role": _SHAREGPT_ROLES.get(str(turn["from"]).lower(), str(turn["from"])),
                "content": str(turn["value"]),
            }
            for turn in row["conversations"]
        ]
    else:  # pragma: no cover - guarded by pydantic
        raise ValueError(f"unknown format {src.format}")
    return _with_system(messages, src.system_prompt)


def _rows(src: SourceConfig) -> Iterable[dict[str, Any]]:
    if src.type == "jsonl":
        yield from iter_jsonl(src.path)  # type: ignore[arg-type]
    elif src.type == "csv":
        with open(Path(src.path), encoding="utf-8", newline="") as fh:  # type: ignore[arg-type]
            yield from csv.DictReader(fh)
    elif src.type == "hf":
        try:
            from datasets import load_dataset
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Hugging Face sources need `pip install 'llmft[hub]'`") from exc
        yield from load_dataset(src.name, src.subset, split=src.split)
    else:  # pragma: no cover
        raise ValueError(src.type)


def load_source(src: SourceConfig, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one source; returns its records plus source-level statistics (e.g. teacher acceptance rate)."""
    if src.type == "synthetic":
        records = get_generator(src.generator)(src.num_examples, seed=seed, **src.params)  # type: ignore[arg-type]
        return (records[: src.max_records] if src.max_records else records), {}
    if src.type == "llm_synthetic":
        if src.generator != "clinical_notes":
            raise ValueError("llm_synthetic currently supports generator: clinical_notes")
        from llmft.tasks.clinical_teacher import generate_with_teacher

        return generate_with_teacher(src.num_examples, seed=seed, teacher=src.teacher, **src.params)

    tag = Path(src.path).stem if src.path else str(src.name).replace("/", "_")
    records = []
    for i, row in enumerate(_rows(src)):
        if src.max_records and len(records) >= src.max_records:
            break
        try:
            messages = to_messages(row, src)
        except (KeyError, TypeError) as exc:
            # Malformed rows are recorded and rejected by validation rather than crashing the build.
            messages = []
            row = {**row, "_error": f"{exc.__class__.__name__}: {exc}"}
        meta = dict(row.get("meta") or {}) if isinstance(row.get("meta"), dict) else {}
        meta.setdefault("source", f"{src.type}:{tag}")
        records.append({"id": str(row.get("id") or f"{tag}-{i:06d}"), "messages": messages, "meta": meta})
    return records, {}

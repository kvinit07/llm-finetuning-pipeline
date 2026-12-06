"""Evaluation: fine-tuned adapter vs. zero-shot and few-shot baselines on held-out data."""

from __future__ import annotations

import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmft.config import RemoteSettings
from llmft.eval.report import render_eval_report
from llmft.hardware import empty_cache
from llmft.inference import Generator, LoadedModel, adapter_context, load_for_inference, load_run
from llmft.tasks import Task, get_task
from llmft.utils import get_logger, read_jsonl, slugify, write_json, write_jsonl

log = get_logger("eval")


def few_shot_examples(train_records: list[dict[str, Any]], k: int, seed: int = 0) -> list[dict[str, Any]]:
    """Pick k exemplars round-robin across difficulty strata so the prompt shows easy and hard cases."""
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in sorted(train_records, key=lambda r: r["id"]):
        strata[str(record.get("meta", {}).get("difficulty", "_"))].append(record)
    rng = random.Random(seed)
    for members in strata.values():
        rng.shuffle(members)
    order = sorted(strata, key=lambda s: {"easy": 0, "medium": 1, "hard": 2}.get(s, 3))
    picked: list[dict[str, Any]] = []
    while len(picked) < k and any(strata.values()):
        for name in order:
            if strata[name] and len(picked) < k:
                picked.append(strata[name].pop())
    return picked


def with_few_shot(messages: list[dict[str, str]], exemplars: list[dict[str, Any]]) -> list[dict[str, str]]:
    system = [m for m in messages[:1] if m["role"] == "system"]
    shots = []
    for ex in exemplars:
        turns = [m for m in ex["messages"] if m["role"] != "system"]
        shots.extend(turns[-2:])  # final user turn + its assistant answer
    return [*system, *shots, *[m for m in messages if m["role"] != "system"]]


def _variant_scores(task: Task, records, predictions) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, scores = [], []
    by_difficulty: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record, gen in zip(records, predictions, strict=True):
        score = task.score(gen.text, record["messages"][-1]["content"])
        scores.append(score)
        difficulty = str(record.get("meta", {}).get("difficulty", "_"))
        by_difficulty[difficulty].append(score)
        rows.append(
            {
                "id": record["id"],
                "difficulty": difficulty,
                "prediction": gen.text,
                "reference": record["messages"][-1]["content"],
                "finish_reason": gen.finish_reason,
                "completion_tokens": gen.completion_tokens,
                **{k: v for k, v in score.items() if k != "counts"},
            }
        )
    summary = {
        "metrics": task.aggregate(scores),
        "by_difficulty": {d: task.aggregate(s) for d, s in sorted(by_difficulty.items())},
        "finish_reasons": dict(Counter(g.finish_reason for g in predictions)),
    }
    return rows, summary


def run_variant(
    lm: LoadedModel,
    adapter: str | None,
    conversations: list[list[dict[str, str]]],
    *,
    batch_size: int,
    max_new_tokens: int,
) -> tuple[list[Any], dict[str, float]]:
    generator = Generator(lm)
    outputs = []
    started = time.time()
    with adapter_context(lm, adapter):
        for i in range(0, len(conversations), batch_size):
            outputs.extend(
                generator.generate(conversations[i : i + batch_size], max_new_tokens=max_new_tokens)
            )
            log.info("  %d/%d", min(i + batch_size, len(conversations)), len(conversations))
    seconds = time.time() - started
    tokens = sum(o.completion_tokens for o in outputs)
    return outputs, {
        "seconds": round(seconds, 2),
        "examples_per_second": round(len(outputs) / seconds, 3) if seconds else None,
        "generated_tokens_per_second": round(tokens / seconds, 1) if seconds else None,
        "mean_completion_tokens": round(tokens / max(len(outputs), 1), 1),
    }


def run_remote_variant(
    client: Any, conversations: list[list[dict[str, str]]], *, max_new_tokens: int
) -> tuple[list[Any], dict[str, float]]:
    started = time.time()
    outputs = client.complete_many(conversations, max_tokens=max_new_tokens)
    seconds = time.time() - started
    tokens = sum(o.completion_tokens for o in outputs)
    return outputs, {
        "seconds": round(seconds, 2),
        "examples_per_second": round(len(outputs) / seconds, 3) if seconds else None,
        "generated_tokens_per_second": round(tokens / seconds, 1) if seconds else None,
        "mean_completion_tokens": round(tokens / max(len(outputs), 1), 1),
    }


def evaluate(
    *,
    run_dir: str | Path | None = None,
    model: str | None = None,
    dataset_dir: str | Path | None = None,
    split: str | None = None,
    task_name: str | None = None,
    max_samples: int | None = None,
    batch_size: int | None = None,
    max_new_tokens: int | None = None,
    baselines: list[str] | None = None,
    few_shot_k: int | None = None,
    device: str | None = None,
    output_dir: str | Path | None = None,
    remote: RemoteSettings | None = None,
) -> dict[str, Any]:
    """Evaluate a training run, a standalone/merged model, or a hosted API model on held-out data.

    Variants are ``(name, adapter, few_shot)``. For a run, baselines use the same weights with the adapter
    disabled, so the comparison isolates exactly what fine-tuning changed. Remote models (e.g. Groq) are scored
    with the same prompts and task scorer, which makes them a like-for-like reference point.
    """
    if sum(x is not None for x in (run_dir, model, remote)) != 1:
        raise ValueError("pass exactly one of run_dir, model or remote")
    lm: LoadedModel | None = None
    client: Any = None
    if run_dir is not None:
        lm, cfg = load_run(run_dir, device=device)
        ev = cfg.eval
        dataset_dir = Path(dataset_dir or cfg.data.dataset_dir)
        split, task = split or ev.split, get_task(task_name or ev.task)
        baselines = ev.baselines if baselines is None else baselines
        few_shot_k = few_shot_k or ev.few_shot_k
        batch_size, max_new_tokens = batch_size or ev.batch_size, max_new_tokens or ev.max_new_tokens
        max_samples = max_samples or ev.max_samples
        out_dir = Path(output_dir or Path(run_dir) / "eval" / split)
        variants = [("finetuned", "finetuned", False)] + [
            (f"base_{b}", None, b == "few_shot") for b in baselines
        ]
        identity = {
            "run": Path(run_dir).name,
            "model": cfg.model.name_or_path,
            "method": cfg.method,
            "family": lm.resolved.family.name,
        }
        files = {"train": cfg.data.train_file, "validation": cfg.data.eval_file, "test": cfg.data.test_file}
    else:
        if dataset_dir is None:
            raise ValueError("evaluating a standalone or remote model needs dataset_dir")
        dataset_dir, split = Path(dataset_dir), split or "test"
        task = get_task(task_name or "clinical_extraction")
        few_shot_k = few_shot_k or 3
        variants = [("zero_shot", None, False)] + (
            [("few_shot", None, True)] if "few_shot" in (baselines or []) else []
        )
        files = {name: f"{name}.jsonl" for name in ("train", "validation", "test")}
        if model is not None:
            lm = load_for_inference(str(model), device=device or "auto")
            batch_size, max_new_tokens = batch_size or 8, max_new_tokens or 512
            identity = {"run": None, "model": model, "method": None, "family": lm.resolved.family.name}
            name = str(model)
        else:
            from llmft.remote import RemoteChatClient

            client = RemoteChatClient(remote)  # type: ignore[arg-type]
            batch_size, max_new_tokens = remote.concurrency, max_new_tokens or remote.max_tokens  # type: ignore[union-attr]
            identity = {"run": None, "model": client.name, "method": "api", "family": "remote"}
            name = client.name
        out_dir = Path(output_dir or Path("reports") / "eval" / slugify(name) / split)

    records = read_jsonl(dataset_dir / files.get(split, f"{split}.jsonl"), limit=max_samples)
    needs_shots = any(few_shot for *_, few_shot in variants)
    exemplars = few_shot_examples(read_jsonl(dataset_dir / files["train"]), few_shot_k) if needs_shots else []
    log.info("evaluating %d %s examples: %s", len(records), split, [v[0] for v in variants])

    results: dict[str, Any] = {}
    for name, adapter, few_shot in variants:
        conversations = [
            with_few_shot(r["messages"][:-1], exemplars) if few_shot else r["messages"][:-1] for r in records
        ]
        log.info("variant %s", name)
        if client is not None:
            outputs, latency = run_remote_variant(client, conversations, max_new_tokens=max_new_tokens)
        else:
            outputs, latency = run_variant(
                lm, adapter, conversations, batch_size=batch_size, max_new_tokens=max_new_tokens
            )
        rows, summary = _variant_scores(task, records, outputs)
        write_jsonl(out_dir / f"predictions_{name}.jsonl", rows)
        results[name] = {**summary, "latency": latency}
        log.info(
            "variant %s: %s=%.4f",
            name,
            task.headline_metric,
            summary["metrics"].get(task.headline_metric, 0.0),
        )

    report = {
        **identity,
        "task": task.name,
        "headline_metric": task.headline_metric,
        "split": split,
        "n": len(records),
        "dataset_dir": str(dataset_dir),
        "hardware": lm.hw.as_dict() if lm else {"name": f"{client.name} API", "device": "api"},
        "decoding": {
            "strategy": "greedy"
            if lm
            else f"temperature={remote.temperature}, reasoning_effort={remote.reasoning_effort}",
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "few_shot_k": len(exemplars),
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "variants": results,
    }
    if client is not None:
        report["usage"] = {k: round(v, 1) for k, v in client.usage.items()}
    write_json(out_dir / "metrics.json", report)
    (out_dir / "report.md").write_text(render_eval_report(report, out_dir), encoding="utf-8")
    log.info("wrote %s", out_dir / "report.md")
    if lm is not None:
        hw = lm.hw
        del lm
        empty_cache(hw)
    return report

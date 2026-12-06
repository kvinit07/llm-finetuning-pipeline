"""Merge a trained adapter into its base model and verify the result numerically.

The merged model is a plain ``transformers`` checkpoint that any runtime (vLLM, TGI, llama.cpp conversion,
plain ``from_pretrained``) can serve without PEFT. QLoRA adapters are merged into the *full-precision* base,
never into 4-bit weights, which would compound quantisation error.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from llmft.config import TrainConfig, load_config
from llmft.data.formatting import ChatFormatter
from llmft.hardware import detect_hardware, empty_cache, resolve_precision
from llmft.models.loading import load_model, load_tokenizer, resolve_model, stop_token_ids
from llmft.utils import get_logger, read_json, read_jsonl, write_json

log = get_logger("merge")

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class MergeVerificationError(RuntimeError):
    pass


def _probe_batch(
    cfg: TrainConfig, formatter: ChatFormatter, device: torch.device, n: int = 4
) -> dict[str, torch.Tensor]:
    data_dir = Path(cfg.data.dataset_dir)
    path = next(
        (
            data_dir / f
            for f in (cfg.data.test_file, cfg.data.eval_file, cfg.data.train_file)
            if (data_dir / f).exists()
        ),
        None,
    )
    records = read_jsonl(path, limit=n) if path else []
    texts = [formatter.render_prompt(r["messages"]) for r in records] or ["Hello, world."]
    tokenizer = formatter.tokenizer
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
    finally:
        tokenizer.padding_side = "right"
    return {k: v.to(device) for k, v in enc.items()}


@torch.inference_mode()
def _logits(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    logits = model(**batch).logits.float()
    return logits[batch["attention_mask"].bool()]


def merge_run(
    run_dir: str | Path,
    out_dir: str | Path | None = None,
    *,
    dtype: str = "fp32",
    save_dtype: str = "bf16",
    device: str = "cpu",
    verify: bool = True,
    max_shard_size: str = "2GB",
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml", TrainConfig)
    out = Path(out_dir or run_dir / "merged")
    started = time.time()
    hw = detect_hardware(device)
    precision = resolve_precision(hw, dtype)
    resolved = resolve_model(
        cfg.model.name_or_path, cfg.model.family, cfg.model.revision, cfg.model.trust_remote_code
    )
    tokenizer = load_tokenizer(resolved, source=run_dir / "adapter")
    formatter = ChatFormatter(tokenizer, resolved.family)

    base = load_model(
        resolved,
        hw,
        precision,
        quantize_4bit=False,
        attn_implementation=cfg.model.attn_implementation,
        for_training=False,
    )
    model = PeftModel.from_pretrained(base, run_dir / "adapter", is_trainable=False).eval()
    batch = _probe_batch(cfg, formatter, next(model.parameters()).device)
    reference = _logits(model, batch) if verify else None

    merged = model.merge_and_unload().eval()
    report: dict[str, Any] = {
        "run": run_dir.name,
        "method": cfg.method,
        "base_model": resolved.path,
        "merge_dtype": precision.name,
        "save_dtype": save_dtype,
    }
    if verify:
        after = _logits(merged, batch)
        diff = (reference - after).abs().max().item()
        scale = max(1.0, reference.abs().max().item())
        tolerance = (1e-4 if precision.name == "fp32" else 2e-2) * scale
        agreement = (reference.argmax(-1) == after.argmax(-1)).float().mean().item()
        report["verify_merge"] = {
            "max_abs_logit_diff": diff,
            "tolerance": tolerance,
            "top1_agreement": agreement,
        }
        log.info(
            "merge check: max |Δlogit| = %.2e (tolerance %.2e), top-1 agreement %.4f",
            diff,
            tolerance,
            agreement,
        )
        if diff > tolerance:
            raise MergeVerificationError(
                f"merged model deviates from adapter model: {diff:.3e} > {tolerance:.3e}"
            )

    merged = merged.to(_DTYPES[save_dtype])
    # Runtimes such as vLLM/TGI stop on generation_config.eos_token_id; include every end-of-turn token.
    merged.generation_config.eos_token_id = stop_token_ids(tokenizer, resolved.family, merged)
    merged.generation_config.pad_token_id = tokenizer.pad_token_id
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, max_shard_size=max_shard_size)
    tokenizer.save_pretrained(out)

    if verify:
        reloaded = (
            AutoModelForCausalLM.from_pretrained(
                out, dtype=torch.float32, trust_remote_code=cfg.model.trust_remote_code
            )
            .to(batch["input_ids"].device)
            .eval()
        )
        after_reload = _logits(reloaded, batch)
        report["verify_reload"] = {
            "max_abs_logit_diff": (reference - after_reload).abs().max().item(),
            "top1_agreement": (reference.argmax(-1) == after_reload.argmax(-1)).float().mean().item(),
            "note": f"includes {save_dtype} rounding of the saved weights",
        }
        del reloaded
    report["seconds"] = round(time.time() - started, 1)
    report["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_json(out / "merge_report.json", report)
    (out / "README.md").write_text(_model_card(run_dir, cfg, resolved.path, report), encoding="utf-8")
    log.info("merged model written to %s", out)
    del merged, model, base
    empty_cache(hw)
    return report


def _model_card(run_dir: Path, cfg: TrainConfig, base: str, report: dict[str, Any]) -> str:
    manifest = read_json(run_dir / "manifest.json") if (run_dir / "manifest.json").exists() else {}
    metrics_path = run_dir / "eval" / cfg.eval.split / "metrics.json"
    lines = [
        f"# {run_dir.name} (merged)",
        "",
        f"Fine-tuned from `{base}` with **{cfg.method.upper()}** using `llmft`. The adapter has been merged into "
        "the base weights, so this is a standalone `transformers` model.",
        "",
        "## Lineage",
        "",
        f"- Base model: `{base}`",
        f"- Method: {manifest.get('method_description', cfg.method)}",
        f"- Training data: `{cfg.data.dataset_dir}` (train sha256 `{manifest.get('data', {}).get('train_sha256', '?')[:16]}…`)",
        f"- Trainable parameters: {manifest.get('parameters', {}).get('trainable_pct', '?')}%",
        f"- Merge verification: {report.get('verify_merge', 'skipped')}",
    ]
    if cfg.method == "qlora":
        lines.append(
            "- Note: the adapter was trained against an NF4-quantised base and merged into the "
            "full-precision base; re-run `llmft eval --model <this dir>` to confirm task metrics."
        )
    if metrics_path.exists():
        variants = read_json(metrics_path)["variants"]
        lines += [
            "",
            "## Evaluation (adapter, before merge)",
            "",
            "| variant | F1 | exact match | JSON valid |",
            "|---|---:|---:|---:|",
        ]
        for name, v in variants.items():
            m = v["metrics"]
            lines.append(
                f"| {name} | {m.get('f1', 0):.3f} | {m.get('exact_match', 0):.3f} | {m.get('json_valid', 0):.3f} |"
            )
    lines += [
        "",
        "## Usage",
        "",
        "```bash",
        "# OpenAI-compatible server (this repo)",
        f"llmft serve --base {run_dir / 'merged'}",
        "# or vLLM",
        f"vllm serve {run_dir / 'merged'}",
        "```",
        "",
        "## Intended use and limitations",
        "",
        "Trained on synthetic clinical notes for structured extraction. Not a medical device; outputs must be "
        "reviewed by qualified staff. Validate on your own data distribution before any production use.",
    ]
    return "\n".join(lines) + "\n"

"""Training runner: config -> tokenised data -> (quantised) base + PEFT adapter -> HF Trainer -> run directory.

Run directory layout::

    runs/<run_name>/
      config.yaml          resolved training config
      adapter/             PEFT adapter weights + tokenizer (the deployable artifact)
      checkpoints/         intermediate Trainer checkpoints (resumable)
      train_log.jsonl      loss / lr / eval_loss history
      manifest.json        lineage: data hashes, model, hardware, versions, params, timings, metrics
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments

from llmft.config import TrainConfig, dump_config
from llmft.data.formatting import ChatFormatter, CompletionCollator, SFTDataset
from llmft.hardware import (
    check_single_process_multi_gpu,
    default_optimizer,
    detect_hardware,
    empty_cache,
    peak_memory_gb,
    reset_peak_memory,
    resolve_precision,
)
from llmft.models.loading import load_model, load_tokenizer, resolve_model
from llmft.train.peft_factory import METHOD_DESCRIPTIONS, build_peft_config
from llmft.utils import (
    environment_info,
    get_logger,
    is_main_process,
    read_jsonl,
    seed_everything,
    sha256_file,
    slugify,
    write_json,
)

log = get_logger("train")


class JsonlLogger(TrainerCallback):
    """Streams Trainer logs to ``train_log.jsonl`` so long runs can be monitored (``tail -f``)."""

    def __init__(self, path: Path, append: bool = False):
        self.path = path
        if not append and is_main_process():
            self.path.write_text("", encoding="utf-8")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and state.is_world_process_zero:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": state.global_step, "epoch": state.epoch, **logs}) + "\n")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        items = [_jsonable(v) for v in value]
        return sorted(items, key=str) if isinstance(value, set) else items
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def run_dir_for(cfg: TrainConfig, display_name: str) -> Path:
    return Path(cfg.output_root) / (cfg.run_name or slugify(f"{display_name}-{cfg.method}"))


_RUN_ARTIFACTS = ("adapter", "checkpoints", "eval", "merged", "manifest.json", "train_log.jsonl")


def _clear_run_dir(run_dir: Path) -> None:
    """Remove a previous run's outputs so stale checkpoints or metrics can't mix with the new run."""
    for name in _RUN_ARTIFACTS:
        path = run_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def run_training(cfg: TrainConfig, overwrite: bool = False) -> Path:
    started = time.time()
    seed_everything(cfg.seed)
    hw = detect_hardware(cfg.device)
    check_single_process_multi_gpu(hw, cfg.method)
    precision = resolve_precision(hw, cfg.model.dtype)
    resolved = resolve_model(
        cfg.model.name_or_path, cfg.model.family, cfg.model.revision, cfg.model.trust_remote_code
    )

    run_dir = run_dir_for(cfg, resolved.display_name)
    resuming = bool(cfg.training.resume_from_checkpoint)
    if (run_dir / "adapter").exists() and not overwrite and not resuming:
        raise FileExistsError(f"{run_dir} already has a trained adapter; pass --overwrite or change run_name")
    if is_main_process():
        if overwrite and not resuming:
            _clear_run_dir(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        dump_config(cfg, run_dir / "config.yaml")
    log.info(
        "run %s | %s | %s on %s (%s)",
        run_dir.name,
        METHOD_DESCRIPTIONS[cfg.method],
        resolved.path,
        hw.name,
        precision.name,
    )

    tokenizer = load_tokenizer(resolved)
    formatter = ChatFormatter(tokenizer, resolved.family)
    data_dir = Path(cfg.data.dataset_dir)
    train_path, eval_path = data_dir / cfg.data.train_file, data_dir / cfg.data.eval_file
    train_ds, train_stats = SFTDataset.from_records(
        read_jsonl(train_path, limit=cfg.data.max_train_samples), formatter, cfg.data.max_seq_length
    )
    if len(train_ds) == 0:
        raise ValueError("no training examples fit in max_seq_length")
    eval_ds, eval_stats = None, {}
    if eval_path.exists():
        eval_ds, eval_stats = SFTDataset.from_records(
            read_jsonl(eval_path, limit=cfg.data.max_eval_samples), formatter, cfg.data.max_seq_length
        )
    has_eval = eval_ds is not None and len(eval_ds) > 0
    log.info(
        "train examples: %d (p95 %d tokens) | eval examples: %d",
        len(train_ds),
        train_stats["length_p95"],
        len(eval_ds) if eval_ds else 0,
    )

    model = load_model(
        resolved,
        hw,
        precision,
        quantize_4bit=cfg.method == "qlora",
        quantization=cfg.quantization,
        attn_implementation=cfg.model.attn_implementation,
        for_training=True,
    )
    gc_kwargs = {"use_reentrant": False}
    if cfg.method == "qlora":
        # Casts norms/embeddings to fp32 for stability and enables input grads for gradient checkpointing.
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.training.gradient_checkpointing,
            gradient_checkpointing_kwargs=gc_kwargs,
        )
    elif cfg.training.gradient_checkpointing:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs=gc_kwargs)
        else:  # transformers < 5.x
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        model.enable_input_require_grads()

    peft_config = build_peft_config(cfg.method, cfg.peft, resolved.family)
    model = get_peft_model(model, peft_config)
    trainable, total = model.get_nb_trainable_parameters()
    log.info("trainable params: %s / %s (%.3f%%)", f"{trainable:,}", f"{total:,}", 100 * trainable / total)

    t = cfg.training
    save_steps = t.save_steps or t.eval_steps
    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        run_name=run_dir.name,
        num_train_epochs=t.num_epochs,
        max_steps=t.max_steps,
        per_device_train_batch_size=t.per_device_batch_size,
        per_device_eval_batch_size=t.per_device_eval_batch_size or t.per_device_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler,
        warmup_steps=t.warmup_ratio,  # a float in [0, 1) is a ratio of total steps
        weight_decay=t.weight_decay,
        max_grad_norm=t.max_grad_norm,
        optim=default_optimizer(hw, cfg.method) if t.optim == "auto" else t.optim,
        bf16=precision.trainer_bf16,
        fp16=precision.trainer_fp16,
        use_cpu=hw.device == "cpu",
        logging_steps=t.logging_steps,
        logging_first_step=True,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=t.eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=t.save_total_limit,
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        train_sampling_strategy="group_by_length" if t.group_by_length else "random",
        dataloader_num_workers=t.dataloader_num_workers,
        dataloader_pin_memory=hw.device == "cuda",
        remove_unused_columns=False,
        label_names=["labels"],
        ddp_find_unused_parameters=False,
        report_to=t.report_to or "none",
        seed=cfg.seed,
        data_seed=cfg.seed,
    )
    callbacks: list[TrainerCallback] = [JsonlLogger(run_dir / "train_log.jsonl", append=resuming)]
    if has_eval and t.early_stopping_patience:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=t.early_stopping_patience))

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds if has_eval else None,
        data_collator=CompletionCollator(tokenizer.pad_token_id, 8 if hw.device == "cuda" else None),
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    reset_peak_memory(hw)
    train_started = time.time()
    result = trainer.train(resume_from_checkpoint=t.resume_from_checkpoint)
    train_seconds = time.time() - train_started
    peak_gb = peak_memory_gb(hw)
    final_eval = trainer.evaluate() if has_eval else {}

    adapter_dir = run_dir / "adapter"
    if not trainer.is_world_process_zero():  # under DDP only rank 0 writes artifacts
        del trainer, model
        return run_dir
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    manifest = {
        "run_name": run_dir.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": cfg.method,
        "method_description": METHOD_DESCRIPTIONS[cfg.method],
        "model": {
            "name_or_path": cfg.model.name_or_path,
            "resolved_path": resolved.path,
            "family": resolved.family.name,
            "preset": resolved.preset.key if resolved.preset else None,
            "system_prompt_merged": formatter.merge_system,
        },
        "hardware": hw.as_dict(),
        "precision": precision.name,
        "parameters": {
            "trainable": trainable,
            "total": total,
            "trainable_pct": round(100 * trainable / total, 4),
        },
        "peft_config": _jsonable(peft_config.to_dict()),
        "data": {
            "dataset_dir": str(data_dir),
            "train_sha256": sha256_file(train_path),
            "eval_sha256": sha256_file(eval_path) if eval_path.exists() else None,
            "train": train_stats,
            "eval": eval_stats,
        },
        "training": {
            "global_steps": result.global_step,
            "epochs": round(trainer.state.epoch or 0, 3),
            "train_loss": result.training_loss,
            "train_seconds": round(train_seconds, 1),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_eval_loss": trainer.state.best_metric,
            "final_eval": final_eval,
            "peak_memory_gb": round(peak_gb, 2) if peak_gb is not None else None,
        },
        "environment": environment_info(),
        "wall_seconds": round(time.time() - started, 1),
    }
    write_json(run_dir / "manifest.json", manifest)
    log.info(
        "saved adapter to %s (train_loss=%.4f, eval_loss=%s)",
        adapter_dir,
        result.training_loss,
        f"{final_eval.get('eval_loss', float('nan')):.4f}" if final_eval else "n/a",
    )
    del trainer, model
    empty_cache(hw)
    return run_dir

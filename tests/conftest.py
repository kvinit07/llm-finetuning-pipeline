"""Shared fixtures. Everything is offline: tiny models and synthetic data are built into pytest tmp dirs."""

from __future__ import annotations

import os

os.environ.setdefault("LLMFT_LOG_LEVEL", "WARNING")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path
from typing import Any

import pytest

from llmft.config import TrainConfig, _deep_merge

FAMILIES = ("llama3", "qwen", "mistral")


def make_train_config(
    model_path: Path, dataset_dir: Path, output_root: Path, **overrides: Any
) -> TrainConfig:
    data: dict[str, Any] = {
        "run_name": "test-run",
        "output_root": str(output_root),
        "device": "cpu",
        "method": "lora",
        "model": {"name_or_path": str(model_path)},
        "data": {"dataset_dir": str(dataset_dir), "max_train_samples": 32, "max_eval_samples": 8},
        "training": {
            "max_steps": 4,
            "per_device_batch_size": 4,
            "gradient_accumulation_steps": 1,
            "eval_steps": 2,
            "logging_steps": 2,
            "learning_rate": 1e-3,
            "early_stopping_patience": None,
        },
        "eval": {"max_samples": 4, "batch_size": 4, "max_new_tokens": 16, "baselines": ["zero_shot"]},
    }
    return TrainConfig.model_validate(_deep_merge(data, overrides))


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory) -> dict[str, Path]:
    from llmft.models.tiny import build_all

    paths = build_all(tmp_path_factory.mktemp("models"))
    return {p.name.removeprefix("tiny-"): p for p in paths}


@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory) -> Path:
    from llmft.config import DatasetBuildConfig
    from llmft.data.builder import build_dataset

    out = tmp_path_factory.mktemp("data") / "clinical"
    build_dataset(
        DatasetBuildConfig(
            name="test",
            output_dir=out,
            sources=[{"type": "synthetic", "generator": "clinical_notes", "num_examples": 200}],
        )
    )
    return out


@pytest.fixture(scope="session")
def qlora_supported(tiny_models) -> bool:
    """True when bitsandbytes can load and run a 4-bit model on this machine's CPU."""
    try:
        import torch

        from llmft.hardware import detect_hardware, resolve_precision
        from llmft.models.loading import load_model, resolve_model

        hw = detect_hardware("cpu")
        model = load_model(
            resolve_model(str(tiny_models["qwen"])), hw, resolve_precision(hw), quantize_4bit=True
        )
        model(input_ids=torch.tensor([[1, 2, 3]]))
        return True
    except Exception:
        return False


@pytest.fixture
def skip_without_4bit(qlora_supported):
    def _check(method: str = "qlora") -> None:
        if method == "qlora" and not qlora_supported:
            pytest.skip("bitsandbytes 4-bit kernels are not available on this machine")

    return _check


@pytest.fixture(scope="session")
def overfit_dataset(tmp_path_factory, dataset_dir) -> Path:
    """Four examples used as train, validation and test: a model that learns them must reproduce them."""
    from llmft.utils import read_jsonl, write_jsonl

    out = tmp_path_factory.mktemp("overfit-data")
    records = read_jsonl(dataset_dir / "train.jsonl", limit=4)
    for split in ("train", "validation", "test"):
        write_jsonl(out / f"{split}.jsonl", records)
    return out


@pytest.fixture(scope="session")
def overfit_run(tmp_path_factory, tiny_models, overfit_dataset):
    """Factory returning a LoRA run (per family) trained until it memorises the overfit dataset."""
    from llmft.train.runner import run_training

    root = tmp_path_factory.mktemp("overfit-runs")
    cache: dict[str, Path] = {}

    def _get(family: str) -> Path:
        if family not in cache:
            cfg = make_train_config(
                tiny_models[family],
                overfit_dataset,
                root,
                run_name=f"overfit-{family}",
                peft={"r": 16, "alpha": 32, "dropout": 0.0},
                data={"max_train_samples": None, "max_eval_samples": None},
                training={
                    "max_steps": 300,
                    "learning_rate": 1e-2,
                    "warmup_ratio": 0.0,
                    "lr_scheduler": "constant",
                    "eval_steps": 1000,
                    "logging_steps": 100,
                    "gradient_checkpointing": False,
                },
                eval={"max_samples": None, "max_new_tokens": 200},
            )
            cache[family] = run_training(cfg)
        return cache[family]

    return _get

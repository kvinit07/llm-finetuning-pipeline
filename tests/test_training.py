import json
import shutil

import pytest
import torch

from llmft.eval.runner import evaluate
from llmft.hardware import detect_hardware, resolve_precision
from llmft.models.loading import load_model, resolve_model
from llmft.train.runner import run_training
from llmft.utils import read_json

from .conftest import FAMILIES, make_train_config

METHODS = ("lora", "qlora", "dora", "ia3")


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("method", METHODS)
def test_every_family_trains_with_every_method(
    tiny_models, dataset_dir, tmp_path, family, method, skip_without_4bit
):
    skip_without_4bit(method)
    cfg = make_train_config(
        tiny_models[family],
        dataset_dir,
        tmp_path,
        method=method,
        run_name=f"{family}-{method}",
        training={"gradient_checkpointing": True},
    )
    run_dir = run_training(cfg)
    adapter_cfg = json.loads((run_dir / "adapter" / "adapter_config.json").read_text())
    assert adapter_cfg["peft_type"] == ("IA3" if method == "ia3" else "LORA")
    assert adapter_cfg.get("use_dora", False) == (method == "dora")
    assert (run_dir / "adapter" / "adapter_model.safetensors").exists()
    manifest = read_json(run_dir / "manifest.json")
    assert manifest["method"] == method and manifest["model"]["family"] == family
    assert 0 < manifest["parameters"]["trainable"] < manifest["parameters"]["total"]
    assert manifest["data"]["train_sha256"] and manifest["environment"]["peft"]
    assert torch.isfinite(torch.tensor(manifest["training"]["train_loss"]))
    log_lines = (run_dir / "train_log.jsonl").read_text().splitlines()
    assert any("eval_loss" in line for line in log_lines)


def test_qlora_loads_the_base_in_4bit(tiny_models, skip_without_4bit):
    skip_without_4bit()
    bnb = pytest.importorskip("bitsandbytes")
    hw = detect_hardware("cpu")
    model = load_model(
        resolve_model(str(tiny_models["llama3"])), hw, resolve_precision(hw), quantize_4bit=True
    )
    assert any(isinstance(m, bnb.nn.Linear4bit) for m in model.modules())


def test_existing_run_is_not_overwritten_by_accident(tiny_models, dataset_dir, tmp_path):
    cfg = make_train_config(tiny_models["qwen"], dataset_dir, tmp_path, training={"max_steps": 1})
    run_dir = run_training(cfg)
    with pytest.raises(FileExistsError):
        run_training(cfg)
    stale = [run_dir / "checkpoints" / "checkpoint-999", run_dir / "eval" / "test", run_dir / "merged"]
    for path in stale:
        path.mkdir(parents=True, exist_ok=True)
    run_training(cfg, overwrite=True)
    assert not any(path.exists() for path in stale)  # old checkpoints/metrics can't leak into the new run
    assert (run_dir / "adapter" / "adapter_config.json").exists()


def test_resume_continues_from_checkpoint_and_keeps_the_log(tiny_models, dataset_dir, tmp_path):
    first = make_train_config(
        tiny_models["qwen"],
        dataset_dir,
        tmp_path,
        training={"max_steps": 4, "save_steps": 2, "logging_steps": 1},
    )
    run_dir = run_training(first)
    resumed = make_train_config(
        tiny_models["qwen"],
        dataset_dir,
        tmp_path,
        training={"max_steps": 6, "save_steps": 2, "logging_steps": 1, "resume_from_checkpoint": True},
    )
    run_training(resumed)
    steps = [json.loads(line)["step"] for line in (run_dir / "train_log.jsonl").read_text().splitlines()]
    assert min(steps) <= 1 and max(steps) == 6  # history from before the resume is preserved
    assert read_json(run_dir / "manifest.json")["training"]["global_steps"] == 6


def test_eval_reads_the_configured_data_files(tiny_models, dataset_dir, tmp_path):
    custom = tmp_path / "custom-data"
    custom.mkdir()
    for split, name in (("train", "train_v2"), ("validation", "dev"), ("test", "holdout")):
        shutil.copy(dataset_dir / f"{split}.jsonl", custom / f"{name}.jsonl")
    cfg = make_train_config(
        tiny_models["qwen"],
        custom,
        tmp_path,
        data={"train_file": "train_v2.jsonl", "eval_file": "dev.jsonl", "test_file": "holdout.jsonl"},
        training={"max_steps": 1},
        eval={"baselines": ["few_shot"], "few_shot_k": 1, "max_new_tokens": 4},
    )
    report = evaluate(run_dir=run_training(cfg), device="cpu")
    assert set(report["variants"]) == {"finetuned", "base_few_shot"} and report["n"] == 4


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_learns_and_eval_measures_it(overfit_run, family):
    """End-to-end correctness: masking, stop tokens, batched generation, decoding and scoring.

    The adapter is trained on 4 examples until it memorises them; generation must reproduce the exact JSON
    targets and stop on the end-of-turn token, while the same weights with the adapter disabled score ~0.
    """
    report = evaluate(run_dir=overfit_run(family), device="cpu")
    finetuned, base = report["variants"]["finetuned"], report["variants"]["base_zero_shot"]
    assert finetuned["metrics"]["exact_match"] == 1.0
    assert finetuned["metrics"]["f1"] == 1.0
    assert finetuned["finish_reasons"] == {"stop": 4}
    assert base["metrics"]["f1"] < 0.2
    assert (overfit_run(family) / "eval" / "test" / "report.md").exists()

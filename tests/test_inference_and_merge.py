import pytest
import torch

from llmft.deploy.merge import merge_run
from llmft.eval.runner import evaluate, few_shot_examples, with_few_shot
from llmft.inference import Generator, load_for_inference
from llmft.train.runner import run_training
from llmft.utils import read_json, read_jsonl

from .conftest import make_train_config


@pytest.mark.parametrize("family", ["llama3", "mistral"])
def test_left_padded_batch_matches_single_prompt_logits(tiny_models, dataset_dir, family):
    lm = load_for_inference(str(tiny_models[family]), device="cpu", dtype="fp32")
    conversations = [r["messages"][:-1] for r in read_jsonl(dataset_dir / "test.jsonl", limit=3)]
    generator = Generator(lm)
    batch = generator._encode(conversations)
    with torch.inference_mode():
        batched = lm.model(**batch).logits[:, -1]
        for i, conversation in enumerate(conversations):
            single = lm.model(**generator._encode([conversation])).logits[:, -1]
            assert torch.allclose(batched[i], single[0], atol=1e-4), f"row {i} differs"


def test_few_shot_prompt_cycles_difficulties_and_keeps_system_first(dataset_dir):
    train = read_jsonl(dataset_dir / "train.jsonl")
    shots = few_shot_examples(train, 3)
    assert [s["meta"]["difficulty"] for s in shots] == ["easy", "medium", "hard"]
    query = read_jsonl(dataset_dir / "test.jsonl", limit=1)[0]["messages"][:-1]
    messages = with_few_shot(query, shots)
    assert messages[0]["role"] == "system" and messages[-1] == query[-1]
    assert [m["role"] for m in messages[1:]] == ["user", "assistant"] * 3 + ["user"]


def test_run_evaluation_loads_the_trained_revision(tiny_models, dataset_dir, tmp_path, monkeypatch):
    import llmft.inference as inference

    run_dir = run_training(
        make_train_config(
            tiny_models["qwen"],
            dataset_dir,
            tmp_path,
            model={"revision": "abc123"},
            training={"max_steps": 1},
        )
    )
    seen = {}
    real_resolve = inference.resolve_model

    def spy(name, family="auto", revision=None, trust_remote_code=False):
        seen.update(revision=revision, trust_remote_code=trust_remote_code)
        return real_resolve(name, family, revision, trust_remote_code)

    monkeypatch.setattr(inference, "resolve_model", spy)
    inference.load_run(run_dir, device="cpu")
    assert seen == {"revision": "abc123", "trust_remote_code": False}


def test_adapters_of_different_types_cannot_share_a_base(tiny_models, dataset_dir, tmp_path):
    runs = {
        m: run_training(
            make_train_config(
                tiny_models["qwen"], dataset_dir, tmp_path, method=m, run_name=m, training={"max_steps": 1}
            )
        )
        for m in ("lora", "ia3")
    }
    with pytest.raises(ValueError, match="different PEFT types"):
        load_for_inference(
            str(tiny_models["qwen"]), {m: str(p / "adapter") for m, p in runs.items()}, device="cpu"
        )


@pytest.mark.parametrize("method", ["lora", "qlora", "dora", "ia3"])
def test_merge_is_numerically_equivalent(tiny_models, dataset_dir, tmp_path, method, skip_without_4bit):
    skip_without_4bit(method)
    run_dir = run_training(
        make_train_config(
            tiny_models["mistral"],
            dataset_dir,
            tmp_path,
            method=method,
            training={"max_steps": 3, "learning_rate": 5e-3},
        )
    )
    report = merge_run(run_dir, save_dtype="fp32")
    assert report["verify_merge"]["max_abs_logit_diff"] <= report["verify_merge"]["tolerance"]
    assert report["verify_reload"]["top1_agreement"] == 1.0
    merged = run_dir / "merged"
    assert (merged / "model.safetensors").exists() and (merged / "README.md").exists()
    assert set(read_json(merged / "generation_config.json")["eos_token_id"]) >= {2}  # </s>


@pytest.mark.slow
def test_merged_artifact_reproduces_the_adapter(overfit_run, overfit_dataset, tmp_path):
    run_dir = overfit_run("qwen")
    merge_run(run_dir, tmp_path / "merged", save_dtype="fp32")
    report = evaluate(
        model=str(tmp_path / "merged"),
        dataset_dir=overfit_dataset,
        device="cpu",
        max_new_tokens=200,
        output_dir=tmp_path / "eval",
    )
    assert report["variants"]["zero_shot"]["metrics"]["exact_match"] == 1.0

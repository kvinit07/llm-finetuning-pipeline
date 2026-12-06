from pathlib import Path

import yaml
from typer.testing import CliRunner

from llmft.cli import app
from llmft.train.runner import run_training

from .conftest import make_train_config

runner = CliRunner(env={"COLUMNS": "200"})


def test_help_and_model_presets():
    assert runner.invoke(app, ["--help"]).exit_code == 0
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    for name in ("llama3.1-8b-instruct", "qwen2.5-7b-instruct", "mistral-7b-instruct-v0.3", "qlora"):
        assert name in result.output


def test_data_build_with_overrides(tmp_path: Path):
    config = tmp_path / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "name": "cli-test",
                "output_dir": str(tmp_path / "out"),
                "sources": [{"type": "synthetic", "generator": "clinical_notes", "num_examples": 500}],
            }
        )
    )
    result = runner.invoke(
        app, ["data", "build", "--config", str(config), "--set", "sources.0.num_examples=40"]
    )
    assert result.exit_code == 0, result.output
    total = sum(
        len((tmp_path / "out" / f"{s}.jsonl").read_text().splitlines())
        for s in ("train", "validation", "test")
    )
    assert total == 40


def test_data_inspect_shows_the_loss_mask(tiny_models, dataset_dir):
    result = runner.invoke(
        app, ["data", "inspect", "--dataset-dir", str(dataset_dir), "--model", str(tiny_models["mistral"])]
    )
    assert result.exit_code == 0, result.output
    assert "trained completion" in result.output and "tokens_trainable" in result.output


def test_report_builds_leaderboard(tiny_models, dataset_dir, tmp_path):
    run_training(
        make_train_config(tiny_models["qwen"], dataset_dir, tmp_path / "runs", training={"max_steps": 1})
    )
    out = tmp_path / "board.md"
    result = runner.invoke(app, ["report", "--runs-dir", str(tmp_path / "runs"), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "test-run" in out.read_text() and out.with_suffix(".json").exists()


def test_train_flags_are_used_verbatim(tiny_models, dataset_dir, tmp_path):
    config = tmp_path / "train.yaml"
    cfg = make_train_config(tiny_models["qwen"], dataset_dir, tmp_path / "runs", training={"max_steps": 1})
    config.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    args = ["train", "--config", str(config), "--run-name", "007", "--set", "model.revision=1234567"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    run_dir = tmp_path / "runs" / "007"  # not "7": flag values are not YAML-parsed
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["model"]["revision"] == "1234567"

from pathlib import Path

import pytest
from pydantic import ValidationError

from llmft.config import (
    DatasetBuildConfig,
    MatrixConfig,
    TrainConfig,
    apply_overrides,
    load_config,
    load_yaml,
)
from llmft.experiments import matrix_configs

REPO = Path(__file__).resolve().parents[1]


def test_base_inheritance_merges_nested_keys(tmp_path):
    (tmp_path / "parent.yaml").write_text("a: 1\nnested: {x: 1, y: 2}\n")
    (tmp_path / "child.yaml").write_text("base: parent.yaml\nnested: {y: 3}\n")
    assert load_yaml(tmp_path / "child.yaml") == {"a": 1, "nested": {"x": 1, "y": 3}}


def test_circular_base_is_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text("base: b.yaml\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\n")
    with pytest.raises(ValueError, match="circular"):
        load_yaml(tmp_path / "a.yaml")


def test_overrides_parse_yaml_values_and_list_indices():
    data = {"training": {"learning_rate": 1.0}, "sources": [{"n": 1}, {"n": 2}]}
    apply_overrides(
        data,
        ["training.learning_rate=3.0e-4", "training.new.flag=true", "sources.1.n=5", "eval.baselines=[a, b]"],
    )
    assert data["training"]["learning_rate"] == 3e-4
    assert data["training"]["new"]["flag"] is True
    assert data["sources"][1]["n"] == 5
    assert data["eval"]["baselines"] == ["a", "b"]


def test_unknown_fields_and_bad_splits_fail_fast():
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(
            {"model": {"name_or_path": "x"}, "data": {"dataset_dir": "d"}, "typo_field": 1}
        )
    with pytest.raises(ValidationError, match=r"sum to 1\.0"):
        DatasetBuildConfig.model_validate(
            {
                "name": "n",
                "output_dir": "o",
                "split": {"train": 0.9, "validation": 0.2, "test": 0.1},
                "sources": [{"type": "synthetic", "generator": "clinical_notes"}],
            }
        )


def test_every_shipped_recipe_validates():
    for path in (REPO / "configs" / "train").glob("*.yaml"):
        load_config(path, TrainConfig)
    load_config(REPO / "configs" / "data" / "clinical_notes.yaml", DatasetBuildConfig)


def test_matrix_expands_models_by_methods_with_method_overrides(monkeypatch):
    monkeypatch.chdir(REPO)
    matrix = load_config(REPO / "configs" / "experiments" / "methods-ablation.yaml", MatrixConfig)
    configs = matrix_configs(matrix)
    assert [c.method for c in configs] == ["lora", "qlora", "dora", "ia3"]
    lr = {c.method: c.training.learning_rate for c in configs}
    assert lr["ia3"] == pytest.approx(3e-3) and lr["lora"] == pytest.approx(2e-4)
    assert len({c.run_name for c in configs}) == 4

"""Typed configuration for every pipeline stage.

Configs are YAML files validated by pydantic. A config may inherit from another with ``base: other.yaml``
(paths are relative to the child file) and any field can be overridden from the CLI with
``--set training.learning_rate=1e-4`` or ``--set sources.0.num_examples=500``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Method = Literal["lora", "qlora", "dora", "ia3"]
DTypeName = Literal["auto", "bf16", "fp16", "fp32"]
DeviceName = Literal["auto", "cuda", "mps", "cpu"]


class StrictModel(BaseModel):
    # coerce_numbers_to_str: `--set model.revision=1234567` arrives from YAML as an int but is a string field.
    model_config = ConfigDict(extra="forbid", protected_namespaces=(), coerce_numbers_to_str=True)


# --------------------------------------------------------------------------------------------- data


class RemoteSettings(StrictModel):
    """An OpenAI-compatible chat endpoint (Groq, OpenAI, vLLM, or the llmft server itself).

    Credentials are never stored in configs: the key is read from ``api_key_env`` (default: the provider's
    variable, e.g. ``GROQ_API_KEY``) and the model falls back to ``<PROVIDER>_MODEL`` (e.g. ``GROQ_MODEL``).
    """

    provider: Literal["groq", "openai", "azure", "local", "custom"] = "groq"
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    #: Azure OpenAI only (defaults: $OPENAI_API_VERSION and a project header when $AZURE_OPENAI_PROJECT_ID is set).
    api_version: str | None = None
    project_header: str = "x-project-id"
    max_tokens: int = Field(
        2048, ge=16, description="Reasoning models spend part of this on hidden reasoning"
    )
    temperature: float | None = 0.0
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    json_mode: bool = False
    concurrency: int = Field(2, ge=1, le=32)
    timeout: float = Field(120.0, gt=0)
    max_retries: int = Field(8, ge=0)
    cache_dir: Path | None = Path(".llmft_cache/remote")


class SourceConfig(StrictModel):
    """One input source. Every source is normalised to ``{"id", "messages", "meta"}`` records."""

    type: Literal["synthetic", "llm_synthetic", "jsonl", "csv", "hf"]
    # synthetic / llm_synthetic
    generator: str | None = None
    num_examples: int = Field(1000, ge=1)
    params: dict[str, Any] = Field(default_factory=dict)
    #: llm_synthetic: the teacher model that writes notes from sampled ground-truth records.
    teacher: RemoteSettings | None = None
    # jsonl / csv / hf
    path: str | None = None
    name: str | None = None
    subset: str | None = None
    split: str = "train"
    format: Literal["messages", "alpaca", "prompt_completion", "sharegpt"] = "messages"
    prompt_column: str = "prompt"
    completion_column: str = "completion"
    system_prompt: str | None = None
    max_records: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def _check_required(self) -> SourceConfig:
        if self.type in {"synthetic", "llm_synthetic"} and not self.generator:
            raise ValueError(f"{self.type} sources need 'generator'")
        if self.type == "llm_synthetic" and self.teacher is None:
            self.teacher = RemoteSettings(temperature=0.8)
        if self.type in {"jsonl", "csv"} and not self.path:
            raise ValueError(f"{self.type} sources need 'path'")
        if self.type == "hf" and not self.name:
            raise ValueError("hf sources need 'name'")
        return self


class ProcessingConfig(StrictModel):
    normalize_unicode: bool = True
    strip_control_tokens: bool = True
    scrub_pii: bool = True
    min_prompt_chars: int = 10
    max_prompt_chars: int = 12000
    min_completion_chars: int = 1
    max_completion_chars: int = 8000
    exact_dedupe: bool = True
    near_dedupe: bool = True
    near_dedupe_threshold: float = Field(0.9, gt=0.0, le=1.0)
    shingle_size: int = Field(5, ge=1)
    num_perm: int = Field(128, ge=16)


class SplitConfig(StrictModel):
    train: float = Field(0.8, gt=0)
    validation: float = Field(0.1, ge=0)
    test: float = Field(0.1, gt=0)
    stratify_by: str | None = "difficulty"

    @model_validator(mode="after")
    def _sums_to_one(self) -> SplitConfig:
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split fractions must sum to 1.0 (got {total})")
        return self


class DatasetBuildConfig(StrictModel):
    name: str
    output_dir: Path
    seed: int = 42
    task: str = "clinical_extraction"
    sources: list[SourceConfig] = Field(min_length=1)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)


# -------------------------------------------------------------------------------------------- train


class ModelConfig(StrictModel):
    name_or_path: str = Field(
        description="Preset key (see `llmft models`), Hugging Face repo id or local dir"
    )
    family: Literal["auto", "llama3", "qwen", "mistral", "generic"] = "auto"
    revision: str | None = None
    trust_remote_code: bool = False
    attn_implementation: str | None = "sdpa"
    dtype: DTypeName = "auto"


class PeftSettings(StrictModel):
    r: int = Field(16, ge=1)
    alpha: int = Field(32, ge=1)
    dropout: float = Field(0.05, ge=0.0, lt=1.0)
    target_modules: list[str] | Literal["auto", "all-linear"] = "auto"
    use_rslora: bool = False
    modules_to_save: list[str] | None = None


class QuantizationSettings(StrictModel):
    quant_type: Literal["nf4", "fp4"] = "nf4"
    double_quant: bool = True
    compute_dtype: DTypeName = "auto"


class DataSettings(StrictModel):
    dataset_dir: Path
    train_file: str = "train.jsonl"
    eval_file: str = "validation.jsonl"
    test_file: str = "test.jsonl"
    max_seq_length: int = Field(1024, ge=32)
    max_train_samples: int | None = Field(None, ge=1)
    max_eval_samples: int | None = Field(None, ge=1)


class TrainingSettings(StrictModel):
    num_epochs: float = Field(2.0, gt=0)
    max_steps: int = -1
    per_device_batch_size: int = Field(4, ge=1)
    per_device_eval_batch_size: int | None = None
    gradient_accumulation_steps: int = Field(4, ge=1)
    learning_rate: float = Field(2e-4, gt=0)
    lr_scheduler: str = "cosine"
    warmup_ratio: float = Field(0.03, ge=0, lt=1)
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    logging_steps: int = Field(10, ge=1)
    eval_steps: int = Field(50, ge=1)
    save_steps: int | None = None
    save_total_limit: int = 2
    early_stopping_patience: int | None = 3
    optim: str = "auto"
    report_to: list[str] = Field(default_factory=list)
    group_by_length: bool = True
    dataloader_num_workers: int = 0
    resume_from_checkpoint: str | bool | None = None


class EvalSettings(StrictModel):
    task: str = "clinical_extraction"
    split: Literal["train", "validation", "test"] = "test"
    max_samples: int | None = Field(None, ge=1)
    batch_size: int = Field(8, ge=1)
    max_new_tokens: int = Field(512, ge=1)
    baselines: list[Literal["zero_shot", "few_shot"]] = Field(default_factory=lambda: ["zero_shot"])
    few_shot_k: int = Field(3, ge=1)


class TrainConfig(StrictModel):
    run_name: str | None = None
    output_root: Path = Path("runs")
    seed: int = 42
    device: DeviceName = "auto"
    method: Method = "lora"
    model: ModelConfig
    peft: PeftSettings = Field(default_factory=PeftSettings)
    quantization: QuantizationSettings = Field(default_factory=QuantizationSettings)
    data: DataSettings
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)


# -------------------------------------------------------------------------------------- experiments


class MatrixConfig(StrictModel):
    """Cartesian product of models x methods on top of a base training config."""

    name: str
    base_config: Path
    models: list[str] = Field(min_length=1)
    methods: list[Method] = Field(min_length=1)
    overrides: dict[str, Any] = Field(default_factory=dict)
    #: Per-method overrides, e.g. IA3 needs a ~10x higher learning rate than LoRA.
    method_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    run_eval: bool = True
    leaderboard: Path = Path("reports/leaderboard.md")


# -------------------------------------------------------------------------------------------- serve


class ServeConfig(StrictModel):
    base_model: str
    adapters: dict[str, str] = Field(default_factory=dict)
    default_model: str | None = None
    family: Literal["auto", "llama3", "qwen", "mistral", "generic"] = "auto"
    revision: str | None = None
    trust_remote_code: bool = False
    device: DeviceName = "auto"
    dtype: DTypeName = "auto"
    load_in_4bit: bool = False
    task: str = "clinical_extraction"
    max_input_tokens: int = Field(4096, ge=16)
    default_max_tokens: int = Field(512, ge=1)
    max_tokens_limit: int = Field(2048, ge=1)
    api_key_env: str = "LLMFT_API_KEY"
    host: str = "127.0.0.1"
    port: int = 8000


# -------------------------------------------------------------------------------------------- loading


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load YAML resolving ``base:`` inheritance (child keys win, dicts merge recursively)."""
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"circular 'base' reference: {' -> '.join(map(str, (*_seen, path)))}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    base_ref = data.pop("base", None)
    if base_ref:
        bases = base_ref if isinstance(base_ref, list) else [base_ref]
        merged: dict[str, Any] = {}
        for ref in bases:
            merged = _deep_merge(merged, load_yaml(path.parent / ref, (*_seen, path)))
        data = _deep_merge(merged, data)
    return data


def set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``a.b.0.c`` style paths in nested dicts/lists, creating dicts as needed."""
    keys = dotted.strip().split(".")
    node: Any = data
    for i, key in enumerate(keys):
        last = i == len(keys) - 1
        if isinstance(node, list):
            idx = int(key)
            if last:
                node[idx] = value
            else:
                node = node[idx]
        elif last:
            node[key] = value
        else:
            if not isinstance(node.get(key), (dict, list)):
                node[key] = {}
            node = node[key]


def apply_overrides(data: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``dotted.key=value`` overrides; values are parsed as YAML (so ``true``, ``3``, ``[a, b]`` work)."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        set_dotted(data, dotted, yaml.safe_load(raw) if raw.strip() else None)
    return data


def load_config(path: str | Path, model_cls: type[BaseModel], overrides: list[str] | None = None) -> Any:
    data = apply_overrides(load_yaml(path), overrides)
    return model_cls.model_validate(data)


def dump_config(config: BaseModel, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8")

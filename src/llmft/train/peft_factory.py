"""Build PEFT configs for each fine-tuning method."""

from __future__ import annotations

from peft import IA3Config, LoraConfig, PeftConfig, TaskType

from llmft.config import PeftSettings
from llmft.models.registry import FamilySpec

METHOD_DESCRIPTIONS = {
    "lora": "LoRA: low-rank adapters on a frozen 16-bit base (Hu et al., 2021)",
    "qlora": "QLoRA: LoRA on a frozen 4-bit NF4 double-quantized base (Dettmers et al., 2023)",
    "dora": "DoRA: weight-decomposed LoRA - learns magnitude and direction separately (Liu et al., 2024)",
    "ia3": "IA3: learned rescaling vectors on keys, values and FFN activations (Liu et al., 2022)",
}


def build_peft_config(method: str, settings: PeftSettings, family: FamilySpec) -> PeftConfig:
    if method in {"lora", "qlora", "dora"}:
        targets = family.lora_targets if settings.target_modules == "auto" else settings.target_modules
        return LoraConfig(
            r=settings.r,
            lora_alpha=settings.alpha,
            lora_dropout=settings.dropout,
            target_modules=targets if isinstance(targets, str) else list(targets),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            use_rslora=settings.use_rslora,
            use_dora=method == "dora",
            modules_to_save=settings.modules_to_save,
        )
    if method == "ia3":
        if settings.target_modules == "auto":
            targets = list(family.ia3_targets)
        elif isinstance(settings.target_modules, list):
            targets = settings.target_modules
        else:
            raise ValueError("IA3 needs explicit target modules (it cannot use 'all-linear')")
        if family.name == "generic" and settings.target_modules == "auto":
            raise ValueError("IA3 on an unknown architecture needs peft.target_modules set explicitly")
        return IA3Config(
            target_modules=targets,
            feedforward_modules=[m for m in family.ia3_feedforward if m in targets],
            task_type=TaskType.CAUSAL_LM,
            modules_to_save=settings.modules_to_save,
        )
    raise ValueError(f"unknown method {method!r}")

"""Hardware policy and packaging regressions (no GPU needed: CUDA properties are simulated)."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from llmft.hardware import Hardware, check_single_process_multi_gpu, detect_hardware, resolve_precision

REPO = Path(__file__).resolve().parents[1]


def _fake_cuda(monkeypatch, major: int, count: int = 1):
    props = SimpleNamespace(name=f"sm_{major}0 GPU", major=major, total_memory=16 * 2**30)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)  # emulation reports True
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)


def test_pre_ampere_gpus_use_fp16_with_loss_scaling(monkeypatch):
    _fake_cuda(monkeypatch, major=7)  # T4 / V100
    precision = resolve_precision(detect_hardware("auto"))
    assert (precision.name, precision.trainer_fp16, precision.trainer_bf16) == ("fp16", True, False)


def test_ampere_gpus_use_bf16(monkeypatch):
    _fake_cuda(monkeypatch, major=8)
    precision = resolve_precision(detect_hardware("auto"))
    assert (precision.name, precision.trainer_bf16, precision.model_dtype) == ("bf16", True, torch.bfloat16)


def test_single_process_qlora_on_multi_gpu_host_is_refused(monkeypatch):
    hw = Hardware("cuda", "gpu", True, 80.0, 4)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with pytest.raises(RuntimeError, match="torchrun"):
        check_single_process_multi_gpu(hw, "qlora")
    check_single_process_multi_gpu(hw, "lora")  # DataParallel fallback only warns
    monkeypatch.setenv("WORLD_SIZE", "4")
    check_single_process_multi_gpu(hw, "qlora")  # proper DDP launch


@pytest.mark.skipif(
    shutil.which("git") is None or not (REPO / ".git").exists(), reason="needs a git checkout"
)
def test_source_packages_are_not_git_ignored():
    for package in sorted((REPO / "src" / "llmft").rglob("__init__.py")):
        result = subprocess.run(["git", "check-ignore", "-q", str(package)], cwd=REPO, check=False)
        assert result.returncode == 1, f"{package.relative_to(REPO)} is ignored by .gitignore"

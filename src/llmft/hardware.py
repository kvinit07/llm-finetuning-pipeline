"""Hardware detection and precision policy (CUDA, Apple Silicon MPS, CPU)."""

from __future__ import annotations

import functools
from dataclasses import asdict, dataclass
from typing import Any

import torch

from llmft.utils import get_logger

log = get_logger("hardware")


@dataclass(frozen=True)
class Hardware:
    device: str
    name: str
    supports_bf16: bool
    memory_gb: float | None
    device_count: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Precision:
    """How weights are stored and whether the Trainer should enable autocast (AMP)."""

    name: str
    model_dtype: torch.dtype
    trainer_bf16: bool
    trainer_fp16: bool


_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


@functools.lru_cache(maxsize=1)
def _mps_supports_bf16() -> bool:
    try:
        x = torch.ones(2, 2, dtype=torch.bfloat16, device="mps")
        return bool((x @ x).sum().item() == 8)
    except Exception:
        return False


def detect_hardware(preference: str = "auto") -> Hardware:
    cuda = torch.cuda.is_available()
    mps = torch.backends.mps.is_available()
    if preference == "cuda" and not cuda:
        raise RuntimeError("device=cuda requested but CUDA is not available")
    if preference == "mps" and not mps:
        raise RuntimeError("device=mps requested but Apple MPS is not available")

    if preference == "cuda" or (preference == "auto" and cuda):
        props = torch.cuda.get_device_properties(0)
        # Native bf16 needs compute capability >= 8.0 (Ampere+). `is_bf16_supported()` alone also returns True
        # for T4/V100 via slow emulation, which would silently skip the fp16 + loss-scaling path.
        native_bf16 = props.major >= 8 and torch.cuda.is_bf16_supported()
        return Hardware(
            "cuda", props.name, native_bf16, props.total_memory / 2**30, torch.cuda.device_count()
        )
    if preference == "mps" or (preference == "auto" and mps):
        mem = None
        try:
            mem = torch.mps.recommended_max_memory() / 2**30
        except Exception:
            pass
        return Hardware("mps", "Apple Silicon (MPS)", _mps_supports_bf16(), mem, 1)
    return Hardware("cpu", "CPU", True, None, 1)


def resolve_precision(hw: Hardware, requested: str = "auto") -> Precision:
    if requested == "auto":
        if hw.device == "cuda":
            requested = "bf16" if hw.supports_bf16 else "fp16"
        elif hw.device == "mps":
            requested = "bf16" if hw.supports_bf16 else "fp32"
        else:
            requested = "fp32"
    if requested == "bf16" and hw.device != "cpu" and not hw.supports_bf16:
        raise ValueError(f"bf16 is not supported on {hw.name}; use fp16 or fp32")
    if requested == "fp16" and hw.device == "cpu":
        raise ValueError("fp16 training on CPU is not supported; use fp32 or bf16")
    if requested == "fp16" and hw.device == "mps":
        log.warning("fp16 on MPS has no loss scaling; prefer bf16 if available")
    # Autocast is only enabled on CUDA. On MPS/CPU the frozen base runs in `model_dtype` while PEFT keeps the
    # trainable adapter weights in fp32, which is stable without AMP.
    amp = hw.device == "cuda"
    return Precision(
        name=requested,
        model_dtype=_DTYPES[requested],
        trainer_bf16=amp and requested == "bf16",
        trainer_fp16=amp and requested == "fp16",
    )


def resolve_compute_dtype(hw: Hardware, requested: str = "auto") -> torch.dtype:
    """Compute dtype for 4-bit (QLoRA) matmuls."""
    if requested != "auto":
        return _DTYPES[requested]
    if hw.device == "cpu":
        return torch.float32
    return torch.bfloat16 if hw.supports_bf16 else torch.float16


@functools.lru_cache(maxsize=1)
def bitsandbytes_status() -> tuple[bool, str]:
    try:
        import bitsandbytes as bnb
    except Exception as exc:
        return (
            False,
            f"bitsandbytes not importable ({exc.__class__.__name__}: {exc}); pip install 'llmft[qlora]'",
        )
    return True, f"bitsandbytes {bnb.__version__}"


def default_optimizer(hw: Hardware, method: str) -> str:
    if hw.device == "cuda":
        # Paged 8-bit AdamW is the optimizer from the QLoRA paper; it pages optimizer state to CPU on spikes.
        return "paged_adamw_8bit" if method == "qlora" else "adamw_torch_fused"
    return "adamw_torch"


def device_map_for(hw: Hardware) -> dict[str, Any]:
    """Pin the whole model on one device. Under torchrun/accelerate each rank uses its LOCAL_RANK GPU."""
    import os

    if hw.device == "cuda":
        return {"": int(os.environ.get("LOCAL_RANK", 0))}
    return {"": hw.device}


def check_single_process_multi_gpu(hw: Hardware, method: str) -> None:
    """Guard against launching one process on a multi-GPU host.

    Without torchrun/accelerate, transformers multiplies the batch by the GPU count. Full-precision models are then
    wrapped in DataParallel, but 4-bit models are not, so QLoRA would push n_gpu x the configured batch onto GPU 0.
    """
    import os

    if hw.device != "cuda" or hw.device_count <= 1 or "WORLD_SIZE" in os.environ:
        return
    hint = (
        f"run on one GPU with `CUDA_VISIBLE_DEVICES=0 llmft train ...` or use DDP with "
        f"`torchrun --nproc_per_node={hw.device_count} -m llmft.cli train ...`"
    )
    if method == "qlora":
        raise RuntimeError(f"{hw.device_count} GPUs are visible to a single QLoRA process; {hint}")
    log.warning(
        "%d GPUs visible to a single process: falling back to DataParallel; %s", hw.device_count, hint
    )


def peak_memory_gb(hw: Hardware) -> float | None:
    try:
        if hw.device == "cuda":
            return torch.cuda.max_memory_allocated() / 2**30
        if hw.device == "mps":
            return torch.mps.driver_allocated_memory() / 2**30
    except Exception:
        return None
    return None


def reset_peak_memory(hw: Hardware) -> None:
    if hw.device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def empty_cache(hw: Hardware) -> None:
    import gc

    gc.collect()
    if hw.device == "cuda":
        torch.cuda.empty_cache()
    elif hw.device == "mps":
        torch.mps.empty_cache()

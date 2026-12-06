"""Experiment matrix: train + evaluate every (model, method) pair and publish a leaderboard."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

from llmft.config import MatrixConfig, TrainConfig, apply_overrides, load_yaml, set_dotted
from llmft.eval.report import write_leaderboard
from llmft.eval.runner import evaluate
from llmft.train.runner import run_training
from llmft.utils import get_logger, is_main_process, slugify, write_json

log = get_logger("matrix")


def matrix_configs(matrix: MatrixConfig, extra_overrides: list[str] | None = None) -> list[TrainConfig]:
    configs = []
    for model in matrix.models:
        for method in matrix.methods:
            data = load_yaml(matrix.base_config)
            for dotted, value in {**matrix.overrides, **matrix.method_overrides.get(method, {})}.items():
                set_dotted(data, dotted, value)
            data.setdefault("model", {})["name_or_path"] = model
            data["method"] = method
            data["run_name"] = slugify(f"{matrix.name}-{Path(model).name}-{method}")
            configs.append(TrainConfig.model_validate(apply_overrides(data, extra_overrides)))
    return configs


def run_matrix(
    matrix: MatrixConfig, extra_overrides: list[str] | None = None, overwrite: bool = True
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    run_dirs: list[Path] = []
    for cfg in matrix_configs(matrix, extra_overrides):
        name = cfg.run_name or "run"
        log.info("=== %s (%s, %s) ===", name, cfg.model.name_or_path, cfg.method)
        try:
            run_dir = run_training(cfg, overwrite=overwrite)
            run_dirs.append(run_dir)
            if matrix.run_eval and is_main_process():  # under DDP, evaluate once on rank 0
                report = evaluate(run_dir=run_dir)
                results[name] = {"status": "ok", "metrics": report["variants"]["finetuned"]["metrics"]}
            else:
                results[name] = {"status": "ok"}
        except Exception as exc:  # one failing combination must not abort the sweep
            log.error("%s failed: %s", name, exc)
            results[name] = {
                "status": "failed",
                "error": f"{exc.__class__.__name__}: {exc}",
                "traceback": traceback.format_exc(limit=5),
            }
    if not is_main_process():
        return results
    write_leaderboard(run_dirs, Path(matrix.leaderboard), title=f"Leaderboard: {matrix.name}")
    write_json(Path(matrix.leaderboard).with_name(f"{Path(matrix.leaderboard).stem}_status.json"), results)
    failed = [k for k, v in results.items() if v["status"] != "ok"]
    log.info(
        "matrix done: %d ok, %d failed -> %s", len(results) - len(failed), len(failed), matrix.leaderboard
    )
    return results

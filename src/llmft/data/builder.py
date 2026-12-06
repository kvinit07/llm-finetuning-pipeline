"""Dataset build orchestration: sources -> processing -> split -> leakage check -> files + dataset card."""

from __future__ import annotations

import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmft.config import DatasetBuildConfig, dump_config
from llmft.data.processing import completion_text, leakage_report, process_records, prompt_text, split_records
from llmft.data.sources import load_source
from llmft.tasks import get_task
from llmft.utils import get_logger, sha256_file, write_json, write_jsonl

log = get_logger("data")

SPLITS = ("train", "validation", "test")


def _length_stats(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(ordered), 1),
        "p50": ordered[len(ordered) // 2],
        "p95": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
        "max": ordered[-1],
    }


def build_dataset(cfg: DatasetBuildConfig) -> dict[str, Any]:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    task = get_task(cfg.task)

    records: list[dict[str, Any]] = []
    source_stats: list[dict[str, Any]] = []
    for idx, src in enumerate(cfg.sources):
        loaded, extra = load_source(src, seed=cfg.seed + idx)
        if len(cfg.sources) > 1:
            for record in loaded:
                record["id"] = f"s{idx}-{record['id']}"
        log.info("source %d (%s): %d records", idx, src.type, len(loaded))
        records.extend(loaded)
        source_stats.append({"type": src.type, "records": len(loaded), **extra})

    processed, report = process_records(records, cfg.processing)
    log.info(
        "processing: %d -> %d records (%s)",
        report.input,
        report.output,
        ", ".join(
            f"{k}={v}" for k, v in report.as_dict().items() if k in {"exact_duplicates", "near_duplicates"}
        ),
    )
    if len(processed) < 3:
        raise ValueError(f"only {len(processed)} records survived processing; need at least 3 to split")

    splits = split_records(processed, cfg.split, cfg.seed)
    leakage = leakage_report(splits, cfg.processing.near_dedupe_threshold, cfg.processing.shingle_size)

    files = {}
    for name in SPLITS:
        path = out / f"{name}.jsonl"
        write_jsonl(path, splits[name])
        files[name] = {"path": path.name, "records": len(splits[name]), "sha256": sha256_file(path)}

    strat = cfg.split.stratify_by
    stats = {
        "name": cfg.name,
        "task": cfg.task,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": cfg.seed,
        "sources": source_stats,
        "files": files,
        "processing": report.as_dict(),
        "leakage": leakage,
        "prompt_chars": _length_stats([len(prompt_text(r)) for r in processed]),
        "completion_chars": _length_stats([len(completion_text(r)) for r in processed]),
        "strata": {
            name: dict(Counter(str(r.get("meta", {}).get(strat, "_")) for r in splits[name]))
            for name in SPLITS
        }
        if strat
        else {},
        "label_stats": task.label_stats(splits["train"]),
    }
    write_json(out / "stats.json", stats)
    dump_config(cfg, out / "build_config.yaml")
    (out / "dataset_card.md").write_text(
        render_card(stats, splits["train"][0] if splits["train"] else None), encoding="utf-8"
    )
    log.info("wrote %s (train=%d, validation=%d, test=%d)", out, *(files[s]["records"] for s in SPLITS))
    return stats


def render_card(stats: dict[str, Any], example: dict[str, Any] | None) -> str:
    proc = stats["processing"]
    rejected = ", ".join(f"{k}: {v}" for k, v in proc["rejected"].items()) or "none"
    pii = ", ".join(f"{k}: {v}" for k, v in proc["pii_replacements"].items()) or "none"
    lines = [
        f"# Dataset card: {stats['name']}",
        "",
        f"- **Task:** `{stats['task']}`",
        f"- **Created:** {stats['created_at']} (seed {stats['seed']})",
        "",
        "## Splits",
        "",
        "| split | records | sha256 |",
        "|---|---:|---|",
        *[
            f"| {name} | {info['records']} | `{info['sha256'][:16]}…` |"
            for name, info in stats["files"].items()
        ],
        "",
        "## Sources",
        "",
        *[f"- `{s['type']}`: {s['records']} records" for s in stats.get("sources", [])],
        *[
            f"  - teacher `{s['teacher']}`: {s['accepted']}/{s['attempts']} notes accepted by verification "
            f"({100 * s['acceptance_rate']:.0f}%); rejections: {s['rejection_reasons'] or 'none'}; usage: {s['usage']}"
            for s in stats.get("sources", [])
            if "teacher" in s
        ],
        "",
        "## Processing funnel",
        "",
        "| stage | count |",
        "|---|---:|",
        f"| loaded | {proc['input']} |",
        f"| rejected (validation/length) | {sum(proc['rejected'].values())} |",
        f"| exact duplicates removed | {proc['exact_duplicates']} |",
        f"| near duplicates removed (MinHash-LSH) | {proc['near_duplicates']} |",
        f"| **kept** | **{proc['output']}** |",
        "",
        f"- Rejection reasons: {rejected}",
        f"- PII replacements: {pii}",
        "",
        "## Leakage check (validation/test prompts duplicated in train)",
        "",
        *[f"- {k}: {v}" for k, v in stats["leakage"].items()],
        "",
        "## Lengths (characters)",
        "",
        f"- Prompt: {stats['prompt_chars']}",
        f"- Completion: {stats['completion_chars']}",
    ]
    if stats["strata"]:
        lines += [
            "",
            "## Strata",
            "",
            *[f"- {name}: {dict(sorted(c.items()))}" for name, c in stats["strata"].items()],
        ]
    if stats["label_stats"]:
        lines += [
            "",
            "## Label statistics (train)",
            "",
            *[f"- {k}: {v}" for k, v in stats["label_stats"].items()],
        ]
    if example:
        lines += ["", "## Example", "", "```json", _pretty(example), "```"]
    return "\n".join(lines) + "\n"


def _pretty(record: dict[str, Any]) -> str:
    import json

    shown = {
        **record,
        "messages": [
            {
                **m,
                "content": (m["content"][:400] + "…")
                if m["role"] == "system" and len(m["content"]) > 400
                else m["content"],
            }
            for m in record["messages"]
        ],
    }
    return json.dumps(shown, indent=2, ensure_ascii=False)

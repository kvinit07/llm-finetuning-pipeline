"""Markdown reports: per-run evaluation report and cross-run leaderboard."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from llmft.utils import read_json, read_jsonl, write_json


def _pct(value: Any) -> str:
    return f"{100 * value:.1f}%" if isinstance(value, (int, float)) else "–"


def _num(value: Any, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "–"


def _is_numeric(cell: str) -> bool:
    cleaned = cell.strip("*").replace("%", "").replace(" pts", "").replace("+", "").strip()
    if cleaned in {"–", ""}:
        return True
    try:
        float(cleaned)
        return True
    except ValueError:
        return False


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Markdown table; numeric columns are right-aligned, text columns left-aligned."""
    align = ["---:" if rows and all(_is_numeric(r[i]) for r in rows) else "---" for i in range(len(header))]
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(align) + "|",
        *["| " + " | ".join(r) + " |" for r in rows],
    ]


def render_eval_report(report: dict[str, Any], out_dir: Path) -> str:
    variants = report["variants"]
    names = list(variants)
    first = variants[names[0]]["metrics"]
    headline = [k for k in first if k != "n" and not k.startswith("f1_")]
    groups = [k for k in first if k.startswith("f1_")]

    lines = [
        f"# Evaluation report: {report.get('run') or report['model']}",
        "",
        f"- **Model:** `{report['model']}` (family: {report['family']}, method: {report.get('method') or 'n/a'})",
        f"- **Data:** `{report['dataset_dir']}` split `{report['split']}`, n={report['n']}",
        f"- **Decoding:** {report['decoding']}",
        f"- **Hardware:** {report['hardware']['name']} ({report['hardware']['device']})",
        "",
        "## Summary",
        "",
        *_table(
            ["variant", *headline, "gen tok/s", "truncated"],
            [
                [
                    f"**{n}**" if n == "finetuned" else n,
                    *[_pct(variants[n]["metrics"].get(k)) for k in headline],
                    _num(variants[n]["latency"]["generated_tokens_per_second"], 1),
                    str(variants[n]["finish_reasons"].get("length", 0)),
                ]
                for n in names
            ],
        ),
    ]
    if groups:
        lines += [
            "",
            "## F1 by field group",
            "",
            *_table(
                ["field group", *names],
                [
                    [g.removeprefix("f1_"), *[_pct(variants[n]["metrics"].get(g)) for n in names]]
                    for g in groups
                ],
            ),
        ]
    difficulties = sorted({d for n in names for d in variants[n]["by_difficulty"]})
    key = report["headline_metric"]
    if difficulties and difficulties != ["_"]:
        lines += [
            "",
            f"## {key} by difficulty",
            "",
            *_table(
                ["difficulty", *names],
                [
                    [d, *[_pct(variants[n]["by_difficulty"].get(d, {}).get(key)) for n in names]]
                    for d in difficulties
                ],
            ),
        ]

    focus = "finetuned" if "finetuned" in variants else names[0]
    pred_path = out_dir / f"predictions_{focus}.jsonl"
    if pred_path.exists():
        rows = read_jsonl(pred_path)
        if rows and "missing" in rows[0]:
            lines += ["", f"## Error analysis ({focus})", ""]
            lines += _error_analysis(rows)
    return "\n".join(lines) + "\n"


def _pattern(fact: str) -> str:
    group, key, *_ = fact.split("|")
    return f"{group}.{key.rsplit('.', 1)[-1]}" if "." in key else f"{group}.{key}"


def _error_analysis(rows: list[dict[str, Any]]) -> list[str]:
    missing = Counter(_pattern(f) for r in rows for f in r["missing"])
    extra = Counter(_pattern(f) for r in rows for f in r["extra"])
    errors = Counter((r.get("error") or "").split(":")[0] for r in rows if r.get("error"))
    lines = [
        f"- Records with any error: {sum(1 for r in rows if r['missing'] or r['extra'])}/{len(rows)}",
        f"- Most missed facts (false negatives): {missing.most_common(6) or 'none'}",
        f"- Most hallucinated facts (false positives): {extra.most_common(6) or 'none'}",
        f"- Output failures: {dict(errors) or 'none'}",
    ]
    worst = sorted(rows, key=lambda r: len(r["missing"]) + len(r["extra"]), reverse=True)[:3]
    for r in worst:
        if not (r["missing"] or r["extra"]):
            break
        lines += [
            "",
            f"<details><summary><code>{r['id']}</code> ({r['difficulty']}): "
            f"{len(r['missing'])} missing, {len(r['extra'])} extra</summary>",
            "",
            f"- missing: `{r['missing'][:8]}`",
            f"- extra: `{r['extra'][:8]}`",
            f"- prediction: `{r['prediction'][:300]}`",
            "",
            "</details>",
        ]
    return lines


# ---------------------------------------------------------------------------------------- leaderboard


def _variant_metrics(metrics: dict[str, Any] | None, name: str) -> dict[str, Any]:
    return metrics["variants"].get(name, {}).get("metrics", {}) if metrics else {}


def collect_runs(run_dirs: list[Path], split: str = "test") -> list[dict[str, Any]]:
    rows = []
    for run_dir in run_dirs:
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = read_json(manifest_path)
        metrics_path = run_dir / "eval" / split / "metrics.json"
        metrics = read_json(metrics_path) if metrics_path.exists() else None
        key = metrics["headline_metric"] if metrics else "f1"
        ft, base, few = (
            _variant_metrics(metrics, n) for n in ("finetuned", "base_zero_shot", "base_few_shot")
        )
        training = manifest["training"]
        rows.append(
            {
                "run": manifest["run_name"],
                "family": manifest["model"]["family"],
                "model": manifest["model"]["name_or_path"],
                "method": manifest["method"],
                "trainable_pct": manifest["parameters"]["trainable_pct"],
                "train_minutes": round(training["train_seconds"] / 60, 2),
                "peak_memory_gb": training.get("peak_memory_gb"),
                "eval_loss": training.get("final_eval", {}).get("eval_loss"),
                "metric": key,
                "base": base.get(key),
                "few_shot": few.get(key),
                "finetuned": ft.get(key),
                "delta": ft[key] - base[key] if key in ft and key in base else None,
                "exact_match": ft.get("exact_match"),
                "json_valid": ft.get("json_valid"),
                "hardware": manifest["hardware"]["name"],
            }
        )
    return sorted(rows, key=lambda r: (r["finetuned"] is None, -(r["finetuned"] or 0)))


def write_leaderboard(
    run_dirs: list[Path],
    out_path: Path,
    split: str = "test",
    title: str = "Leaderboard",
    reference_root: Path | None = Path("reports/eval"),
) -> str:
    rows = collect_runs(run_dirs, split)
    lines = [
        f"# {title}",
        "",
        f"Split `{split}`. Baselines run the same base weights with the adapter disabled (greedy decoding).",
        "",
    ]
    if not rows:
        lines.append("_No completed runs found._")
    else:
        lines += _table(
            [
                "run",
                "family",
                "method",
                "trainable",
                "train min",
                "peak GB",
                "eval loss",
                "metric",
                "base",
                "few-shot",
                "fine-tuned",
                "Δ vs base",
                "exact match",
                "JSON valid",
            ],
            [
                [
                    r["run"],
                    r["family"],
                    r["method"],
                    f"{r['trainable_pct']:.3f}%",
                    _num(r["train_minutes"], 1),
                    _num(r["peak_memory_gb"], 1),
                    _num(r["eval_loss"]),
                    r["metric"],
                    _pct(r["base"]),
                    _pct(r["few_shot"]),
                    f"**{_pct(r['finetuned'])}**",
                    (
                        f"+{100 * r['delta']:.1f} pts"
                        if r["delta"] is not None and r["delta"] >= 0
                        else f"{100 * r['delta']:.1f} pts"
                        if r["delta"] is not None
                        else "–"
                    ),
                    _pct(r["exact_match"]),
                    _pct(r["json_valid"]),
                ]
                for r in rows
            ],
        )
        if any("tiny-" in r["model"] for r in rows):
            lines += [
                "",
                "> Runs on `tiny-*` models use randomly initialised weights: they verify the pipeline "
                "mechanics end-to-end and are not a measure of model quality.",
            ]
    references = collect_reference_evals(reference_root, split) if reference_root else []
    if references:
        lines += [
            "",
            "## Reference models (no fine-tuning)",
            "",
            "Hosted API and standalone models scored with the same prompts and scorer "
            "(`llmft eval --remote ...` / `llmft eval --model ...`).",
            "",
            *_table(
                ["model", "variant", "n", "metric", "score", "exact match", "JSON valid", "schema valid"],
                [
                    [
                        r["model"],
                        r["variant"],
                        str(r["n"]),
                        r["metric"],
                        f"**{_pct(r['score'])}**",
                        _pct(r["exact_match"]),
                        _pct(r["json_valid"]),
                        _pct(r["schema_valid"]),
                    ]
                    for r in references
                ],
            ),
        ]
    text = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    write_json(out_path.with_suffix(".json"), {"runs": rows, "references": references})
    return text


def collect_reference_evals(root: Path, split: str = "test") -> list[dict[str, Any]]:
    """Rows for standalone/remote evaluations written under ``reports/eval/<model>/<split>/metrics.json``."""
    rows = []
    for path in sorted(Path(root).glob(f"*/{split}/metrics.json")):
        report = read_json(path)
        key = report["headline_metric"]
        for variant, result in report["variants"].items():
            metrics = result["metrics"]
            rows.append(
                {
                    "model": report["model"],
                    "variant": variant,
                    "n": report["n"],
                    "metric": key,
                    "score": metrics.get(key),
                    "exact_match": metrics.get("exact_match"),
                    "json_valid": metrics.get("json_valid"),
                    "schema_valid": metrics.get("schema_valid"),
                }
            )
    return sorted(rows, key=lambda r: -(r["score"] or 0))

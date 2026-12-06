"""Command-line interface: `llmft <command>`. Run `llmft --help` for the full list."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
    help="End-to-end LLM fine-tuning: dataset -> train (LoRA/QLoRA/DoRA/IA3) -> evaluate -> deploy.",
)
data_app = typer.Typer(no_args_is_help=True, help="Dataset creation and inspection.")
app.add_typer(data_app, name="data")
console = Console()

SetOpt = Annotated[
    list[str] | None, typer.Option("--set", "-s", help="Override a config field: key.path=value")
]


@app.command()
def models() -> None:
    """List model presets (Llama 3, Qwen, Mistral) and supported fine-tuning methods."""
    from llmft.models.registry import FAMILIES, PRESETS
    from llmft.train.peft_factory import METHOD_DESCRIPTIONS

    table = Table(title="Model presets (use the key or any HF repo id / local path)")
    for col in ("key", "family", "repo", "params", "gated", "notes"):
        table.add_column(col, no_wrap=col in {"key", "repo"})
    for p in PRESETS.values():
        table.add_row(
            p.key,
            FAMILIES[p.family].display,
            p.repo_id,
            f"{p.params_b}B",
            "yes" if p.gated else "no",
            p.notes,
        )
    console.print(table)
    for method, desc in METHOD_DESCRIPTIONS.items():
        console.print(f"[bold]{method}[/bold]: {desc}")


@app.command("tiny-models")
def tiny_models(out: Annotated[Path, typer.Option(help="Output directory")] = Path("models")) -> None:
    """Build tiny random Llama 3 / Qwen2 / Mistral models for offline smoke tests (no downloads)."""
    from llmft.models.tiny import build_all

    for path in build_all(out):
        console.print(f"built [green]{path}[/green]")


@data_app.command("build")
def data_build(
    config: Annotated[Path, typer.Option(help="Dataset recipe YAML")], set_: SetOpt = None
) -> None:
    """Create a dataset: load sources, clean, scrub PII, de-duplicate, split, write a dataset card."""
    from llmft.config import DatasetBuildConfig, load_config
    from llmft.data.builder import build_dataset

    cfg = load_config(config, DatasetBuildConfig, set_)
    stats = build_dataset(cfg)
    console.print({name: info["records"] for name, info in stats["files"].items()})
    console.print(f"dataset card: [green]{Path(cfg.output_dir) / 'dataset_card.md'}[/green]")


@data_app.command("inspect")
def data_inspect(
    dataset_dir: Annotated[Path, typer.Option(help="Processed dataset directory")],
    model: Annotated[
        str, typer.Option(help="Preset key, HF repo id or local path whose chat template to use")
    ],
    split: str = "train",
    n: Annotated[int, typer.Option(help="Examples to render")] = 1,
    max_seq_length: int = 1024,
) -> None:
    """Show examples exactly as the model sees them (chat template + loss mask) and token statistics."""
    from llmft.data.formatting import IGNORE_INDEX, ChatFormatter, SFTDataset
    from llmft.models.loading import load_tokenizer, resolve_model
    from llmft.utils import read_jsonl

    resolved = resolve_model(model)
    tokenizer = load_tokenizer(resolved)
    formatter = ChatFormatter(tokenizer, resolved.family)
    records = read_jsonl(dataset_dir / f"{split}.jsonl")
    for record in records[:n]:
        encoded = formatter.encode_example(record["messages"], 1_000_000)
        assert encoded is not None
        first = next(i for i, label in enumerate(encoded["labels"]) if label != IGNORE_INDEX)
        console.rule(f"{record['id']} ({resolved.family.display} template)")
        console.print(
            "[dim]" + tokenizer.decode(encoded["input_ids"][:first]).replace("[", r"\[") + "[/dim]", end=""
        )
        console.print(
            "[bold green]"
            + tokenizer.decode(encoded["input_ids"][first:]).replace("[", r"\[")
            + "[/bold green]"
        )
        console.print(
            f"[dim]grey = masked prompt ({first} tokens), green = trained completion "
            f"({len(encoded['input_ids']) - first} tokens)[/dim]"
        )
    _, stats = SFTDataset.from_records(records, formatter, max_seq_length)
    console.print(stats)


@app.command()
def train(
    config: Annotated[Path, typer.Option(help="Training config YAML")],
    model: Annotated[str | None, typer.Option(help="Override model (preset key, HF id or path)")] = None,
    method: Annotated[str | None, typer.Option(help="Override method: lora | qlora | dora | ia3")] = None,
    run_name: Annotated[str | None, typer.Option(help="Override run name")] = None,
    set_: SetOpt = None,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing run directory")] = False,
    evaluate_after: Annotated[
        bool, typer.Option("--eval/--no-eval", help="Evaluate on the test split after training")
    ] = False,
) -> None:
    """Fine-tune a model with a PEFT method and save the adapter + manifest under runs/."""
    from llmft.config import TrainConfig, apply_overrides, load_yaml
    from llmft.train.runner import run_training
    from llmft.utils import is_main_process

    data = apply_overrides(load_yaml(config), set_)
    # Flag values are used verbatim (not YAML-parsed), so names like "007" or "2025-01-01" stay strings.
    if model:
        data.setdefault("model", {})["name_or_path"] = model
    if method:
        data["method"] = method
    if run_name:
        data["run_name"] = run_name
    run_dir = run_training(TrainConfig.model_validate(data), overwrite=overwrite)
    if not is_main_process():
        return
    console.print(f"run directory: [green]{run_dir}[/green]")
    if evaluate_after:
        from llmft.eval.runner import evaluate

        evaluate(run_dir=run_dir)
        console.print(f"report: [green]{run_dir / 'eval'}[/green]")


@app.command("eval")
def eval_cmd(
    run: Annotated[Path | None, typer.Option(help="Training run directory (adapter + baselines)")] = None,
    model: Annotated[
        str | None, typer.Option(help="Evaluate a standalone/merged model instead of a run")
    ] = None,
    data: Annotated[Path | None, typer.Option(help="Dataset directory (defaults to the run's)")] = None,
    split: Annotated[str | None, typer.Option(help="train | validation | test")] = None,
    max_samples: int | None = None,
    batch_size: int | None = None,
    max_new_tokens: int | None = None,
    baselines: Annotated[
        str | None, typer.Option(help="Comma list: zero_shot,few_shot ('' for none)")
    ] = None,
    few_shot_k: int | None = None,
    device: Annotated[str | None, typer.Option(help="auto | cuda | mps | cpu")] = None,
    out: Annotated[Path | None, typer.Option(help="Output directory")] = None,
    remote: Annotated[
        str | None,
        typer.Option(
            help="Score a hosted model instead: groq | openai | azure | local | custom (credentials from env/.env)"
        ),
    ] = None,
    remote_model: Annotated[
        str | None, typer.Option(help="Remote model id (default: $GROQ_MODEL / provider default)")
    ] = None,
    base_url: Annotated[str | None, typer.Option(help="Endpoint for --remote custom/local")] = None,
    reasoning_effort: Annotated[
        str | None, typer.Option(help="low | medium | high (reasoning models such as gpt-oss)")
    ] = None,
    json_mode: Annotated[bool, typer.Option(help="Request response_format=json_object")] = False,
    concurrency: Annotated[int, typer.Option(help="Parallel API requests")] = 2,
) -> None:
    """Evaluate a fine-tuned adapter against zero-/few-shot baselines, or score any local or hosted model."""
    from llmft.config import RemoteSettings
    from llmft.eval.runner import evaluate

    remote_settings = None
    if remote:
        remote_settings = RemoteSettings(
            provider=remote,
            model=remote_model,
            base_url=base_url,
            reasoning_effort=reasoning_effort,
            json_mode=json_mode,
            concurrency=concurrency,
            **({"max_tokens": max_new_tokens} if max_new_tokens else {}),
        )
    report = evaluate(
        run_dir=run,
        model=model,
        remote=remote_settings,
        dataset_dir=data,
        split=split,
        max_samples=max_samples,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        few_shot_k=few_shot_k,
        device=device,
        output_dir=out,
        baselines=None if baselines is None else [b for b in baselines.split(",") if b],
    )
    table = Table(title=f"{report.get('run') or report['model']} · {report['split']} (n={report['n']})")
    keys = [
        k for k in next(iter(report["variants"].values()))["metrics"] if k != "n" and not k.startswith("f1_")
    ]
    table.add_column("variant")
    for k in keys:
        table.add_column(k, justify="right")
    for name, v in report["variants"].items():
        table.add_row(name, *[f"{100 * v['metrics'][k]:.1f}%" for k in keys])
    console.print(table)


@app.command()
def merge(
    run: Annotated[Path, typer.Option(help="Training run directory")],
    out: Annotated[Path | None, typer.Option(help="Output directory (default: <run>/merged)")] = None,
    dtype: Annotated[str, typer.Option(help="Precision used for merging")] = "fp32",
    save_dtype: Annotated[str, typer.Option(help="Precision of the saved weights")] = "bf16",
    device: str = "cpu",
    verify: Annotated[bool, typer.Option("--verify/--no-verify", help="Check merged == base+adapter")] = True,
) -> None:
    """Merge the adapter into the base weights and verify the merge numerically."""
    from llmft.deploy.merge import merge_run

    report = merge_run(run, out, dtype=dtype, save_dtype=save_dtype, device=device, verify=verify)
    console.print(report)


@app.command()
def serve(
    config: Annotated[Path | None, typer.Option(help="Serve config YAML")] = None,
    base: Annotated[
        str | None, typer.Option(help="Base model (preset key, HF id, local or merged dir)")
    ] = None,
    adapter: Annotated[list[str] | None, typer.Option(help="name=path, repeatable")] = None,
    host: str | None = None,
    port: int | None = None,
    device: str | None = None,
    load_in_4bit: Annotated[bool | None, typer.Option("--load-in-4bit/--no-load-in-4bit")] = None,
    set_: SetOpt = None,
) -> None:
    """Start the OpenAI-compatible server (multi-adapter routing, streaming, /v1/extract, /metrics)."""
    from llmft.config import ServeConfig, apply_overrides, load_yaml
    from llmft.deploy.server import serve as run_server

    data = load_yaml(config) if config else {}
    if base:
        data["base_model"] = base
    if adapter:
        data["adapters"] = dict(item.split("=", 1) for item in adapter)
    for key, value in {"host": host, "port": port, "device": device, "load_in_4bit": load_in_4bit}.items():
        if value is not None:
            data[key] = value
    run_server(ServeConfig.model_validate(apply_overrides(data, set_)))


@app.command()
def report(
    runs_dir: Annotated[Path, typer.Option(help="Directory containing run folders")] = Path("runs"),
    out: Annotated[Path, typer.Option(help="Markdown output")] = Path("reports/leaderboard.md"),
    split: str = "test",
) -> None:
    """Build a leaderboard (markdown + json) across all runs."""
    from llmft.eval.report import write_leaderboard

    run_dirs = (
        sorted(p for p in runs_dir.iterdir() if (p / "manifest.json").exists()) if runs_dir.exists() else []
    )
    console.print(write_leaderboard(run_dirs, out, split))


@app.command()
def matrix(config: Annotated[Path, typer.Option(help="Experiment matrix YAML")], set_: SetOpt = None) -> None:
    """Train + evaluate every (model x method) combination and write a leaderboard."""
    from llmft.config import MatrixConfig, load_config
    from llmft.experiments import run_matrix

    cfg = load_config(config, MatrixConfig)
    results = run_matrix(cfg, set_)
    console.print({name: r["status"] for name, r in results.items()})
    console.print(f"leaderboard: [green]{cfg.leaderboard}[/green]")
    if any(r["status"] != "ok" for r in results.values()):
        raise typer.Exit(code=1)


def main() -> None:
    from llmft.utils import load_env_file

    load_env_file(".env")  # e.g. GROQ_API_KEY / GROQ_MODEL / HF_TOKEN; shell exports take precedence
    app()


if __name__ == "__main__":
    main()

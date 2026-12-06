# llmft: fine-tuning pipeline for Llama 3, Qwen and Mistral

**LoRA · QLoRA · DoRA · IA3 (Hugging Face PEFT): dataset creation → training → evaluation → deployment.**

> Most applicants consume models. This project *improves* them: it turns general instruction models into
> specialists that convert free-text clinical notes into schema-valid JSON, measures the improvement against
> fair baselines, and ships the result behind an OpenAI-compatible API.

```mermaid
flowchart LR
    S["Sources<br/>synthetic · JSONL · CSV · HF Hub"] --> P["Processing<br/>normalise · PII scrub · dedupe<br/>split · leakage check"]
    P --> D[("train / val / test<br/>+ dataset card")]
    D --> T["Training<br/>LoRA · QLoRA · DoRA · IA3<br/>Llama 3 · Qwen · Mistral"]
    T --> A[("adapter<br/>+ manifest")]
    A --> E["Evaluation<br/>vs zero-/few-shot baselines"]
    A --> M["Merge<br/>+ numerical verification"]
    A --> V["Serving<br/>OpenAI API · multi-adapter · vLLM"]
    M --> V
```

## Contents

- [Quickstart](#quickstart)
- [The task: why fine-tune?](#the-task-why-fine-tune)
- [1. Dataset creation](#1-dataset-creation)
- [2. Training](#2-training)
- [3. Evaluation](#3-evaluation)
- [4. Deployment](#4-deployment)
- [What is verified](#what-is-verified)
- [Running the real-model benchmarks](#running-the-real-model-benchmarks)
- [Engineering decisions](#engineering-decisions)
- [Project layout](#project-layout)

## Quickstart

**Offline, about 3 minutes, no GPU or Hugging Face account needed.** Tiny randomly-initialised Llama 3, Qwen2 and
Mistral models are built locally, so every stage runs end-to-end on a laptop or in CI:

```bash
make install      # .venv + `pip install -e ".[all,dev]"`
make smoke        # data -> 3 families x 4 PEFT methods -> eval -> leaderboard -> merge
make test         # offline test suite
make serve-tiny   # OpenAI-compatible server with two adapters on http://127.0.0.1:8000
```

**Real models** (any machine that can reach huggingface.co; CUDA GPU or Apple Silicon):

```bash
huggingface-cli login            # Llama 3.x and Mistral are gated: accept their licenses first
make data                        # 1. build the dataset
make train CONFIG=configs/train/qwen2.5-0.5b-lora.yaml   # 2 + 3. train, then evaluate vs baselines
make merge RUN=runs/qwen2.5-0.5b-instruct-lora            # 4. merge + verify
llmft serve --base runs/qwen2.5-0.5b-instruct-lora/merged # 4. serve
make benchmark                   # Llama 3.1 8B vs Qwen2.5 7B vs Mistral 7B with QLoRA (24 GB GPU)
make ablation                    # LoRA vs QLoRA vs DoRA vs IA3
```

`llmft --help` lists every command. **No API key is needed for any of the above.** Optional environment variables
(set them in your shell or in a git-ignored `.env`, which the CLI loads automatically; never put keys in configs):

| variable | used for |
|---|---|
| `HF_TOKEN` | gated models (Llama 3.x, Mistral), or use `huggingface-cli login` |
| `GROQ_API_KEY`, `GROQ_MODEL` | optional LLM teacher for dataset creation and hosted-model baselines (default model `openai/gpt-oss-20b`) |
| `AZURE_OPENAI_ENDPOINT`, `OPENAI_API_VERSION`, `AZURE_OPENAI_DEPLOYMENT` + `AZURE_OPENAI_API_KEY` *or* OAuth client credentials (`OAUTH_TOKEN_URL`, `OAUTH_CLIENT_ID`, `OAUTH_CLIENT_SECRET`, `OAUTH_SCOPE`; optional `AZURE_OPENAI_PROJECT_ID` header) | the same, against an Azure OpenAI deployment, including deployments behind an enterprise API gateway (`--remote azure`) |
| `LLMFT_API_KEY` | turns on bearer auth for the inference server |
| `WANDB_API_KEY` | optional experiment tracking with `training.report_to: [wandb]` |

## The task: why fine-tune?

Clinical notes are written in shorthand. The downstream system needs a strict record:

```text
58 y/o M c/o CP x2d. hx HTN, DM2. meds: lisinopril 10mg QD, Glucophage 500mg BID. NKDA.
FHx: father - CAD. Former smoker. VS: BP 150/92, HR 88, T 98.6F, SpO2 97% RA.
```

```json
{"age": 58, "sex": "male", "chief_complaint": "chest pain",
 "conditions": ["hypertension", "type 2 diabetes mellitus"],
 "medications": [{"name": "lisinopril", "dose": "10 mg", "frequency": "once daily"},
                 {"name": "metformin", "dose": "500 mg", "frequency": "twice daily"}],
 "allergies": [], "vitals": {"blood_pressure": "150/92", "heart_rate": 88, "temperature_f": 98.6, "spo2": 97},
 "smoking_status": "former"}
```

This is a task where fine-tuning beats prompting:

- **House conventions:** `HTN → hypertension`, `Glucophage → metformin`, `BID → twice daily`, `500mg → "500 mg"`.
  A prompt can state these rules; a fine-tune applies them reliably.
- **Hard negatives:** the father's CAD, negated findings ("denies h/o CHF") and discontinued drugs must *not* be
  extracted.
- **Strict contract:** every key present, typed, no prose. Validated with pydantic at serving time.
- **Privacy and cost:** a small self-hosted model avoids sending PHI to third-party APIs and runs cheaply at volume.

The pipeline is task-agnostic: bring any chat/instruction dataset and use the `generic_text` task
(exact match, token F1, ROUGE-L), or add a task class with its own scorer.

## 1. Dataset creation

`llmft data build --config configs/data/clinical_notes.yaml`, implemented in [`src/llmft/data/`](src/llmft/data/) and
[`src/llmft/tasks/clinical_synth.py`](src/llmft/tasks/clinical_synth.py).

**Sources** are normalised to chat records `{"id", "messages", "meta"}`:

| source | formats |
|---|---|
| `synthetic` | built-in clinical-note generator (below) |
| `llm_synthetic` | LLM-teacher notes (e.g. gpt-oss-20b on Groq), each verified against its ground-truth record (below) |
| `jsonl` / `csv` | `messages`, `alpaca`, `prompt_completion`, `sharegpt` (with optional system-prompt injection) |
| `hf` | any Hugging Face dataset (`pip install 'llmft[hub]'`) |

**Synthetic generator with exact ground truth.** Notes are rendered *from* a sampled structured record, so labels
are correct by construction. Four note styles (narrative, SOAP, bullet, ED triage) and three difficulty tiers:

| tier | what the model must handle |
|---|---|
| easy | full terms, clean structure |
| medium | abbreviations (HTN, BID, PCN), brand names (Lipitor), shorthand vitals, missing fields |
| hard | medium **+ hard negatives**: family history, negated conditions, discontinued medications, ROS negatives |

**LLM teacher with programmatic verification (optional).** Template notes are precise but repetitive.
`configs/data/clinical_notes_teacher.yaml` adds notes written by a hosted teacher (default `openai/gpt-oss-20b` on
Groq) from the *same* sampled records, in a requested style, including the hard negatives
([`clinical_teacher.py`](src/llmft/tasks/clinical_teacher.py)). LLM output is never trusted blindly. Each note must
pass a verifier before it becomes training data:

- every fact is present, and numbers are exact;
- dose and frequency appear next to the right drug, with no conflicting frequency;
- no unlisted drug, condition, allergen or vital sign appears;
- unknown age, sex and smoking status stay unstated;
- hard notes contain their distractors.

The label is the sampled record, so it stays exact. The dataset card reports the teacher's acceptance rate,
rejection reasons and token usage. Responses are cached under `.llmft_cache/`, so rebuilds cost nothing, and 429s
are retried with backoff. As a consistency check, the verifier accepts all 4,000 correct template notes tested and
rejects each type of injected error (tests). It checks content, not framing: it can't prove a family-history
condition wasn't phrased as the patient's own, which the teacher prompt guards against.

```bash
export GROQ_API_KEY=...                       # or put it in .env
llmft data build --config configs/data/clinical_notes_teacher.yaml
```

**Processing funnel**, every stage counted in the dataset card:

1. Unicode NFKC normalisation and control-character removal.
2. **Chat control-token stripping** (`<|im_end|>`, `[INST]`, …) so user data can't forge turn boundaries.
3. **PII scrubbing**: names, MRN, DOB, phone, e-mail and SSN are replaced with typed placeholders. 25% of
   synthetic notes carry fake identifiers so this stage is exercised, and tests check that clinical numbers such as
   `BP 132/84` or `1000 mg` are left alone.
4. Schema validation and length filters.
5. **Exact dedupe**, then **near-dedupe with MinHash-LSH** (5-gram shingles, banded LSH with exact-Jaccard
   verification).
6. **Stratified split** by difficulty, deterministic for a given seed.
7. **Leakage check**: counts validation/test prompts that exactly or nearly duplicate a training prompt.
8. **Dataset card + `stats.json`**: sha256 for each split (recorded in every training run's manifest for lineage),
   length distributions, strata and label statistics.

Result for the default recipe (1.6 s): 3,000 notes → 2,400 / 301 / 299, 1,815 PII spans scrubbed, 0 duplicates,
0 train/test leakage.

Use `llmft data inspect --dataset-dir data/processed/clinical-notes-v1 --model <model>` to see an example exactly as
a given model sees it, with the loss mask highlighted.

## 2. Training

`llmft train --config configs/train/<recipe>.yaml`, implemented in [`src/llmft/train/`](src/llmft/train/) and
[`src/llmft/data/formatting.py`](src/llmft/data/formatting.py).

### PEFT methods

| method | what is trained | base weights | typical use |
|---|---|---|---|
| **LoRA** | low-rank `A·B` updates on all attention + MLP projections | 16-bit, frozen | default; best speed/quality balance |
| **QLoRA** | LoRA on a frozen **4-bit NF4** base with double quantisation; paged 8-bit AdamW on CUDA | 4-bit, frozen | 7-8B models on one 16-24 GB GPU |
| **DoRA** | LoRA with separate magnitude and direction (`use_dora`) | 16-bit, frozen | often more sample-efficient than LoRA; slower per step |
| **IA3** | learned rescaling vectors on keys, values and FFN activations | 16-bit, frozen | ~0.01% of weights trainable; needs ~10x higher LR |

### Model families

| family | presets (`llmft models`) | what the pipeline handles |
|---|---|---|
| **Llama 3** | Llama 3 8B, 3.1 8B, 3.2 1B/3B | header/`<|eot_id|>` format; pads with a reserved token; Llama 3.1+ "Today Date" header pinned so training and inference prompts match |
| **Qwen** | Qwen2.5 0.5B-7B, Qwen3 1.7B/8B | ChatML; stops on `<|im_end|>`; Qwen3 thinking disabled for extraction targets |
| **Mistral** | Mistral 7B v0.3, Mistral-Nemo 12B | the v0.3 template only renders the system prompt inside the *last* user turn, so it silently disappears from `[system, user, assistant]` training examples. The formatter detects this and folds it into the user turn. |

Any other causal LM works with `family: generic` (LoRA targets `all-linear`).

### How the training data is built

- **Completion-only loss.** Every sequence is `tokens(inference prompt) + tokens(completion)`. Prompt tokens get
  label `-100`, so the masked prefix is exactly what the model receives at inference. This holds even for templates
  whose generation prompt isn't a string prefix of the conversation, and when BPE would merge a token across the
  boundary (both cases are unit-tested).
- **Templates are probed, not assumed.** Each tokenizer's chat template is rendered with probe messages to detect
  dropped or rejected system turns.
- **Targets are never truncated.** Examples longer than `max_seq_length` are dropped and counted. A model trained on
  half a JSON object learns to emit half a JSON object.
- **The model learns to stop.** The end-of-turn token is part of the target, and generation stops on every
  end-of-turn id (`<|eot_id|>`, `<|im_end|>`, `</s>`, plus the model's `generation_config`).

### Hardware policy

| device | weights | autocast | QLoRA |
|---|---|---|---|
| CUDA (Ampere+) | bf16 | bf16 AMP | bitsandbytes NF4 + paged 8-bit AdamW |
| CUDA (T4/V100) | fp16 | fp16 AMP with loss scaling | NF4 with fp16 compute |
| Apple Silicon | bf16 | none: frozen base in bf16, adapters in fp32 | bitsandbytes 0.50 NF4 (verified on an M-series Mac) |
| CPU | fp32 | none | bitsandbytes CPU backend |

Gradient checkpointing, length-grouped batching, cosine schedule with warmup, early stopping on eval loss and
best-checkpoint restore are all configurable. Multi-GPU (DDP) follows the standard `accelerate launch` /
`torchrun` path, with each rank pinning the model to its `LOCAL_RANK` GPU and only rank 0 writing artifacts; it is
implemented but not exercised in this repo's tests. A plain single-process QLoRA run on a multi-GPU host is refused
with instructions, because transformers would otherwise put n_gpu× the batch on one GPU.

### Recipes

| recipe | model | method | hardware (approx.) |
|---|---|---|---|
| `qwen2.5-0.5b-lora.yaml` | Qwen2.5 0.5B | LoRA | CPU, Apple Silicon, any GPU |
| `llama3.2-1b-lora.yaml` | Llama 3.2 1B | LoRA | Apple Silicon or 8 GB GPU |
| `qwen2.5-1.5b-dora.yaml` / `-ia3.yaml` | Qwen2.5 1.5B | DoRA / IA3 | Apple Silicon or 8-16 GB GPU |
| `llama3.1-8b-qlora.yaml` | Llama 3.1 8B | QLoRA | 16-24 GB GPU |
| `qwen2.5-7b-qlora.yaml` | Qwen2.5 7B | QLoRA | 16-24 GB GPU |
| `mistral-7b-qlora.yaml` | Mistral 7B v0.3 | QLoRA | 16-24 GB GPU |
| `mistral-7b-lora.yaml` | Mistral 7B v0.3 | LoRA (bf16 base) | 24 GB+ GPU or 32 GB+ Apple Silicon |

Recipes inherit from [`configs/train/base.yaml`](configs/train/base.yaml). Any field can be overridden from the
CLI, e.g. `--set training.learning_rate=1e-4 --set peft.r=32`.

**Each run directory** (`runs/<name>/`) holds the adapter and tokenizer, resumable checkpoints, a streaming
`train_log.jsonl`, the resolved config, and `manifest.json` with full lineage: dataset sha256, model and family,
trainable-parameter count, hardware, precision, library versions, timings, peak memory and final eval loss.

## 3. Evaluation

`llmft eval --run runs/<name>`, implemented in [`src/llmft/eval/`](src/llmft/eval/) and
[`src/llmft/tasks/clinical.py`](src/llmft/tasks/clinical.py).

**Fair baselines on the same weights.** The base model is evaluated *in the same process with the adapter disabled*,
both zero-shot (the system prompt contains the full schema and normalisation rules) and few-shot (3 exemplars
drawn round-robin from easy/medium/hard training examples). The comparison isolates exactly what fine-tuning
changed.

**Metrics:**

| metric | meaning |
|---|---|
| JSON valid | output parses as a JSON object (code fences and chatter tolerated) |
| schema valid | passes the pydantic contract: all keys, correct types, no extras |
| exact match | every extracted fact equals the reference |
| precision / recall / **F1** | micro-averaged over atomic facts. Each medication contributes name, dose and frequency separately, so a correct drug with a wrong dose earns partial credit. |
| F1 by field group | demographics, chief complaint, conditions, medications, allergies, vitals, smoking |
| F1 by difficulty | easy / medium / hard, which shows whether the model learned to ignore hard negatives |
| throughput | generated tokens/s, examples/s, truncation count |

**Deterministic decoding.** Greedy decoding with every sampling knob pinned. transformers fills unset generation
fields from the model's own `generation_config` (Qwen2.5-Instruct, for example, ships a repetition penalty above 1,
which corrupts greedy JSON). Without pinning, baselines would silently decode differently per family.

Each evaluation writes per-example `predictions_<variant>.jsonl`, `metrics.json` and a `report.md` with error
analysis: most-missed and most-hallucinated fact types plus the worst examples. `llmft report` and
`llmft matrix` aggregate runs into a leaderboard (`reports/*.md` + `.json`).

**Hosted-model reference baselines.** Any OpenAI-compatible API is scored with the same prompts and scorer, so
"fine-tuned 1B model vs. 20B API model" is a like-for-like comparison. The results appear in a *Reference models*
section of every leaderboard, with token usage recorded. Responses are cached, so re-scoring is free.

```bash
llmft eval --remote groq --remote-model openai/gpt-oss-20b --reasoning-effort low \
  --data data/processed/clinical-notes-v1 --max-samples 100 --baselines few_shot
llmft eval --remote local --remote-model clinical-lora --data ...   # this repo's server, vLLM, etc.
```

## 4. Deployment

Implemented in [`src/llmft/deploy/`](src/llmft/deploy/).

**Merge with verification:** `llmft merge --run runs/<name>`.

- Loads the base in full precision (QLoRA adapters are never merged into 4-bit weights), merges, then **checks the
  merged model's logits against base+adapter** and refuses to write the artifact if they diverge.
- Reloads the saved checkpoint and reports top-1 agreement, which includes bf16 rounding.
- Writes every end-of-turn token into `generation_config.eos_token_id` so vLLM/TGI stop correctly, plus a model card
  with lineage and eval metrics.

**OpenAI-compatible server:** `llmft serve --config configs/serve/clinical.yaml` (FastAPI).

| endpoint | purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat format, including SSE streaming with usage; works with the official `openai` SDK |
| `POST /v1/extract` | clinical note → **pydantic-validated** record (`valid`, `record`, `errors`, `usage`, `latency_ms`) |
| `GET /v1/models` | `base` plus one id per adapter |
| `GET /health`, `GET /metrics` | liveness and Prometheus metrics (requests, latency, tokens) |
| `GET /` | small demo UI |

- **Multi-adapter routing:** one base model in memory, adapters selected per request through the `model` field.
  Several fine-tunes share one GPU, and `base` serves the untouched model for A/B comparisons.
- **Production details:** optional bearer auth (`LLMFT_API_KEY`, constant-time comparison), prompt-length and
  `max_tokens` limits, OpenAI-style error envelopes, serialised access to the shared model, and **client-disconnect
  cancellation** for streams. A stopping criterion halts generation instead of holding the GPU until `max_tokens`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="...")
client.chat.completions.create(model="clinical-lora", messages=[...])
```

**Containers and scale-out:**

- [`deploy/docker/`](deploy/docker/): Dockerfile (CPU or CUDA via build arg; non-root user; healthcheck) plus a
  compose file serving a merged model.
- [`deploy/vllm/docker-compose.yml`](deploy/vllm/docker-compose.yml): high-throughput multi-LoRA serving with vLLM.
  vLLM serves LoRA adapters directly. Merge DoRA/IA3 adapters first and serve them as plain models.

**Screenshots**

| Leaderboard (`reports/leaderboard.md`) | Demo UI served by `llmft serve` |
|---|---|
| ![Leaderboard](docs/screenshots/leaderboard.png) | ![Serving UI](docs/screenshots/serving-ui.png) |

The `tiny-*` rows use randomly initialised weights, so their 0% scores and the UI's invalid JSON are expected: they
prove the pipeline mechanics only. The hosted-model reference rows are real results (gpt-5.6-luna, n=299).

## What is verified

Everything below was run in this repository on an Apple M5 Pro (macOS, PyTorch 2.15, transformers 5.24, PEFT 0.22,
bitsandbytes 0.50). The tiny models have **random weights**: these checks prove the pipeline is correct, not how
good a real model gets. Hugging Face and Groq were not reachable from the development network. Real hosted-model
results come from an Azure OpenAI deployment (next section); the Groq path uses the same client and was verified
against this repo's own OpenAI-compatible server.

| check | result |
|---|---|
| Offline test suite (`make test`) | 127 passed in under a minute on CPU |
| `make smoke`: 3 families × 4 methods, each trained, evaluated, put on the leaderboard and merged | 12/12 runs in about 1.5 minutes on Apple Silicon (MPS) |
| **Learning sanity check**: LoRA trained to memorise 4 examples, then evaluated through the real generation and scoring path | Llama 3, Qwen2 and Mistral: F1 = 1.00, exact match = 100%, 4/4 generations stop on the end-of-turn token. The same weights with the adapter disabled score F1 = 0.00. |
| Merge equivalence (LoRA, QLoRA, DoRA, IA3) | max \|Δlogit\| between 2.7e-7 and 5.4e-7 in fp32; 100% top-1 agreement after an fp32 reload (≥99.7% with bf16-saved weights) |
| Batched (left-padded) vs single-prompt logits | identical within 1e-4 |
| OpenAI SDK compatibility | official `openai` client: completions, streaming with usage, 404 → `NotFoundError` |
| Hosted-model evaluation path | run against this repo's server: F1 = 1.00 on the memorised examples; the re-run is served entirely from cache |
| **Real LLM teacher** (gpt-5.6-luna, Azure OpenAI) | 260/260 generated notes passed verification; 200 were added to the dataset (130k tokens) |
| **Real hosted baseline** (gpt-5.6-luna, Azure OpenAI) | all 299 test notes, zero- and 3-shot (see below) |
| QLoRA on Apple Silicon | bitsandbytes NF4 forward and backward on MPS and CPU |

The learning check (`tests/test_training.py::test_adapter_learns_and_eval_measures_it`) is the important one. It
can only pass if loss masking, end-of-turn learning, left-padded batched generation, stop-token handling, decoding
and scoring are all correct, for every model family.

### Real result: what a frontier model gets wrong without fine-tuning

`llmft eval --remote azure --reasoning-effort low --baselines few_shot` on the full test split (n = 299, the same
prompts and scorer used for fine-tuned models):

| gpt-5.6-luna | JSON valid | schema valid | exact match | F1 | conditions F1 | chief complaint F1 | medications F1 | demographics / vitals / smoking F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zero-shot | 100% | 100% | 34.8% | 89.8% | 75.7% | 59.9% | 90.2% | 100% / 100% / 100% |
| 3-shot | 100% | 100% | 43.5% | 92.4% | 80.1% | 75.9% | 92.4% | 99.9% / 100% / 100% |

The model reads the notes perfectly (demographics, vitals and smoking status are all 100%), yet only 35–44% of
records come out exactly right. The errors are almost all **house-vocabulary normalisation**:

- "reactive airway disease" instead of `asthma`;
- "degenerative joint disease" instead of `osteoarthritis`;
- "depression" instead of `major depressive disorder`;
- "routine follow-up" instead of `follow-up visit`;
- "cholecalciferol" instead of `vitamin d3`;
- medication frequencies that don't use the canonical wording.

Few-shot examples help but can't cover every mapping. A schema-specific fine-tune learns exactly these conventions,
and this baseline is the bar the real-model fine-tunes below need to beat (`make benchmark`, `make small`).

**LLM teacher in practice.** With the first prompt, 214 of 260 gpt-5.6-luna notes (82%) passed verification. All
46 rejections (44 bullet-style, 2 SOAP) were notes that silently omitted the patient's age or sex, which would have
produced labels the note doesn't support. Adding an explicit demographics instruction raised acceptance to 260/260
(100%). One verifier bug surfaced too ("27-y/o F" wasn't recognised as female) and is now fixed and covered by a
test. All of these numbers were recomputed from the response cache at no extra API cost.

## Running the real-model benchmarks

The benchmark matrices produce the headline numbers on real weights:

```bash
make benchmark   # reports/families-qlora.md   : Llama 3.1 8B vs Qwen2.5 7B vs Mistral 7B (QLoRA, one 24 GB GPU)
make ablation    # reports/methods-ablation.md : LoRA vs QLoRA vs DoRA vs IA3 on Qwen2.5 1.5B
make small       # reports/small-models.md     : Llama 3.2 1B, Qwen2.5 0.5B and 1.5B with LoRA (Apple Silicon OK)
```

Each leaderboard row reports base zero-shot, base few-shot and fine-tuned F1 with the delta, exact match, JSON
validity, trainable-parameter %, training time, peak memory and eval loss. Per-run `report.md` files break results
down by field group and difficulty. Look at the **hard** tier: that's where prompting struggles with family history,
negations and discontinued drugs. Matrices continue past individual failures and record them in `*_status.json`.

## Engineering decisions

- **Loss masking is implemented, not delegated.** It works with any chat template, is tested per family, and
  surfaced two real problems: Mistral's dropped system prompt, and BPE tokens spanning the prompt/completion boundary.
- **The same formatter is used for training, evaluation and serving**, so prompts can't drift between stages.
- **Baselines share weights with the fine-tune** (adapter disabled) instead of being re-loaded or prompted
  differently.
- **Decoding parameters are pinned**, since model-shipped generation configs silently change baseline behaviour.
- **QLoRA adapters are merged into the full-precision base**, and every merge is numerically verified before it is
  written.
- **Lineage everywhere:** dataset sha256, config, versions and hardware are recorded in each run manifest and model
  card.
- **Offline by design:** tiny models with real architectures and family-accurate templates make the whole pipeline
  testable in CI without downloads or GPUs.

Possible extensions: preference tuning (DPO/ORPO) on top of SFT, FSDP/DeepSpeed recipes for 70B-class models,
grammar-constrained decoding as a complement to fine-tuning, GGUF export for llama.cpp/Ollama, and an LLM-judge for
free-text fields.

## Project layout

```text
configs/
  data/clinical_notes.yaml        dataset recipe
  train/*.yaml                    training recipes (base.yaml + per model/method)
  experiments/*.yaml              model x method matrices (tiny, families-qlora, methods-ablation, small-models)
  serve/*.yaml                    serving configs (multi-adapter)
src/llmft/
  cli.py                          `llmft` command line
  config.py                       pydantic configs, YAML inheritance, --set overrides
  hardware.py                     device / precision / optimizer policy
  data/                           sources, processing (PII, MinHash dedupe, splits), builder, chat formatting
  tasks/                          clinical schema + scorer, synthetic generator, LLM teacher + verifier, generic task
  models/                         family registry + presets, loading, tiny offline models
  train/                          PEFT factory (LoRA/QLoRA/DoRA/IA3), Trainer runner + manifests
  eval/                           evaluation runner (baselines, per-difficulty, hosted models), reports, leaderboard
  deploy/                         merge + verification, OpenAI-compatible server
  inference.py                    shared generation engine (batched, streaming, multi-adapter)
  remote.py                       OpenAI-compatible API client (Groq/OpenAI/vLLM) with caching and retries
  experiments.py                  experiment matrix runner
deploy/                           Dockerfile, docker compose, vLLM multi-LoRA compose
tests/                            offline unit + integration tests (tiny models)
```

## License

MIT. Model weights are subject to their own licenses; check each model card (for example, the Llama 3 Community
License, and Apache-2.0 for most Qwen2.5 sizes and for Mistral 7B v0.3). The synthetic clinical notes contain no
real patient data. This is a portfolio project, not a medical device.

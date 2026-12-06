"""Build tiny, randomly-initialised Llama 3 / Qwen2 / Mistral models for offline tests and CI.

The models use the real architectures (``LlamaForCausalLM``, ``Qwen2ForCausalLM``, ``MistralForCausalLM``)
with grouped-query attention, plus tokenizers that carry each family's control tokens and chat-template
format (byte-level BPE for Llama 3/Qwen, SentencePiece-style Metaspace BPE for Mistral). They exercise every
code path - chat templating, loss masking, LoRA/QLoRA/DoRA/IA3, merging and serving - without network access.
They are NOT useful language models.
"""

from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
    GenerationConfig,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from llmft.models.registry import get_family

TINY_FAMILIES = ("llama3", "qwen", "mistral")

_SPECIALS = {
    "llama3": [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<|finetune_right_pad_id|>",
    ],
    "qwen": ["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    "mistral": ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"],
}
_ROLES = {
    "llama3": {"bos_token": "<|begin_of_text|>", "eos_token": "<|eot_id|>"},
    "qwen": {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"},
    "mistral": {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"},
}
_STOPS = {
    "llama3": ["<|eot_id|>", "<|end_of_text|>"],
    "qwen": ["<|im_end|>", "<|endoftext|>"],
    "mistral": ["</s>"],
}


def _corpus(num_examples: int = 400) -> list[str]:
    from llmft.tasks.clinical_synth import generate_clinical_notes

    texts = []
    for record in generate_clinical_notes(num_examples, seed=1234):
        texts.extend(m["content"] for m in record["messages"])
    texts.append("Hello! How can I help you today? The quick brown fox jumps over the lazy dog.")
    return texts


def _train_tokenizer(family: str, corpus: list[str], vocab_size: int) -> Tokenizer:
    specials = _SPECIALS[family]
    if family == "mistral":
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first")
        tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="first")
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=specials, show_progress=False)
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=specials,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
    tok.train_from_iterator(corpus, trainer)
    tok.add_special_tokens(specials)
    return tok


def build_tiny_model(
    family: str,
    out_dir: str | Path,
    *,
    vocab_size: int = 2048,
    hidden_size: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    intermediate_size: int = 128,
    seed: int = 0,
    corpus: list[str] | None = None,
) -> Path:
    if family not in TINY_FAMILIES:
        raise ValueError(f"tiny models exist for {TINY_FAMILIES}, not {family!r}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw = _train_tokenizer(family, corpus or _corpus(), vocab_size)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, model_max_length=2048, clean_up_tokenization_spaces=False, **_ROLES[family]
    )
    tokenizer.chat_template = get_family(family).chat_template
    tokenizer.save_pretrained(out)

    vocab = tokenizer.get_vocab()
    eos_ids = [vocab[t] for t in _STOPS[family]]
    common = dict(
        vocab_size=len(tokenizer),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=2048,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=eos_ids[0],
        pad_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(seed)
    if family == "llama3":
        model = LlamaForCausalLM(LlamaConfig(**common, tie_word_embeddings=False))
    elif family == "qwen":
        model = Qwen2ForCausalLM(Qwen2Config(**common, tie_word_embeddings=True, use_sliding_window=False))
    else:
        model = MistralForCausalLM(MistralConfig(**common, tie_word_embeddings=False, sliding_window=None))
    model.generation_config = GenerationConfig(
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=eos_ids,
        pad_token_id=tokenizer.pad_token_id,
    )
    model.save_pretrained(out)
    (out / "README.md").write_text(
        f"# tiny-{family}\n\nRandomly initialised `{type(model).__name__}` "
        f"({sum(p.numel() for p in model.parameters()):,} params) with a {get_family(family).display}-format "
        "tokenizer and chat template. Built by `llmft tiny-models` for offline tests. Not a usable language model.\n",
        encoding="utf-8",
    )
    return out


def build_all(out_root: str | Path = "models", **kwargs) -> list[Path]:
    corpus = _corpus()
    return [build_tiny_model(f, Path(out_root) / f"tiny-{f}", corpus=corpus, **kwargs) for f in TINY_FAMILIES]

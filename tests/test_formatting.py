import pytest
import torch

from llmft.data.formatting import IGNORE_INDEX, ChatFormatter, CompletionCollator, FormattingError, SFTDataset
from llmft.models.loading import load_tokenizer, resolve_model
from llmft.models.registry import FamilySpec
from llmft.utils import read_jsonl

from .conftest import FAMILIES

EOT = {"llama3": "<|eot_id|>", "qwen": "<|im_end|>", "mistral": "</s>"}
CONVERSATION = [
    {"role": "system", "content": "Return JSON only."},
    {"role": "user", "content": "Clinical note:\n58 y/o M, HTN."},
    {"role": "assistant", "content": '{"age": 58, "conditions": ["hypertension"]}'},
]


def _formatter(tiny_models, family):
    resolved = resolve_model(str(tiny_models[family]))
    assert resolved.family.name == family
    return ChatFormatter(load_tokenizer(resolved), resolved.family)


@pytest.mark.parametrize("family", FAMILIES)
def test_only_the_assistant_turn_is_trained(tiny_models, family):
    formatter = _formatter(tiny_models, family)
    encoded = formatter.encode_example(CONVERSATION, max_length=4096)
    labels = [t for t in encoded["labels"] if t != IGNORE_INDEX]
    trained = formatter.tokenizer.decode(labels).strip()
    assert trained.startswith(CONVERSATION[-1]["content"])
    assert EOT[family] in trained  # the model must learn to stop
    masked_ids = [
        t for t, lab in zip(encoded["input_ids"], encoded["labels"], strict=True) if lab == IGNORE_INDEX
    ]
    masked = formatter.tokenizer.decode(masked_ids)
    assert "58 y/o M" in masked and "Return JSON only." in masked
    first = next(i for i, lab in enumerate(encoded["labels"]) if lab != IGNORE_INDEX)
    assert all(lab != IGNORE_INDEX for lab in encoded["labels"][first:])


@pytest.mark.parametrize("family", FAMILIES)
def test_inference_prompt_is_exact_prefix_of_training_sequence(tiny_models, family):
    formatter = _formatter(tiny_models, family)
    encoded = formatter.encode_example(CONVERSATION, max_length=4096)
    prompt_ids = formatter.encode_prompt(CONVERSATION)
    first = next(i for i, lab in enumerate(encoded["labels"]) if lab != IGNORE_INDEX)
    assert encoded["input_ids"][:first] == prompt_ids


def test_mistral_system_prompt_is_preserved_by_merging(tiny_models):
    formatter = _formatter(tiny_models, "mistral")
    assert formatter.merge_system
    raw = formatter.tokenizer.apply_chat_template(CONVERSATION, tokenize=False)
    assert "Return JSON only." not in raw  # the original template silently drops it
    assert "Return JSON only." in formatter.render_prompt(CONVERSATION)


def test_llama_and_qwen_keep_native_system_turns(tiny_models):
    assert not _formatter(tiny_models, "llama3").merge_system
    assert not _formatter(tiny_models, "qwen").merge_system


def test_templates_rejecting_system_role_are_handled(tiny_models):
    formatter = _formatter(tiny_models, "qwen")
    formatter.tokenizer.chat_template = (
        "{% for m in messages %}{% if m['role'] == 'system' %}{{ raise_exception('no system') }}{% endif %}"
        "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    rebuilt = ChatFormatter(formatter.tokenizer, formatter.family)
    assert rebuilt.merge_system
    assert rebuilt.encode_example(CONVERSATION, 4096) is not None


def test_non_prefix_template_trains_on_the_inference_prompt(tiny_models):
    formatter = _formatter(tiny_models, "qwen")
    # Generation prompt differs from how assistant turns are rendered (like some reasoning-model templates).
    formatter.tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{% if m['role'] == 'assistant' %}[final] {% endif %}"
        "{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n[draft] {% endif %}"
    )
    rebuilt = ChatFormatter(formatter.tokenizer, formatter.family)
    encoded = rebuilt.encode_example(CONVERSATION, 4096)
    trained = formatter.tokenizer.decode([t for t in encoded["labels"] if t != IGNORE_INDEX])
    assert trained.strip().startswith(CONVERSATION[-1]["content"])
    prompt_ids = rebuilt.encode_prompt(CONVERSATION)
    assert encoded["input_ids"][: len(prompt_ids)] == prompt_ids


def test_token_merging_across_the_boundary_keeps_first_completion_token(tiny_models):
    formatter = _formatter(tiny_models, "qwen")
    # String-prefix consistent, but the trailing space of the prompt would merge with "{" under joint BPE.
    formatter.tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{% if m['role'] == 'assistant' %}Answer: {% endif %}"
        "{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\nAnswer: {% endif %}"
    )
    rebuilt = ChatFormatter(formatter.tokenizer, formatter.family)
    encoded = rebuilt.encode_example(CONVERSATION, 4096)
    prompt_ids = rebuilt.encode_prompt(CONVERSATION)
    assert encoded["input_ids"][: len(prompt_ids)] == prompt_ids
    trained = formatter.tokenizer.decode([t for t in encoded["labels"] if t != IGNORE_INDEX])
    assert trained.startswith(CONVERSATION[-1]["content"])


def test_examples_longer_than_max_length_are_dropped_not_truncated(tiny_models, dataset_dir):
    formatter = _formatter(tiny_models, "qwen")
    records = read_jsonl(dataset_dir / "train.jsonl", limit=20)
    full, _ = SFTDataset.from_records(records, formatter, max_length=4096)
    cutoff = sorted(len(e["input_ids"]) for e in full.examples)[10]
    short, stats = SFTDataset.from_records(records, formatter, max_length=cutoff)
    assert stats["dropped_too_long"] > 0 and len(short) + stats["dropped_too_long"] == 20
    assert all(len(e["input_ids"]) <= cutoff for e in short.examples)


def test_last_message_must_be_assistant(tiny_models):
    with pytest.raises(FormattingError):
        _formatter(tiny_models, "qwen").encode_example(CONVERSATION[:-1], 4096)


def test_collator_pads_right_and_ignores_padding_in_loss():
    batch = CompletionCollator(pad_token_id=0, pad_to_multiple_of=4)(
        [
            {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
            {"input_ids": [8], "attention_mask": [1], "labels": [8]},
        ]
    )
    assert batch["input_ids"].tolist() == [[5, 6, 7, 0], [8, 0, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0], [1, 0, 0, 0]]
    assert batch["labels"].tolist() == [[-100, 6, 7, -100], [8, -100, -100, -100]]
    assert batch["input_ids"].dtype == torch.long


def test_generic_family_requires_a_template(tiny_models):
    from transformers import AutoTokenizer

    from llmft.models.loading import prepare_tokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_models["qwen"])
    tokenizer.chat_template = None
    with pytest.raises(ValueError, match="no chat template"):
        prepare_tokenizer(tokenizer, FamilySpec(name="generic", display="g", model_types=()))

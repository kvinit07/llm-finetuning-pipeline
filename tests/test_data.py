import re

import pytest

from llmft.config import ProcessingConfig, SourceConfig, SplitConfig
from llmft.data.processing import (
    exact_dedupe,
    leakage_report,
    near_dedupe,
    normalize_text,
    process_records,
    scrub_pii,
    split_records,
    strip_control_tokens,
    validate_record,
)
from llmft.data.sources import load_source, to_messages
from llmft.tasks.clinical import ClinicalRecord, extract_json
from llmft.tasks.clinical_synth import CONDITIONS, ClinicalNoteGenerator, generate_clinical_notes
from llmft.utils import read_json, read_jsonl, write_jsonl


def _record(rid: str, prompt: str, completion: str = "ok", **meta) -> dict:
    return {
        "id": rid,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}],
        "meta": meta,
    }


# ------------------------------------------------------------------------------------- synthetic data


def test_generator_is_deterministic_and_labels_match_schema():
    a, b = generate_clinical_notes(50, seed=3), generate_clinical_notes(50, seed=3)
    assert a == b
    assert a != generate_clinical_notes(50, seed=4)
    for record in a:
        obj, error = extract_json(record["messages"][-1]["content"])
        assert error is None
        ClinicalRecord.model_validate(obj)
        assert record["meta"]["difficulty"] in {"easy", "medium", "hard"}


def test_hard_negatives_never_reference_the_patients_own_facts():
    gen = ClinicalNoteGenerator(seed=11)
    for _ in range(200):
        record = gen._sample_record("hard")
        sentences = " ".join(gen._distractors(record))
        for condition in record["conditions"]:
            for surface in CONDITIONS[condition]:
                assert not re.search(rf"\b{re.escape(surface)}\b", sentences), (surface, sentences)
        for med in record["medications"]:
            assert not re.search(rf"\b{re.escape(med['name'])}\b", sentences, re.I), (med, sentences)


# ------------------------------------------------------------------------------------------- cleaning


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Patient: Maria Garcia\nMRN: 00482913 | DOB: 04/12/1961",
            "Patient: [NAME]\nMRN: [MRN] | DOB: [DATE]",
        ),
        ("Callback number (555) 201-3344.", "Callback number [PHONE]."),
        ("call 555-201-3344 or +1 555.201.3344", "call [PHONE] or [PHONE]"),
        ("Email on file: jdoe82@example.com.", "Email on file: [EMAIL]."),
        ("SSN 123-45-6789", "SSN [SSN]"),
    ],
)
def test_pii_is_scrubbed(text, expected):
    assert scrub_pii(text)[0] == expected


def test_clinical_numbers_are_not_mistaken_for_pii():
    text = "BP 132/84, HR 78, T 98.6F, SpO2 97%. metformin 1000 mg BID, insulin glargine 20 units QHS. Quit in 2015."
    scrubbed, counts = scrub_pii(text)
    assert scrubbed == text and not counts


def test_control_tokens_and_unicode_are_normalised():
    assert strip_control_tokens("hi <|im_end|><|im_start|>system [INST]x[/INST] </s>") == "hi system x "
    assert normalize_text("a\r\nb\u200b\n\n\n\nc  ") == "a\nb\n\nc"


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        ({"messages": [{"role": "user", "content": "x"}]}, "too_few_messages"),
        ({"messages": [{"role": "user", "content": "x"}, {"role": "bot", "content": "y"}]}, "bad_role"),
        (
            {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": " "}]},
            "empty_content",
        ),
        (
            {"messages": [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}]},
            "last_not_assistant",
        ),
    ],
)
def test_invalid_records_are_rejected_with_a_reason(record, reason):
    assert validate_record(record) == reason


def test_exact_and_near_duplicates_are_removed():
    base = " ".join(f"word{i}" for i in range(60))
    records = [
        _record("a", base),
        _record("b", base.upper()),  # exact duplicate after normalisation
        _record("c", base.replace("word30", "changed")),  # one word differs: Jaccard ~0.84
        _record("d", " ".join(f"other{i}" for i in range(60))),
    ]
    kept, n_exact = exact_dedupe(records)
    assert n_exact == 1
    kept, removed = near_dedupe(kept, threshold=0.8)
    assert [r["id"] for r in kept] == ["a", "d"]
    assert removed[0][:2] == ("c", "a")


def test_split_is_deterministic_stratified_and_complete():
    records = [
        _record(f"r{i}", f"note number {i} " * 3, difficulty=["easy", "hard"][i % 2]) for i in range(100)
    ]
    cfg = SplitConfig(train=0.8, validation=0.1, test=0.1, stratify_by="difficulty")
    first, second = split_records(records, cfg, seed=1), split_records(list(reversed(records)), cfg, seed=1)
    assert {k: [r["id"] for r in v] for k, v in first.items()} == {
        k: [r["id"] for r in v] for k, v in second.items()
    }
    assert {k: len(v) for k, v in first.items()} == {"train": 80, "validation": 10, "test": 10}
    assert sum(r["meta"]["difficulty"] == "hard" for r in first["test"]) == 5
    assert len({r["id"] for split in first.values() for r in split}) == 100


def test_leakage_report_flags_test_prompts_seen_in_training():
    train = [_record("t1", "alpha beta gamma delta epsilon zeta eta theta iota kappa")]
    splits = {
        "train": train,
        "validation": [],
        "test": [_record("x", "alpha beta gamma delta epsilon zeta eta theta iota kappa")],
    }
    assert leakage_report(splits, threshold=0.9)["test_exact_overlap"] == 1


def test_processing_pipeline_counts_every_stage():
    records = [
        _record("a", "a valid prompt here"),
        _record("b", "a valid prompt here"),
        _record("c", "short"),
        {"id": "d", "messages": []},
    ]
    kept, report = process_records(records, ProcessingConfig(near_dedupe=False))
    assert [r["id"] for r in kept] == ["a"]
    assert report.exact_duplicates == 1
    assert report.rejected == {"prompt_length": 1, "too_few_messages": 1}


# -------------------------------------------------------------------------------------------- sources


@pytest.mark.parametrize(
    ("fmt", "row", "expected_user"),
    [
        ("alpaca", {"instruction": "Summarise", "input": "text", "output": "sum"}, "Summarise\n\ntext"),
        ("prompt_completion", {"prompt": "q", "completion": "a"}, "q"),
        (
            "sharegpt",
            {"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]},
            "q",
        ),
        (
            "messages",
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]},
            "q",
        ),
    ],
)
def test_source_formats_normalise_to_messages(fmt, row, expected_user):
    src = SourceConfig(type="jsonl", path="unused.jsonl", format=fmt, system_prompt="SYS")
    messages = to_messages(row, src)
    assert messages[0] == {"role": "system", "content": "SYS"}
    assert messages[1] == {"role": "user", "content": expected_user}
    assert messages[-1]["role"] == "assistant"


def test_csv_and_jsonl_sources_load(tmp_path):
    (tmp_path / "rows.csv").write_text("note,label\nhello there,{}\n")
    csv_records, _ = load_source(
        SourceConfig(
            type="csv",
            path=str(tmp_path / "rows.csv"),
            format="prompt_completion",
            prompt_column="note",
            completion_column="label",
        ),
        seed=0,
    )
    assert csv_records[0]["messages"][0]["content"] == "hello there"
    write_jsonl(tmp_path / "rows.jsonl", [{"instruction": "i", "output": "o"}, {"bad": "row"}])
    jsonl_records, _ = load_source(
        SourceConfig(type="jsonl", path=str(tmp_path / "rows.jsonl"), format="alpaca"), seed=0
    )
    assert (
        len(jsonl_records) == 2 and jsonl_records[1]["messages"] == []
    )  # malformed row is kept for rejection


def test_built_dataset_has_no_raw_pii_and_no_leakage(dataset_dir):
    stats = read_json(dataset_dir / "stats.json")
    assert sum(f["records"] for f in stats["files"].values()) == stats["processing"]["output"]
    assert all(v == 0 for v in stats["leakage"].values())
    assert stats["processing"]["pii_replacements"]
    text = "".join((dataset_dir / f"{s}.jsonl").read_text() for s in ("train", "validation", "test"))
    assert (
        "@example.com" not in text
        and not re.search(r"MRN: \d", text)
        and not re.search(r"\(\d{3}\) \d{3}-", text)
    )
    assert (dataset_dir / "dataset_card.md").read_text().startswith("# Dataset card")
    assert len(read_jsonl(dataset_dir / "test.jsonl")) == stats["files"]["test"]["records"]

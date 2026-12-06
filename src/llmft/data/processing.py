"""Record-level data processing: cleaning, PII scrubbing, de-duplication, splitting and leakage checks.

All functions operate on canonical records ``{"id": str, "messages": [{"role", "content"}], "meta": {}}``
and are deterministic for a given seed.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from llmft.config import ProcessingConfig, SplitConfig

VALID_ROLES = {"system", "user", "assistant"}

# ----------------------------------------------------------------------------------- normalisation

_CONTROL_TOKENS = re.compile(r"<\|[A-Za-z0-9_]{1,40}\|>|</?s>|\[/?INST\]|<(?:start|end)_of_turn>")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def strip_control_tokens(text: str) -> str:
    """Remove chat-template control strings so user data can't forge turn boundaries."""
    return _CONTROL_TOKENS.sub("", text)


# ------------------------------------------------------------------------------------ PII scrubbing

# Label-anchored patterns first (names/MRN/DOB), then free-floating identifiers. Order matters.
_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "NAME",
        re.compile(r"\b(Patient|Pt name|Name)(\s*:\s*)[A-Z][a-z]+(?:[ '-][A-Z][a-z]+){0,3}"),
        r"\1\2[NAME]",
    ),
    (
        "MRN",
        re.compile(r"\b(MRN|Medical Record (?:Number|No\.?))(\s*[:#]?\s*)\d{5,12}\b", re.I),
        r"\1\2[MRN]",
    ),
    (
        "DOB",
        re.compile(r"\b(DOB|Date of Birth)(\s*:?\s*)\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.I),
        r"\1\2[DATE]",
    ),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (
        "PHONE",
        re.compile(r"(?<![\w/])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}\b"),
        "[PHONE]",
    ),
]


def scrub_pii(text: str) -> tuple[str, Counter[str]]:
    counts: Counter[str] = Counter()
    for label, pattern, replacement in _PII_PATTERNS:
        text, n = pattern.subn(replacement, text)
        if n:
            counts[label] += n
    return text, counts


# ------------------------------------------------------------------------------------- validation


def validate_record(record: dict[str, Any]) -> str | None:
    """Return a rejection reason or ``None`` if the record is usable for SFT."""
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return "too_few_messages"
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in VALID_ROLES:
            return "bad_role"
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            return "empty_content"
    if messages[-1]["role"] != "assistant":
        return "last_not_assistant"
    if not any(m["role"] == "user" for m in messages):
        return "no_user_turn"
    if any(m["role"] == "system" for m in messages[1:]):
        return "system_not_first"
    return None


def prompt_text(record: dict[str, Any]) -> str:
    return "\n".join(m["content"] for m in record["messages"][:-1] if m["role"] != "system")


def completion_text(record: dict[str, Any]) -> str:
    return record["messages"][-1]["content"]


# ---------------------------------------------------------------------------------- de-duplication


def _dedupe_key(record: dict[str, Any]) -> str:
    text = " ".join(m["content"] for m in record["messages"] if m["role"] != "system")
    return hashlib.sha1(re.sub(r"\s+", " ", text.lower()).strip().encode()).hexdigest()


def exact_dedupe(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    seen: set[str] = set()
    kept = []
    for record in records:
        key = _dedupe_key(record)
        if key not in seen:
            seen.add(key)
            kept.append(record)
    return kept, len(records) - len(kept)


def shingles(text: str, k: int) -> set[str]:
    tokens = re.findall(r"\w+", text.lower())
    if len(tokens) <= k:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


class MinHashLSH:
    """MinHash signatures + banded LSH for near-duplicate candidate search, verified with exact Jaccard."""

    _PRIME = np.uint64((1 << 61) - 1)
    _MAX = np.uint64((1 << 32) - 1)

    def __init__(self, threshold: float, num_perm: int = 128, seed: int = 1):
        self.threshold = threshold
        self.num_perm = num_perm
        gen = np.random.default_rng(seed)
        self._a = gen.integers(1, int(self._PRIME), size=num_perm, dtype=np.uint64)
        self._b = gen.integers(0, int(self._PRIME), size=num_perm, dtype=np.uint64)
        self.bands, self.rows = self._choose_bands(threshold, num_perm)
        self._buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(self.bands)]

    @staticmethod
    def _choose_bands(threshold: float, num_perm: int) -> tuple[int, int]:
        # Pick the band layout whose S-curve midpoint (1/b)^(1/r) sits safely below the threshold so that
        # true near-duplicates are almost always proposed as candidates; exact Jaccard removes false hits.
        best = (num_perm, 1)
        for rows in range(1, num_perm + 1):
            if num_perm % rows:
                continue
            bands = num_perm // rows
            if (1 / bands) ** (1 / rows) <= max(threshold - 0.15, 0.05):
                best = (bands, rows)
        return best

    def signature(self, items: Iterable[str]) -> np.ndarray:
        hashes = np.fromiter(
            (int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little") for s in items),
            dtype=np.uint64,
        )
        if hashes.size == 0:
            return np.full(self.num_perm, self._MAX, dtype=np.uint64)
        with np.errstate(over="ignore"):
            permuted = (np.outer(self._a, hashes) + self._b[:, None]) % self._PRIME & self._MAX
        return permuted.min(axis=1)

    def query_and_insert(self, key: int, signature: np.ndarray, insert: bool = True) -> set[int]:
        candidates: set[int] = set()
        for band in range(self.bands):
            chunk = signature[band * self.rows : (band + 1) * self.rows].tobytes()
            bucket = self._buckets[band][chunk]
            candidates.update(bucket)
            if insert:
                bucket.append(key)
        return candidates


def near_dedupe(
    records: list[dict[str, Any]], threshold: float, shingle_size: int = 5, num_perm: int = 128
) -> tuple[list[dict[str, Any]], list[tuple[str, str, float]]]:
    """Drop records whose prompt is a near-duplicate (Jaccard >= threshold) of an earlier kept record."""
    lsh = MinHashLSH(threshold, num_perm)
    kept: list[dict[str, Any]] = []
    kept_shingles: list[set[str]] = []
    removed: list[tuple[str, str, float]] = []
    for record in records:
        sh = shingles(prompt_text(record), shingle_size)
        sig = lsh.signature(sh)
        candidates = lsh.query_and_insert(len(kept), sig, insert=False)
        match = max(((jaccard(sh, kept_shingles[c]), c) for c in candidates), default=(0.0, -1))
        if match[0] >= threshold:
            removed.append((record["id"], kept[match[1]]["id"], round(match[0], 3)))
            continue
        lsh.query_and_insert(len(kept), sig, insert=True)
        kept.append(record)
        kept_shingles.append(sh)
    return kept, removed


# ------------------------------------------------------------------------------------ the pipeline


@dataclass
class ProcessingReport:
    input: int = 0
    rejected: Counter[str] = field(default_factory=Counter)
    pii_replacements: Counter[str] = field(default_factory=Counter)
    exact_duplicates: int = 0
    near_duplicates: int = 0
    near_duplicate_examples: list[tuple[str, str, float]] = field(default_factory=list)
    output: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "input": self.input,
            "rejected": dict(self.rejected),
            "pii_replacements": dict(self.pii_replacements),
            "exact_duplicates": self.exact_duplicates,
            "near_duplicates": self.near_duplicates,
            "near_duplicate_examples": self.near_duplicate_examples[:10],
            "output": self.output,
        }


def process_records(
    records: list[dict[str, Any]], cfg: ProcessingConfig
) -> tuple[list[dict[str, Any]], ProcessingReport]:
    report = ProcessingReport(input=len(records))
    cleaned: list[dict[str, Any]] = []
    for record in records:
        if reason := validate_record(record):
            report.rejected[reason] += 1
            continue
        messages = []
        for message in record["messages"]:
            content = message["content"]
            if cfg.normalize_unicode:
                content = normalize_text(content)
            if cfg.strip_control_tokens:
                content = strip_control_tokens(content)
            if cfg.scrub_pii:
                content, counts = scrub_pii(content)
                report.pii_replacements.update(counts)
            messages.append({"role": message["role"], "content": content})
        record = {**record, "messages": messages}
        if reason := validate_record(record):
            report.rejected[f"{reason}_after_cleaning"] += 1
            continue
        prompt_len, completion_len = len(prompt_text(record)), len(completion_text(record))
        if not cfg.min_prompt_chars <= prompt_len <= cfg.max_prompt_chars:
            report.rejected["prompt_length"] += 1
            continue
        if not cfg.min_completion_chars <= completion_len <= cfg.max_completion_chars:
            report.rejected["completion_length"] += 1
            continue
        cleaned.append(record)

    if cfg.exact_dedupe:
        cleaned, report.exact_duplicates = exact_dedupe(cleaned)
    if cfg.near_dedupe:
        cleaned, removed = near_dedupe(cleaned, cfg.near_dedupe_threshold, cfg.shingle_size, cfg.num_perm)
        report.near_duplicates = len(removed)
        report.near_duplicate_examples = removed
    report.output = len(cleaned)
    return cleaned, report


# ---------------------------------------------------------------------------------------- splitting


def _allocate(n: int, fractions: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation so split sizes always sum to ``n``."""
    raw = {k: n * f for k, f in fractions.items()}
    sizes = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - sizes[k], reverse=True)[: n - sum(sizes.values())]:
        sizes[k] += 1
    return sizes


def split_records(
    records: list[dict[str, Any]], cfg: SplitConfig, seed: int
) -> dict[str, list[dict[str, Any]]]:
    fractions = {"train": cfg.train, "validation": cfg.validation, "test": cfg.test}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = str(record.get("meta", {}).get(cfg.stratify_by, "_")) if cfg.stratify_by else "_"
        groups[key].append(record)
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {k: [] for k in fractions}
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda r: r["id"])
        rng.shuffle(members)
        start = 0
        for name, size in _allocate(len(members), fractions).items():
            splits[name].extend(members[start : start + size])
            start += size
    for name in splits:
        rng.shuffle(splits[name])
    return splits


def leakage_report(
    splits: dict[str, list[dict[str, Any]]], threshold: float, shingle_size: int = 5
) -> dict[str, int]:
    """Count eval/test prompts that exactly or nearly duplicate a training prompt (should be 0)."""
    train = splits.get("train", [])
    train_keys = {_dedupe_key(r) for r in train}
    lsh = MinHashLSH(threshold)
    train_shingles = []
    for i, record in enumerate(train):
        sh = shingles(prompt_text(record), shingle_size)
        train_shingles.append(sh)
        lsh.query_and_insert(i, lsh.signature(sh))
    result = {}
    for name in ("validation", "test"):
        exact = near = 0
        for record in splits.get(name, []):
            if _dedupe_key(record) in train_keys:
                exact += 1
                continue
            sh = shingles(prompt_text(record), shingle_size)
            candidates = lsh.query_and_insert(-1, lsh.signature(sh), insert=False)
            if any(jaccard(sh, train_shingles[c]) >= threshold for c in candidates):
                near += 1
        result[f"{name}_exact_overlap"] = exact
        result[f"{name}_near_overlap"] = near
    return result

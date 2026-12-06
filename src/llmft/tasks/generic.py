"""Generic free-text task for arbitrary instruction datasets (exact match, token F1, ROUGE-L)."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

from llmft.tasks.base import Task

_PUNCT = re.compile(f"[{re.escape(string.punctuation)}]")


def _tokens(text: str) -> list[str]:
    text = _PUNCT.sub(" ", text.lower())
    return [t for t in text.split() if t not in {"a", "an", "the"}]


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = _tokens(prediction), _tokens(reference)
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, reference: str) -> float:
    pred, ref = _tokens(prediction), _tokens(reference)
    if not pred or not ref:
        return float(pred == ref)
    prev = [0] * (len(ref) + 1)
    for p in pred:
        cur = [0]
        for j, r in enumerate(ref, start=1):
            cur.append(prev[j - 1] + 1 if p == r else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(pred), lcs / len(ref)
    return 2 * precision * recall / (precision + recall)


class GenericTextTask(Task):
    name = "generic_text"
    headline_metric = "rouge_l"
    system_prompt = None

    def score(self, prediction: str, reference: str) -> dict[str, Any]:
        return {
            "exact_match": _tokens(prediction) == _tokens(reference),
            "token_f1": token_f1(prediction, reference),
            "rouge_l": rouge_l(prediction, reference),
        }

    def aggregate(self, scores: list[dict[str, Any]]) -> dict[str, float]:
        n = len(scores)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            **{k: sum(float(s[k]) for s in scores) / n for k in ("exact_match", "token_f1", "rouge_l")},
        }

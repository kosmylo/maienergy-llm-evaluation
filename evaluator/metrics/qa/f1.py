from __future__ import annotations
import re
from collections import Counter
from typing import List

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def _normalize(text: str) -> List[str]:
    text = (text or "").lower().strip()
    text = _PUNCT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.split()


def token_f1(pred: str, gold: str) -> float:
    """
    Standard SQuAD-style token F1 using multiset overlap.
    """
    p_tokens = _normalize(pred)
    g_tokens = _normalize(gold)
    if len(p_tokens) == 0 and len(g_tokens) == 0:
        return 1.0
    if len(p_tokens) == 0 or len(g_tokens) == 0:
        return 0.0

    pc = Counter(p_tokens)
    gc = Counter(g_tokens)
    overlap = sum((pc & gc).values())
    if overlap == 0:
        return 0.0
    precision = overlap / max(1, sum(pc.values()))
    recall = overlap / max(1, sum(gc.values()))
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
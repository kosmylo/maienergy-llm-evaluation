from __future__ import annotations
import re

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def _normalize(text: str) -> str:
    text = (text or "").lower().strip()
    text = _PUNCT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def exact_match(pred: str, gold: str) -> bool:
    return _normalize(pred) == _normalize(gold)

from __future__ import annotations
import re
from typing import Tuple, List


def _englishish(text: str) -> bool:
    """
    Very light heuristic: require >= 70% ASCII letters/spaces/punct.
    Avoids heavy langid deps but catches obvious violations.
    """
    if not text or not text.strip():
        return True
    keep = sum(1 for ch in text if ch.isascii())
    return (keep / max(1, len(text))) >= 0.7


_CONTEXT_PATTERNS = [
    r"\bcontext\b",
    r"\bbased on (the )?context\b",
    r"\bprovided context\b",
    r"\bfrom the context\b",
]


def check_instruction_adherence(
    text: str,
    forbid_context_mentions: bool = True,
    require_english: bool = True,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    t = text or ""

    if forbid_context_mentions:
        for pat in _CONTEXT_PATTERNS:
            if re.search(pat, t, flags=re.IGNORECASE):
                reasons.append("mentions context")
                break

    if require_english and not _englishish(t):
        reasons.append("likely not English")

    ok = len(reasons) == 0
    return ok, reasons
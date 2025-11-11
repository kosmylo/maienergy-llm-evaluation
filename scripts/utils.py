import hashlib
import os
from pathlib import Path
from datetime import datetime, timezone


def ensure_dir(p: str | os.PathLike):
    Path(p).mkdir(parents=True, exist_ok=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()
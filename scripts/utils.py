import hashlib
import os
from pathlib import Path
from datetime import datetime, timezone
import logging


def ensure_dir(p: str | os.PathLike):
    Path(p).mkdir(parents=True, exist_ok=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def setup_logging(log_file: str = "logs/eval.log", level: int = logging.INFO) -> logging.Logger:
    """
    Configure root logger to log to both file (logs/eval.log) and console.
    Safe to call multiple times (handlers de-duplicated).
    """
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    log_path = Path(log_file).with_name(f"eval_{timestamp}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("eval")
    logger.setLevel(level)
    logger.propagate = False  # avoid duplicate logs if root has handlers

    # De-duplicate handlers if re-called
    existing = {(type(h), getattr(h, "baseFilename", None)) for h in logger.handlers}

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    file_sig = (logging.FileHandler, str(log_path.resolve()))
    if file_sig not in existing:
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        fh.setLevel(level)
        logger.addHandler(fh)

    console_sig = (logging.StreamHandler, None)
    if console_sig not in existing:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        ch.setLevel(level)
        logger.addHandler(ch)

    logger.info("Logger initialized. Writing to %s", log_path)
    return logger
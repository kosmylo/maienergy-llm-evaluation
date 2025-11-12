"""
Load run files from results/runs/, compute per-sample & per-model metrics,
and write to results/metrics/.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import logging
from datetime import datetime

import pandas as pd

from evaluator.reporting.aggregate import aggregate_per_model
from evaluator.metrics.qa.f1 import token_f1
from evaluator.metrics.qa.exact_match import exact_match
from evaluator.metrics.qa.rouge_l import rouge_l_fscore
from evaluator.metrics.domain.topic_coherence import topic_coherence_cv
from evaluator.metrics.formatting.instruction_adherence import (
    check_instruction_adherence,
)
from scripts.utils import setup_logging


SUPPORTED_EXT = (".parquet", ".jsonl")


def load_runs(path: Path) -> pd.DataFrame:
    logger = logging.getLogger("eval")
    logger.info("Loading runs from %s", path)
    if path.is_file():
        df = load_one(path)
        logger.info("Loaded single run file: %s | rows=%d", path, len(df))
        return df
    elif path.is_dir():
        frames = []
        for p in sorted(path.glob("*")):
            if p.suffix.lower() in SUPPORTED_EXT:
                try:
                    frames.append(load_one(p))
                    logger.info("Loaded: %s | rows=%d", p, len(frames[-1]))
                except Exception as e:
                    logger.error("Failed to load %s | error=%s", p, e, exc_info=True)
        if not frames:
            raise SystemExit(f"No run files found under {path}")
        return pd.concat(frames, ignore_index=True)
    else:
        raise SystemExit(f"Path not found: {path}")


def load_one(p: Path) -> pd.DataFrame:
    logger = logging.getLogger("eval")
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    elif p.suffix.lower() == ".jsonl":
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        df = pd.DataFrame(rows)
    else:
        raise ValueError(f"Unsupported file type: {p}")
    if "model" not in df.columns:
        logger.error("Column 'model' missing in %s | available=%s", p, list(df.columns))
        raise ValueError(f"'model' column missing in {p}")
    return df


def compute_per_sample(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # Safety: ensure text columns are strings
    for col in ["response", "reference_answer", "question"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    for i, r in df.iterrows():
        pred = r.get("response", "")
        ref = r.get("reference_answer", "")
        model = r.get("model", "unknown")

        f1 = token_f1(pred, ref)
        em = exact_match(pred, ref)
        rouge = rouge_l_fscore(pred, ref)

        # Instruction adherence checks (boolean pass/fail + reasons)
        ok, reasons = check_instruction_adherence(
            text=pred,
            forbid_context_mentions=True,
            require_english=True,
        )

        rows.append(
            {
                "model": model,
                "sample_id": r.get("sample_id", i),
                "f1": f1,
                "exact_match": 1.0 if em else 0.0,
                "rouge_l_f": rouge,
                "adherence_ok": 1.0 if ok else 0.0,
                "adherence_reasons": "; ".join(reasons),
                # copy some provenance
                "latency_ms": r.get("latency_ms"),
                "question": r.get("question", ""),
                "reference_answer": ref,
                "response": pred,
                "run_tag": r.get("run_tag"),
                "run_started": r.get("run_started"),
                "timestamp": r.get("timestamp"),
                "prompt_hash": r.get("prompt_hash"),
            }
        )
    return pd.DataFrame(rows)


def compute_topic_coherence(per_sample: pd.DataFrame) -> Dict[str, float]:
    """
    Compute topic coherence per model on the set of responses.
    Returns {model: coherence_c_v or None}
    """
    scores: Dict[str, float] = {}
    for model, g in per_sample.groupby("model"):
        responses = [str(x) for x in g["response"].fillna("").tolist()]
        if len([t for t in responses if t.strip()]) < 5:
            scores[model] = None
            continue
        cv = topic_coherence_cv(responses, num_topics=5, random_state=0)
        scores[model] = cv
    return scores


def main():
    logger = setup_logging()

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    parser = argparse.ArgumentParser(description="Compute QA metrics for run files.")
    parser.add_argument(
        "--runs",
        default="results/runs",
        help="Path to a run file (.parquet/.jsonl) or a directory of runs",
    )
    parser.add_argument(
        "--out",
        default="results/metrics",
        help="Directory to write metric CSVs",
    )
    args = parser.parse_args()

    runs_path = Path(args.runs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Computing metrics | runs=%s | out=%s", runs_path, out_dir)

    df = load_runs(runs_path)

    logger.info("Total loaded rows: %d", len(df))

    per_sample = compute_per_sample(df)

    logger.info("Per-sample computed | rows=%d", len(per_sample))

    per_sample_out = out_dir / f"per_sample_metrics_{timestamp}.csv"
    per_sample.to_csv(per_sample_out, index=False)
    logger.info("Saved per-sample metrics → %s", per_sample_out)

    # Aggregate classic metrics
    per_model = aggregate_per_model(per_sample)

    logger.info("Per-model aggregated | models=%d", len(per_model))

    # Topic coherence (added as a column)
    tc = compute_topic_coherence(per_sample)
    
    logger.info("Topic coherence computed for %d models", len([k for k,v in tc.items() if v is not None]))

    per_model["topic_coherence_c_v"] = per_model["model"].map(tc)

    per_model_out = out_dir / f"per_model_metrics_{timestamp}.csv"
    per_model.to_csv(per_model_out, index=False)
    logger.info("Saved per-model metrics → %s", per_model_out)

    # (Optional) Update "latest" symlink for convenience
    latest_link = out_dir / "latest_per_model_metrics.csv"
    try:
        if latest_link.exists() or latest_link.is_symlink():
            latest_link.unlink()
        latest_link.symlink_to(per_model_out.name)
        logger.info("Updated symlink → %s -> %s", latest_link, per_model_out.name)
    except Exception as e:
        logger.warning("Could not update latest symlink: %s", e)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.getLogger("eval").exception("Unhandled error in compute_metrics.py: %s", e)
        raise SystemExit(1)
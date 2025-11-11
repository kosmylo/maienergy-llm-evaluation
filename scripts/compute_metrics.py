"""
Load run files from results/runs/, compute per-sample & per-model metrics,
and write to results/metrics/.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from evaluator.reporting.aggregate import aggregate_per_model
from evaluator.metrics.qa.f1 import token_f1
from evaluator.metrics.qa.exact_match import exact_match
from evaluator.metrics.qa.rouge_l import rouge_l_fscore
from evaluator.metrics.domain.topic_coherence import topic_coherence_cv
from evaluator.metrics.formatting.instruction_adherence import (
    check_instruction_adherence,
)


SUPPORTED_EXT = (".parquet", ".jsonl")


def load_runs(path: Path) -> pd.DataFrame:
    if path.is_file():
        return load_one(path)
    elif path.is_dir():
        frames = []
        for p in sorted(path.glob("*")):
            if p.suffix.lower() in SUPPORTED_EXT:
                frames.append(load_one(p))
        if not frames:
            raise SystemExit(f"No run files found under {path}")
        return pd.concat(frames, ignore_index=True)
    else:
        raise SystemExit(f"Path not found: {path}")


def load_one(p: Path) -> pd.DataFrame:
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

    df = load_runs(runs_path)

    per_sample = compute_per_sample(df)
    per_sample_out = out_dir / "per_sample_metrics.csv"
    per_sample.to_csv(per_sample_out, index=False)
    print(f"Saved per-sample metrics → {per_sample_out}")

    # Aggregate classic metrics
    per_model = aggregate_per_model(per_sample)
    # Topic coherence (added as a column)
    tc = compute_topic_coherence(per_sample)
    per_model["topic_coherence_c_v"] = per_model["model"].map(tc)

    per_model_out = out_dir / "per_model_metrics.csv"
    per_model.to_csv(per_model_out, index=False)
    print(f"Saved per-model metrics → {per_model_out}")


if __name__ == "__main__":
    main()
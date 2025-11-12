import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
import logging

import pandas as pd
import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from evaluator.io import read_jsonl
from evaluator.inference.ollama_client import OllamaClient
from scripts.utils import ensure_dir, now_iso, stable_hash, setup_logging


def build_prompt(sample: dict, prompt_cfg: dict) -> str:
    """
    Build the prompt for a sample based on config.
    Supports three modes:
      - question_only: uses the 'question' field only
      - with_context: requires 'context' field in the dataset
      - custom_template: uses prompt_cfg['template'] with {question}/{context}
    """
    mode = (prompt_cfg.get("mode") or "question_only").lower()
    template = prompt_cfg.get("template")

    question = (sample.get("question") or "").strip()
    context = (sample.get("context") or "").strip()

    if mode == "question_only":
        if not template:
            template = "Question: {question}\nAnswer:"
        return template.format(question=question, context=context)

    if mode == "with_context":
        if not context:
            context = ""
        if not template:
            template = (
                "Context:\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer only based on the provided context."
            )
        return template.format(question=question, context=context)

    if mode == "custom_template":
        if not template:
            raise ValueError("custom_template mode requires a 'template' in config.")
        return template.format(question=question, context=context)

    raise ValueError(f"Unknown prompt mode: {mode}")


def main():
    logger = setup_logging()
    logger.info("Run initiated — all logs will be written to timestamped log file under logs/")
    
    load_dotenv()

    parser = argparse.ArgumentParser(description="Batch QA inference via Ollama.")
    parser.add_argument("--config", required=True, help="Path to qa_eval.yaml")
    parser.add_argument("--models", required=True, help="Path to models.yaml")
    parser.add_argument("--out", default=None, help="Optional override for output dir")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Optional hard cap for number of samples")
    parser.add_argument("--only-models",
                        help="Comma-separated model names to include "
                        "(e.g. 'mistral-nemo:12b,my-finetuned-mistral:latest')"
    )
    args = parser.parse_args()

    # Load configs
    with open(args.config, "r", encoding="utf-8") as f:
        qa_cfg = yaml.safe_load(f)
    with open(args.models, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    
    logger.info("Loaded configs | qa=%s | models=%s", args.config, args.models)

    dataset_path = qa_cfg["dataset_path"]
    prompt_cfg = qa_cfg.get("prompt", {}) or {}
    normalize_input = qa_cfg.get("normalize_input", {}) or {}
    infer_cfg = qa_cfg.get("inference", {}) or {}
    output_cfg = qa_cfg.get("output", {}) or {}
    metadata_cfg = qa_cfg.get("metadata", {}) or {}

    out_dir = Path(args.out or output_cfg.get("out_dir", "results/runs"))
    ensure_dir(out_dir)

    # Read dataset
    records = read_jsonl(dataset_path)
    if args.max_samples is not None:
        records = records[: args.max_samples]
    elif infer_cfg.get("max_samples") is not None:
        records = records[: int(infer_cfg["max_samples"])]
    
    logger.info("Dataset loaded from %s | samples=%d", dataset_path, len(records))

    if normalize_input.get("strip_whitespace", True):
        for r in records:
            if "question" in r and isinstance(r["question"], str):
                r["question"] = r["question"].strip()
            if "answer" in r and isinstance(r["answer"], str):
                r["answer"] = r["answer"].strip()

    # Prepare Ollama client
    base_url = model_cfg["ollama"]["base_url"]
    default_opts = model_cfg["ollama"].get("default_options", {}) or {}
    client = OllamaClient(base_url=base_url, default_options=default_opts)
    
    logger.info("Ollama base_url=%s | default_options=%s", base_url, default_opts)

    # Load models
    models = [m for m in model_cfg["models"] if m.get("provider") == "ollama"]

    logger.info("Total models in config: %d", len(model_cfg.get("models", [])))
    logger.info("Evaluating Ollama models: %s", [m["name"] for m in models])

    # Filter if user passed --only-models
    if args.only_models:
        allowed = {m.strip() for m in args.only_models.split(",")}
        models = [m for m in models if m["name"] in allowed]
        if not models:
            raise SystemExit(
                f"No matching models found for {allowed}. "
                f"Available models: {[m['name'] for m in model_cfg['models']]}"
            )
        logger.info("→ Filtering to %d models: %s", len(models), [m['name'] for m in models])

    batch_size = int(infer_cfg.get("batch_size", 8))
    timeout_s = int(infer_cfg.get("timeout_s", 60))
    run_tag = output_cfg.get("run_tag", "qa")
    formats = output_cfg.get("formats", ["parquet"])

    run_started = now_iso()
    rows = []
    total = len(records) * len(models)

    pbar = tqdm(total=total, desc="Generating", unit="gen")

    logger.info("Run tag=%s | batch_size=%s | timeout_s=%s | out_dir=%s", run_tag, batch_size, timeout_s, str(out_dir))

    for model_entry in models:
        model_name = model_entry["name"]
        options_override = model_entry.get("options", {}) or {}

        logger.info("Starting model: %s | options=%s", model_name, options_override)

        for idx, sample in enumerate(records):
            prompt = build_prompt(sample, prompt_cfg)
            prompt_digest = stable_hash(prompt)

            started_ts = time.time()
            try:
                resp_text, raw_response = client.generate(
                    model=model_name,
                    prompt=prompt,
                    timeout_s=timeout_s,
                    options_override=options_override,
                )
                error = None
            except Exception as e:
                resp_text, raw_response = "", {}
                error = str(e)
                logger.error("Generation failed | model=%s | sample_id=%s | error=%s", model_name, idx, error, exc_info=True)

            latency_ms = int((time.time() - started_ts) * 1000)

            rows.append({
                "sample_id": idx,
                "question": sample.get("question"),
                "reference_answer": sample.get("answer"),
                "context": sample.get("context"),
                "response": resp_text,
                "model": model_name,
                "latency_ms": latency_ms,
                "error": error,
                "prompt": prompt,
                "prompt_hash": prompt_digest,
                "cfg_name": Path(args.config).name,
                "run_tag": run_tag,
                "run_started": run_started,
                "timestamp": now_iso(),
                **{f"meta_{k}": v for k, v in metadata_cfg.items()},
                "raw_response_json": json.dumps(raw_response, ensure_ascii=False),
            })
            pbar.update(1)

    pbar.close()

    df = pd.DataFrame(rows)

    # Build filename
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    model_names = "-".join([m["name"].split(":")[0].replace("/", "_") for m in models])
    fname_base = f"{ts}_{run_tag}_{model_names}"

    logger.info("Writing outputs | rows=%d | formats=%s | base=%s", len(df), formats, fname_base)

    ensure_dir(out_dir)

    if "parquet" in formats:
        out_path = out_dir / f"{fname_base}.parquet"
        df.to_parquet(out_path, index=False)
        logger.info("Saved → %s", out_path)

    if "jsonl" in formats:
        out_path_jsonl = out_dir / f"{fname_base}.jsonl"
        with out_path_jsonl.open("w", encoding="utf-8") as f:
            for _, row in df.iterrows():
                f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
        logger.info("Saved → %s", out_path_jsonl)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # global catch to ensure errors land in logs/eval.log
        logging.getLogger("eval").exception("Unhandled error in run_qa.py: %s", e)
        raise SystemExit(1)
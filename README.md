# 🧠 LLM Evaluation Framework

This repository provides a lightweight, reproducible evaluation framework for comparing large language models (LLMs) using a question–answer dataset and standardized text generation metrics.

It integrates with Ollama API and supports both QA and RAG evaluation pipelines.

---

## 📦 Repository structure

```plaintext
llm-eval/
├─ configs/
│  ├─ models.yaml               # All available model definitions (Ollama)
│  └─ qa_eval.yaml              # Configuration for QA evaluation
├─ data/
│  ├─ raw/axolotl_deduplicated_synthetic_qa.jsonl   # QA dataset
│  └─ cache/                   # Cached generations
├─ docker/
│  └─ Dockerfile                 
├─ evaluator/
│  ├─ inference/ollama_client.py  # Wrapper for Ollama API
│  ├─ metrics/                  # Metric implementations
│  ├─ reporting/aggregate.py    # Aggregation + CI computation
│  └─ io.py                     # Dataset loading
├─ scripts/
│  ├─ run_qa.py                 # Batch inference for QA
│  ├─ compute_metrics.py        # Metric computation pipeline
│  └─ utils.py                  # Shared helpers
├─ results/
│  ├─ runs/                     # Raw generation outputs
│  └─ metrics/                  # Computed metric tables
├─ logs/                        # Timestamped run logs (eval_YYYYMMDDTHHMMSS.log)
└─ README.md
```

---

## ⚙️ Installation

1. Create environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. (Optional) Install NLTK data for topic coherence

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

---

## 🧰 Configuration

`configs/models.yaml`

Defines all available models and their Ollama endpoints.

```bash
ollama:
  base_url: "http://ollama-server.ai.ubi/"
  default_options:
    temperature: 0.0

models:
  - name: "mistral-nemo:12b"
    provider: "ollama"
  - name: "command-r:35b"
    provider: "ollama"
  - name: "my-finetuned-mistral:latest"
    provider: "ollama"
  - name: "my-finetuned-command:latest"
    provider: "ollama"
```

`configs/qa_eval.yaml`

Specifies the dataset and prompt structure for the QA evaluation.

```bash
dataset_path: "data/raw/axolotl_deduplicated_synthetic_qa.jsonl"

prompt:
  mode: "question_only"   # or "with_context"
  template: "Question: {question}\nAnswer:"

inference:
  batch_size: 8
  timeout_s: 60

output:
  run_tag: "qa_synthetic"
  out_dir: "results/runs"
  formats: ["parquet"]
```

---

## 🧪 Running QA Evaluation

1️⃣ Run batch inference

Run all models defined in `configs/models.yaml` on the QA dataset:

```bash
python -m scripts.run_qa \
  --config configs/qa_eval.yaml \
  --models configs/models.yaml
```

2️⃣ Run specific models only

Use the --only-models argument to select a subset of models dynamically:

```bash
python -m scripts.run_qa \
  --config configs/qa_eval.yaml \
  --models configs/models.yaml \
  --only-models "mistral-nemo:12b,my-finetuned-mistral:latest"
```

3️⃣ Limit the number of samples (for quick testing)

```bash
python -m scripts.run_qa \
  --config configs/qa_eval.yaml \
  --models configs/models.yaml \
  --max-samples 50
```

---

## 📊 Computing Metrics

Once all generations are saved in `results/runs/`, compute standard metrics:

```bash
python -m scripts.compute_metrics \
  --runs results/runs \
  --out results/metrics
```

✨ Output files

| File                                                              | Description                                                     |
| ----------------------------------------------------------------- | --------------------------------------------------------------- |
| `results/metrics/per_sample_metrics_<timestamp>.csv`              | Per-question metrics (F1, EM, ROUGE-L, adherence flags)        |
| `results/metrics/per_model_metrics_<timestamp>.csv`               | Aggregated per-model means + 95% CI + latency + topic coherence |
| `results/metrics/latest_per_model_metrics.csv` *(symlink, optional)* | Points to the most recent per-model metrics file               |

---

## 📈 Metrics implemented

| Category                  | Metric                | Description                                                |
| ------------------------- | --------------------- | ---------------------------------------------------------- |
| **QA accuracy**           | F1                    | Token-level overlap between predicted and reference answer |
|                           | Exact Match           | Normalized text equality                                   |
|                           | ROUGE-L               | Longest common subsequence F-score                         |
| **Domain**                | Topic Coherence (c_v) | Measures semantic consistency of generated answers         |
| **Instruction adherence** | Context mention check | Penalizes if model references “the context”                |
|                           | Englishness check     | Flags non-English or gibberish outputs                     |
| **Performance**           | Latency (ms)          | Time per generation sample                                 |

---

## 📚 Dataset format

`axolotl_deduplicated_synthetic_qa.jsonl`

```json
{"question":"Which option is better for heating water at home in Luxembourg: a solar panel or a solar collector?","answer":"A solar collector is generally better for heating water because it is specifically designed for that purpose and is more efficient at capturing thermal energy."}
{"question":"What renewable energy sources are significant for Portugal's power consumption?","answer":"Wind energy and solar power are significant contributors to Portugal's electricity supply, with renewables making up about 60% of total production in recent years."}
```

Each record requires:

- "question" — input prompt

- "answer" — ground-truth answer

---

## 🐳 Running in Docker (VM setup)

You can run the entire evaluation framework inside a container.

### ⚙️ 1️⃣ Build the image

From the project root (where your docker/Dockerfile is located):

```bash
docker build -t llm-eval -f docker/Dockerfile .
```

This image:

- Installs all dependencies (requirements.txt)

- Downloads NLTK data (for topic coherence)

- Copies the full project into /app

### 🧪 2️⃣ Run evaluation inside the container

Mount your folders so outputs persist locally.

**Run all models**

```bash
docker run -d --rm \
  --name llm-eval-job \
  -v "$PWD/data:/app/data" \
  -v "$PWD/results:/app/results" \
  -v "$PWD/configs:/app/configs" \
  llm-eval \
  bash -lc "python -m scripts.run_qa --config configs/qa_eval.yaml --models configs/models.yaml && \
            python -m scripts.compute_metrics --runs results/runs --out results/metrics"
```

**Run specific models only**

```bash
docker run -d --rm \
  --name llm-eval-job \
  -v "$PWD/data:/app/data" \
  -v "$PWD/results:/app/results" \
  -v "$PWD/configs:/app/configs" \
  llm-eval \
  bash -lc "python -m scripts.run_qa --config configs/qa_eval.yaml --models configs/models.yaml \
            --only-models 'mistral-nemo:12b,my-finetuned-mistral:latest' && \
            python -m scripts.compute_metrics --runs results/runs --out results/metrics"
```

**Run a quick test**

```bash
docker run -d --rm \
  --name llm-eval-job \
  -v "$PWD/data:/app/data" \
  -v "$PWD/results:/app/results" \
  -v "$PWD/configs:/app/configs" \
  llm-eval \
  bash -lc "python -m scripts.run_qa --config configs/qa_eval.yaml --models configs/models.yaml --max-samples 50 && \
            python -m scripts.compute_metrics --runs results/runs --out results/metrics"
```

Follow logs live:

```bash
docker logs -f llm-eval-job
```

One-time snapshot of logs:

```bash
docker logs llm-eval-job
```

Check if it’s still running:

```bash
docker ps
```

Stop it manually:

```bash
docker stop llm-eval-job
```

### 📂 3️⃣ Check outputs after completion

All results will appear in your local folders:

```plaintext
results/
  runs/
    20251111T120000Z_qa_synthetic_mistral-nemo-my-finetuned-mistral.parquet
  metrics/
    per_sample_metrics_20251111T120945Z.csv
    per_model_metrics_20251111T120945Z.csv
    latest_per_model_metrics.csv -> per_model_metrics_20251111T120945Z.csv

logs/
  eval_20251111T120900.log
```

You can open the CSV files to inspect:

- Per-sample results (question, reference, prediction, F1, EM)

- Per-model summaries (mean F1, EM, ROUGE-L, latency, topic coherence)

The detailed run log is in `logs/eval_<timestamp>.log`.
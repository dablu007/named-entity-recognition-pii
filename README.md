# NER-PII — Named Entity Recognition API

A production-grade Named Entity Recognition (NER) system built with:

- **CRF model** (Conditional Random Field) via `sklearn-crfsuite`
- **FastAPI** REST API with batch prediction support
- **MLflow** for experiment tracking and model comparison
- **Docker** for containerised deployment
- **Acceptance tests** that call real HTTP endpoints

Supports three data sources out of the box:

| Source | What it is | When to use |
|---|---|---|
| `csv` | Custom CSV with `sentence_id, word, ner_tag` columns | Your own domain data |
| `parquet` | Same schema, Apache Parquet format | Large datasets (10k+ sentences) |
| `conll2003` | CoNLL-2003 benchmark from HuggingFace Hub | Standard baseline |

---

## Project structure

```
ner-pii/
├── data/
│   ├── loader.py              # loads CSV / Parquet / CoNLL-2003
│   └── sample_ner_data.csv    # 50-sentence toy corpus (PER, ORG, LOC)
├── training/
│   ├── features.py            # converts tokens → CRF feature dicts
│   ├── evaluate.py            # span-level seqeval metrics
│   └── train.py               # main training script (CLI + MLflow)
├── serving/
│   ├── schemas.py             # Pydantic request/response models
│   └── app.py                 # FastAPI application factory
├── tests/
│   └── acceptance/
│       ├── conftest.py        # session-scoped fixtures (trains once)
│       └── test_api.py        # 28 acceptance tests
├── models/                    # trained .joblib artifacts land here
├── mlruns/                    # MLflow run data (local file store)
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── requirements.txt
```

---

## Quick start (local)

### 1. Setup

```bash
cd /Users/dablu/Documents/poc-projects/python/ner-pii

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Train

```bash
PYTHONPATH=. python -m training.train \
    --data-source csv \
    --data-path data/sample_ner_data.csv \
    --output models/crf_model.joblib
```

### 3. Serve

```bash
MODEL_PATH=models/crf_model.joblib \
PYTHONPATH=. uvicorn serving.app:create_app --factory --host 127.0.0.1 --port 8000
```

### 4. Call the API

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Barack Obama visited London yesterday."}' | python3 -m json.tool

# Batch prediction
curl -s -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Google announced a product in San Francisco.", "Elon Musk leads Tesla."]}' | python3 -m json.tool
```

### 5. Run acceptance tests

```bash
PYTHONPATH=. pytest tests/acceptance/ -v
```

---

## Training on different datasets

This section explains how to train on multiple datasets, compare them, and pick the best model.

### Concept: one experiment per dataset

Each training run logs to MLflow under an **experiment name**.  
The pattern to follow:

```
one dataset = one MLflow experiment name = one saved model artifact
```

You train, compare metrics in the MLflow UI, and promote the best model to production.

---

### Dataset 1 — built-in sample (quick smoke test)

```bash
PYTHONPATH=. python -m training.train \
    --data-source csv \
    --data-path data/sample_ner_data.csv \
    --experiment ner-sample \
    --output models/crf_sample.joblib
```

50 sentences. Trains in under 1 second. Good for verifying the pipeline runs.

---

### Dataset 2 — your own CSV file

Your CSV must have exactly these three columns:

```
sentence_id,word,ner_tag
0,Barack,B-PER
0,Obama,I-PER
0,visited,O
0,London,B-LOC
0,yesterday,O
0,.,O
1,Google,B-ORG
1,announced,O
...
```

- `sentence_id` — integer; all tokens of the same sentence share the same ID
- `word` — the raw token (no lowercasing; the model handles that internally)
- `ner_tag` — BIO2 tag: `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `O`

```bash
PYTHONPATH=. python -m training.train \
    --data-source csv \
    --data-path /path/to/your/data.csv \
    --experiment ner-mydomain \
    --output models/crf_mydomain.joblib
```

**Converting your data to this format** — if you have raw annotated text, here is a minimal converter:

```python
# scripts/convert_to_csv.py
import pandas as pd

# Your annotated sentences — list of lists of (word, tag) tuples
sentences = [
    [("John", "B-PER"), ("Smith", "I-PER"), ("works", "O"), ("at", "O"), ("Acme", "B-ORG")],
    [("Paris", "B-LOC"), ("is", "O"), ("beautiful", "O")],
]

rows = []
for sid, sentence in enumerate(sentences):
    for word, tag in sentence:
        rows.append({"sentence_id": sid, "word": word, "ner_tag": tag})

pd.DataFrame(rows).to_csv("data/my_data.csv", index=False)
```

---

### Dataset 3 — Parquet (for large corpora)

Parquet uses the same schema as CSV but is ~10x faster to load and ~5x smaller on disk.
Use it when your dataset exceeds ~50k sentences.

```bash
# Convert an existing CSV to Parquet (one-time)
python3 -c "import pandas as pd; pd.read_csv('data/big_data.csv').to_parquet('data/big_data.parquet', index=False)"

# Train from Parquet
PYTHONPATH=. python -m training.train \
    --data-source parquet \
    --data-path data/big_data.parquet \
    --experiment ner-bigcorpus \
    --output models/crf_bigcorpus.joblib
```

---

### Dataset 4 — CoNLL-2003 (industry benchmark)

CoNLL-2003 is the standard NER benchmark (~14k sentences, Reuters news articles).
This gives you a baseline to compare your custom data against.

```bash
PYTHONPATH=. python -m training.train \
    --data-source conll2003 \
    --experiment ner-conll2003 \
    --output models/crf_conll2003.joblib
```

First run downloads ~4 MB from HuggingFace Hub and caches it.  
Subsequent runs load from `~/.cache/huggingface/datasets/`.

Expected result on CoNLL-2003 test set: **~85% entity F1** with default hyperparameters.

---

### Tuning hyperparameters per dataset

The two most important CRF hyperparameters are:

| Parameter | What it does | When to increase | When to decrease |
|---|---|---|---|
| `--c1` | L1 regularisation (feature sparsity) | Too many irrelevant features | Model is under-fitting |
| `--c2` | L2 regularisation (weight magnitude) | Model is over-fitting | Model is under-fitting |

Run a sweep across values:

```bash
for C1 in 0.01 0.05 0.1 0.2; do
  for C2 in 0.01 0.05 0.1; do
    PYTHONPATH=. python -m training.train \
      --data-source csv \
      --data-path data/sample_ner_data.csv \
      --c1 $C1 --c2 $C2 \
      --experiment ner-hyperparam-sweep \
      --output "models/crf_c1${C1}_c2${C2}.joblib"
  done
done
```

All runs land in the `ner-hyperparam-sweep` experiment in MLflow.  
Open the UI to compare them side by side (see below).

---

## Comparing experiments with MLflow

### Start the MLflow UI

```bash
mlflow ui --port 5000 --backend-store-uri mlruns
# Open: http://localhost:5000
```

### What to look at

1. **Experiments list** — one row per experiment name (one per dataset / sweep)
2. **Runs table** — each `python -m training.train` call creates one run
3. **Metrics columns** — `test_f1`, `test_precision`, `test_recall` — sortable
4. **Compare runs** — check the boxes next to runs → click "Compare" → parallel coordinates chart

### Typical workflow

```
train on dataset A → F1 = 0.78
train on dataset B → F1 = 0.85   ← winner
tune B with different c1/c2 → F1 = 0.88  ← new winner

Copy winning model path → point MODEL_PATH at it → redeploy API
```

---

## Serving a specific trained model

After training, point the API at any saved `.joblib` file:

```bash
# Use the CoNLL-trained model
MODEL_PATH=models/crf_conll2003.joblib \
PYTHONPATH=. uvicorn serving.app:create_app --factory --host 127.0.0.1 --port 8000

# Confirm which model is loaded
curl http://localhost:8000/model/info
```

The `/model/info` endpoint returns the metadata baked into the artifact at training time — experiment name, c1/c2 values, F1 score, MLflow run ID.

---

## How to add a completely new entity type

Example: adding `PRODUCT` (e.g. "iPhone", "Model 3") to the schema.

**Step 1** — annotate training data with the new tag:

```
0,Apple,B-ORG
0,launched,O
0,iPhone,B-PRODUCT   ← new tag
0,15,I-PRODUCT       ← new tag
0,.,O
```

**Step 2** — no code changes needed.  
`infer_feature_groups` and the CRF both discover tags from the training data automatically.

**Step 3** — retrain:

```bash
PYTHONPATH=. python -m training.train \
    --data-source csv \
    --data-path data/my_data_with_products.csv \
    --experiment ner-with-products \
    --output models/crf_products.joblib
```

**Step 4** — verify the new entity type is present:

```bash
curl http://localhost:8000/model/info | python3 -m json.tool
# "entity_types": ["LOC", "ORG", "PER", "PRODUCT"]  ← new type appears
```

---

## Docker

### Build

```bash
docker build -t ner-pii .
```

### Train inside Docker

```bash
docker compose up train
# Model saved to ./models/crf_model.joblib on the host
```

### Run the full stack

```bash
cp .env.example .env
docker compose up api mlflow
```

- API: http://localhost:8000
- MLflow UI: http://localhost:5000
- API docs (Swagger): http://localhost:8000/docs

---

## Acceptance tests

The test suite trains a model once (session scope), creates a FastAPI TestClient, and runs 28 assertions:

```bash
PYTHONPATH=. pytest tests/acceptance/ -v
```

| Test class | What it covers |
|---|---|
| `TestHealth` | `/health` returns 200 with `{"status": "ok"}` |
| `TestModelInfo` | `/model/info` has all required fields, correct algorithm, PER/ORG/LOC types |
| `TestPredictSingle` | PER/ORG/LOC detection on known training tokens; character offset correctness; validation errors (empty string → 422) |
| `TestPredictBatch` | Response length matches input; entities detected per text; offsets correct; empty list → 422 |

---

## BIO tagging reference

```
B-PER  = Beginning of a Person entity        (e.g. "Barack")
I-PER  = Inside / continuation of PER span   (e.g. "Obama")
B-ORG  = Beginning of an Organisation        (e.g. "Google")
I-ORG  = Continuation of ORG span            (e.g. "Maps" in "Google Maps")
B-LOC  = Beginning of a Location             (e.g. "San")
I-LOC  = Continuation of LOC span            (e.g. "Francisco")
O      = Not an entity                        (e.g. "visited", "the", ".")
```

Rules:
- Every entity span **must start with B-**, never I-.
- I- tags **must follow a B- or I- of the same type**.
- A new B- tag on an adjacent token starts a **new entity**, not a continuation.

---

## Glossary

| Term | Meaning |
|---|---|
| **NER** | Named Entity Recognition — identifying spans of text that refer to real-world entities |
| **CRF** | Conditional Random Field — sequence labelling model that scores entire tag sequences jointly |
| **seqeval** | Python library for span-level NER evaluation (standard in NLP papers) |
| **BIO / IOB2** | Tagging scheme: Begin, Inside, Outside |
| **Entity F1** | Harmonic mean of precision and recall at the span level (an entity is correct only if all its tokens are correct) |
| **MLflow run** | One training execution; stores params, metrics, and artifacts |
| **MLflow experiment** | A named group of runs (e.g. all runs on the same dataset) |

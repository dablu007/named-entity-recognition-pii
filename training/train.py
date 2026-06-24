"""
training/train.py
=================
Main training script for the CRF-based NER model.

What this script does
---------------------
1. Loads training data (CSV / Parquet / CoNLL-2003) via data/loader.py
2. Converts sentences to CRF feature matrices via training/features.py
3. Trains a CRF model (sklearn-crfsuite) with configurable hyperparameters
4. Evaluates on the held-out test set using span-level F1 (seqeval)
5. Logs all parameters, metrics, and the trained model artifact to MLflow
6. Serializes the trained model + metadata to disk with joblib

Why CRF for NER?
----------------
A Conditional Random Field is a probabilistic graphical model that labels
sequences.  Unlike a per-token classifier (e.g. logistic regression per
token), the CRF models *dependencies* between adjacent labels — e.g. it
learns that I-PER must follow B-PER, never O.

For a production NER task with CPU-only inference (no GPU), a CRF with
good features achieves ~85% entity F1 on CoNLL-2003 and infers in
microseconds per token — far faster than any transformer.

MLflow integration
------------------
Every training run logs to:
    MLFLOW_TRACKING_URI  (default: ./mlruns)

You can browse runs with:
    mlflow ui --port 5000

Usage
-----
    python -m training.train --data-source csv --data-path data/sample_ner_data.csv
    python -m training.train --data-source conll2003
    python -m training.train --data-source parquet --data-path data/ner.parquet \\
        --algorithm lbfgs --c1 0.05 --c2 0.01 --output models/crf_v2.joblib
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import sklearn_crfsuite

# Project-local modules — run from the repo root (or set PYTHONPATH)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import load_data
from training.features import corpus_to_XY
from training.evaluate import evaluate


# ---------------------------------------------------------------------------
# CRF hyperparameter defaults
# ---------------------------------------------------------------------------

#  Algorithm: "lbfgs" (L-BFGS, gradient-based — the standard choice for CRFs)
#  Other options: "l2sgd", "ap", "pa", "arow"
#  We use L-BFGS because it converges faster than SGD and handles L1/L2
#  regularisation via the c1/c2 parameters natively.
DEFAULT_ALGORITHM = "lbfgs"

#  c1: L1 regularisation coefficient (Lasso).
#  Pushes feature weights toward zero — encourages sparse models that
#  rely only on the most informative features.
#  Higher c1 → more aggressive feature pruning → simpler model, lower recall.
DEFAULT_C1 = 0.1

#  c2: L2 regularisation coefficient (Ridge).
#  Penalises very large weights — prevents overfitting on rare features.
#  Lower c2 → model can fit the training data more closely.
DEFAULT_C2 = 0.1

#  max_iterations: hard stop on training iterations.
#  L-BFGS usually converges in ~100 iterations.  200 is a safe upper bound.
DEFAULT_MAX_ITER = 200


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train a CRF NER model and log results to MLflow."
    )
    p.add_argument(
        "--data-source",
        choices=["csv", "parquet", "conll2003"],
        default="csv",
        help="Where to load training data from.",
    )
    p.add_argument(
        "--data-path",
        default=None,
        help="Path to CSV or Parquet file. Ignored for --data-source conll2003.",
    )
    p.add_argument("--algorithm", default=DEFAULT_ALGORITHM, help="CRF algorithm.")
    p.add_argument("--c1", type=float, default=DEFAULT_C1, help="L1 regularisation.")
    p.add_argument("--c2", type=float, default=DEFAULT_C2, help="L2 regularisation.")
    p.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITER,
        help="Maximum training iterations.",
    )
    p.add_argument(
        "--output",
        default="models/crf_model.joblib",
        help="Output path for the serialized model artifact.",
    )
    p.add_argument(
        "--experiment",
        default="ner-crf",
        help="MLflow experiment name.",
    )
    p.add_argument(
        "--mlflow-uri",
        default=None,
        help="MLflow tracking URI. Defaults to MLFLOW_TRACKING_URI env var or ./mlruns.",
    )
    return p


# ---------------------------------------------------------------------------
# Core training function
# ---------------------------------------------------------------------------

def train(
    data_source: str = "csv",
    data_path: str | None = None,
    algorithm: str = DEFAULT_ALGORITHM,
    c1: float = DEFAULT_C1,
    c2: float = DEFAULT_C2,
    max_iterations: int = DEFAULT_MAX_ITER,
    output: str = "models/crf_model.joblib",
    experiment: str = "ner-crf",
    mlflow_uri: str | None = None,
) -> dict:
    """
    Trains a CRF NER model, evaluates it, logs to MLflow, and saves to disk.

    Parameters
    ----------
    data_source    : "csv" | "parquet" | "conll2003"
    data_path      : path to file (CSV or Parquet). None uses the sample CSV.
    algorithm      : CRF solver ("lbfgs" recommended)
    c1             : L1 regularisation coefficient
    c2             : L2 regularisation coefficient
    max_iterations : training iteration cap
    output         : file path to save the trained model
    experiment     : MLflow experiment name
    mlflow_uri     : MLflow tracking URI

    Returns
    -------
    dict with "precision", "recall", "f1" metrics and "model_path"
    """
    # ---- 1. MLflow setup --------------------------------------------------
    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)
    elif os.environ.get("MLFLOW_TRACKING_URI"):
        pass  # already set via env var
    else:
        # Default: write to ./mlruns in the current directory
        mlflow.set_tracking_uri(str(Path("mlruns").resolve()))

    mlflow.set_experiment(experiment)

    with mlflow.start_run() as run:
        print(f"\n[Train] MLflow run ID: {run.info.run_id}")
        print(f"[Train] Experiment  : {experiment}")

        # Log all hyperparameters so every run is reproducible
        mlflow.log_params({
            "data_source":    data_source,
            "data_path":      data_path or "default sample",
            "algorithm":      algorithm,
            "c1":             c1,
            "c2":             c2,
            "max_iterations": max_iterations,
        })

        # ---- 2. Load data -------------------------------------------------
        print(f"\n[Train] Loading data (source={data_source}, path={data_path})")
        corpus = load_data(data_source=data_source, data_path=data_path)

        train_sentences = corpus["train"]
        test_sentences  = corpus["test"]

        mlflow.log_params({
            "n_train_sentences": len(train_sentences),
            "n_test_sentences":  len(test_sentences),
        })

        # ---- 3. Build feature matrices ------------------------------------
        #
        # corpus_to_XY converts each sentence from:
        #   [(word, tag), ...]
        # to:
        #   X: list of feature dicts per token
        #   y: list of BIO tag strings
        print("[Train] Extracting features...")
        X_train, y_train = corpus_to_XY(train_sentences)
        X_test,  y_test  = corpus_to_XY(test_sentences)

        n_tokens_train = sum(len(s) for s in y_train)
        n_tokens_test  = sum(len(s) for s in y_test)
        print(f"[Train] Train tokens={n_tokens_train} | Test tokens={n_tokens_test}")
        mlflow.log_params({
            "n_train_tokens": n_tokens_train,
            "n_test_tokens":  n_tokens_test,
        })

        # ---- 4. Train the CRF model ---------------------------------------
        #
        # sklearn_crfsuite.CRF wraps the C++ CRFsuite library under the hood.
        # It is a drop-in sklearn estimator: .fit(), .predict(), .score().
        #
        # all_possible_transitions=True:
        #   Allows the CRF to learn weights for tag-to-tag transitions even if
        #   that transition never appeared in training data (e.g. O → I-ORG).
        #   This prevents the model from crashing on unseen tag sequences at
        #   inference time.
        print(f"\n[Train] Training CRF (algorithm={algorithm}, c1={c1}, c2={c2}, max_iter={max_iterations})...")
        t0 = time.perf_counter()

        crf = sklearn_crfsuite.CRF(
            algorithm=algorithm,
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=True,
        )
        crf.fit(X_train, y_train)

        train_time = time.perf_counter() - t0
        print(f"[Train] Training complete in {train_time:.2f}s")
        mlflow.log_metric("train_time_seconds", train_time)

        # ---- 5. Evaluate on the test set ----------------------------------
        print("\n[Train] Evaluating on test set...")
        y_pred = crf.predict(X_test)
        metrics = evaluate(y_true=y_test, y_pred=y_pred, verbose=True)

        # Log span-level metrics to MLflow
        mlflow.log_metrics({
            "test_precision": metrics["precision"],
            "test_recall":    metrics["recall"],
            "test_f1":        metrics["f1"],
        })

        # ---- 6. Save the classification report as an artifact -------------
        report_path = Path(output).parent / "classification_report.txt"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(metrics["report"])
        mlflow.log_artifact(str(report_path))

        # ---- 7. Save the trained model with metadata ----------------------
        #
        # We bundle the model and its metadata into a single dict so the
        # serving layer has everything it needs — no separate config file.
        model_artifact = {
            "model":       crf,
            "metadata": {
                "algorithm":      algorithm,
                "c1":             c1,
                "c2":             c2,
                "max_iterations": max_iterations,
                "data_source":    data_source,
                "classes":        list(crf.classes_),
                "train_time_s":   round(train_time, 3),
                "test_f1":        round(metrics["f1"], 4),
                "mlflow_run_id":  run.info.run_id,
            },
        }

        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_artifact, output_path)
        print(f"\n[Train] Model saved → {output_path}")

        # Log the serialized model to MLflow as a binary artifact
        mlflow.log_artifact(str(output_path))

        # Also log metadata as JSON for easy inspection without loading the model
        meta_path = output_path.parent / "metadata.json"
        meta_path.write_text(json.dumps(model_artifact["metadata"], indent=2))
        mlflow.log_artifact(str(meta_path))

        print(f"[Train] MLflow run complete. View at: mlflow ui")
        print(f"[Train] F1={metrics['f1']:.4f} | Precision={metrics['precision']:.4f} | Recall={metrics['recall']:.4f}")

        return {**metrics, "model_path": str(output_path)}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    result = train(
        data_source=args.data_source,
        data_path=args.data_path,
        algorithm=args.algorithm,
        c1=args.c1,
        c2=args.c2,
        max_iterations=args.max_iterations,
        output=args.output,
        experiment=args.experiment,
        mlflow_uri=args.mlflow_uri,
    )
    sys.exit(0)

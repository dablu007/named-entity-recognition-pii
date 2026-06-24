"""
serving/app.py
==============
FastAPI application for the NER model.

Architecture
------------
- Factory function create_app() — follows the same pattern as the house-price
  project.  Takes an optional model_path argument; if omitted, reads the
  MODEL_PATH environment variable.  This makes it easy to test with a
  custom model without touching env vars.

- Startup hook (lifespan) — loads the model once at startup and stores it in
  app.state.  Avoids re-loading on every request (joblib.load is ~50ms).

- Endpoints:
    GET  /health       — liveness probe (Kubernetes readiness check)
    GET  /model/info   — metadata about the loaded model
    POST /predict      — tag a single text
    POST /predict/batch — tag up to 100 texts in one call

Tokenization + character offsets
---------------------------------
The CRF operates on token lists, but the API response reports entity
character offsets (start, end) into the ORIGINAL text.  This is achieved
by a simple whitespace tokenizer that tracks the char position of every
token as it splits.

Example:
    text   = "Barack Obama visited London"
    tokens = ["Barack", "Obama", "visited", "London"]
    spans  = [(0,6),    (7,12),  (13,20),  (21,27)]

Then BIO tags from the CRF are mapped back to spans using bio_to_entities().

BIO → span conversion
----------------------
Input tags (per token): ["B-PER", "I-PER", "O", "B-LOC"]
Output entities: [{text:"Barack Obama", label:"PER", start:0, end:12}, ...]

The converter walks the tag list and groups consecutive B/I tags of the
same type into a single span.  An "O" tag or a new "B-" tag ends the
current span.
"""

from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
from fastapi import FastAPI, HTTPException

from serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    Entity,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from training.features import word_features


# ---------------------------------------------------------------------------
# Tokenizer — whitespace split with character offset tracking
# ---------------------------------------------------------------------------

def tokenize_with_offsets(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    """
    Splits text on whitespace while tracking character offsets.

    Returns
    -------
    tokens : list of token strings
    spans  : list of (start, end) char positions, one per token

    Example
    -------
    >>> tokenize_with_offsets("Hello world !")
    (['Hello', 'world', '!'], [(0, 5), (6, 11), (12, 13)])
    """
    tokens: List[str]              = []
    spans:  List[Tuple[int, int]]  = []

    for m in re.finditer(r"\S+", text):
        tokens.append(m.group())
        spans.append((m.start(), m.end()))

    return tokens, spans


# ---------------------------------------------------------------------------
# BIO tag sequence → Entity spans
# ---------------------------------------------------------------------------

def bio_to_entities(
    tokens: List[str],
    spans:  List[Tuple[int, int]],
    tags:   List[str],
) -> List[Entity]:
    """
    Converts a BIO tag sequence into a list of Entity objects.

    Parameters
    ----------
    tokens : list of token strings
    spans  : character offsets (start, end) for each token
    tags   : BIO tag for each token, e.g. ["B-PER", "I-PER", "O", "B-LOC"]

    Returns
    -------
    List of Entity objects sorted by start offset.

    Algorithm
    ---------
    Iterate through tags:
      - "B-TYPE" → start a new entity span of type TYPE
      - "I-TYPE" → extend the current span IF the type matches the current entity
      - "O"      → close the current span
      - "I-TYPE" when current entity is TYPE is already handled (we extend it)
      - "I-TYPE" when current entity is DIFFERENT type → treat as new B-TYPE
        (this handles the CoNLL BIO2 edge case where I can follow a different
        entity type — rare but possible in real data)
    """
    entities: List[Entity] = []

    current_label: Optional[str]       = None
    current_start: Optional[int]       = None
    current_end:   Optional[int]       = None
    current_text:  Optional[str]       = None

    def flush():
        if current_label is not None:
            entities.append(Entity(
                text=current_text,
                label=current_label,
                start=current_start,
                end=current_end,
            ))

    for token, (char_start, char_end), tag in zip(tokens, spans, tags):
        if tag.startswith("B-"):
            flush()
            current_label = tag[2:]  # strip "B-"
            current_start = char_start
            current_end   = char_end
            current_text  = token

        elif tag.startswith("I-"):
            entity_type = tag[2:]
            if current_label == entity_type:
                # Extend the current entity (I- continues B-)
                # We join token to text with a space (matches whitespace tokenizer)
                current_end  = char_end
                current_text = current_text + " " + token
            else:
                # Orphan I- tag — treat as start of new entity
                flush()
                current_label = entity_type
                current_start = char_start
                current_end   = char_end
                current_text  = token

        else:  # "O"
            flush()
            current_label = None
            current_start = None
            current_end   = None
            current_text  = None

    flush()  # close any open entity at end of sentence
    return entities


# ---------------------------------------------------------------------------
# Model wrapper — decouples loading from prediction
# ---------------------------------------------------------------------------

class NERModel:
    """
    Thin wrapper around the loaded CRF model artifact.

    The artifact is a dict: {"model": crf, "metadata": {...}}
    produced by training/train.py.
    """

    def __init__(self, model_path: str) -> None:
        artifact  = joblib.load(model_path)
        self.crf      = artifact["model"]
        self.metadata = artifact["metadata"]
        self.path     = model_path

    def predict(self, text: str) -> PredictResponse:
        """Tags a single text string and returns entities with char offsets."""
        if not text.strip():
            return PredictResponse(text=text, entities=[])

        tokens, spans = tokenize_with_offsets(text)

        # Build feature list exactly as done during training
        features = [word_features(tokens, i) for i in range(len(tokens))]

        # CRF returns a list of lists (one list per sentence)
        tags = self.crf.predict([features])[0]

        entities = bio_to_entities(tokens, spans, tags)
        return PredictResponse(text=text, entities=entities)

    def predict_batch(self, texts: List[str]) -> BatchPredictResponse:
        """Tags a batch of texts in a single CRF predict call (more efficient)."""
        all_tokens: List[List[str]]             = []
        all_spans:  List[List[Tuple[int, int]]] = []
        all_features: List[List[Dict[str, Any]]] = []

        for text in texts:
            if not text.strip():
                all_tokens.append([])
                all_spans.append([])
                all_features.append([])
            else:
                t, s = tokenize_with_offsets(text)
                all_tokens.append(t)
                all_spans.append(s)
                all_features.append([word_features(t, i) for i in range(len(t))])

        # Predict all sentences in one CRF call — avoids Python loop overhead
        # Skip empty feature lists (empty texts)
        non_empty_idx = [i for i, f in enumerate(all_features) if f]
        non_empty_features = [all_features[i] for i in non_empty_idx]

        all_tags: List[Optional[List[str]]] = [None] * len(texts)
        if non_empty_features:
            predicted = self.crf.predict(non_empty_features)
            for idx, tags in zip(non_empty_idx, predicted):
                all_tags[idx] = tags

        results = []
        for i, text in enumerate(texts):
            tags = all_tags[i]
            if tags is None:
                results.append(PredictResponse(text=text, entities=[]))
            else:
                entities = bio_to_entities(all_tokens[i], all_spans[i], tags)
                results.append(PredictResponse(text=text, entities=entities))

        return BatchPredictResponse(results=results)

    @property
    def entity_types(self) -> List[str]:
        """Derives entity type names from CRF class labels (B-PER → PER)."""
        types = set()
        for cls in self.crf.classes_:
            if cls.startswith("B-"):
                types.add(cls[2:])
        return sorted(types)


# ---------------------------------------------------------------------------
# FastAPI application factory
# ---------------------------------------------------------------------------

def create_app(model_path: Optional[str] = None) -> FastAPI:
    """
    Creates and returns the FastAPI application.

    Parameters
    ----------
    model_path : path to the .joblib model artifact.
                 If None, reads MODEL_PATH environment variable.

    Why a factory function instead of a module-level app?
    -------------------------------------------------------
    1. Testability: tests call create_app(model_path="path/to/test/model.joblib")
       without setting env vars.
    2. Multiple instances: different model variants can be served side-by-side.
    3. Follows the same pattern as the house-price-case-study project.
    """
    resolved_path = model_path or os.environ.get("MODEL_PATH")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # --- startup -------------------------------------------------------
        if not resolved_path:
            raise RuntimeError(
                "MODEL_PATH is not set. Pass model_path to create_app() "
                "or set the MODEL_PATH environment variable."
            )
        if not Path(resolved_path).exists():
            raise FileNotFoundError(f"Model file not found: {resolved_path}")

        print(f"[API] Loading model from {resolved_path} ...")
        app.state.ner_model = NERModel(resolved_path)
        print(f"[API] Model loaded. Entity types: {app.state.ner_model.entity_types}")
        yield
        # --- shutdown (nothing to clean up) --------------------------------

    app = FastAPI(
        title="NER API",
        description=(
            "Named Entity Recognition REST API. "
            "Accepts raw text and returns detected PER / ORG / LOC entities "
            "with character-level offsets."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # ---- GET /health -------------------------------------------------------

    @app.get("/health", tags=["ops"])
    def health():
        """
        Liveness probe — returns 200 OK when the API is ready to serve.

        Kubernetes / Docker-compose health checks poll this endpoint.
        If the model failed to load, this endpoint will never be reachable
        (the startup hook raises an exception before the server accepts requests).
        """
        return {"status": "ok"}

    # ---- GET /model/info ---------------------------------------------------

    @app.get("/model/info", response_model=ModelInfoResponse, tags=["ops"])
    def model_info():
        """
        Returns metadata about the currently loaded model.

        Useful for verifying which model version is deployed and for
        surfacing training metrics to monitoring dashboards.
        """
        m = app.state.ner_model
        meta = m.metadata
        return ModelInfoResponse(
            model_path=m.path,
            algorithm=meta.get("algorithm", "unknown"),
            c1=meta.get("c1", 0.0),
            c2=meta.get("c2", 0.0),
            entity_types=m.entity_types,
            test_f1=meta.get("test_f1"),
            mlflow_run_id=meta.get("mlflow_run_id"),
        )

    # ---- POST /predict -----------------------------------------------------

    @app.post("/predict", response_model=PredictResponse, tags=["inference"])
    def predict(request: PredictRequest):
        """
        Tags a single text and returns named entities with character offsets.

        Request body:
            {"text": "Barack Obama visited London yesterday."}

        Response:
            {
              "text": "Barack Obama visited London yesterday.",
              "entities": [
                {"text": "Barack Obama", "label": "PER", "start": 0,  "end": 12},
                {"text": "London",       "label": "LOC", "start": 21, "end": 27}
              ]
            }
        """
        try:
            return app.state.ner_model.predict(request.text)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    # ---- POST /predict/batch -----------------------------------------------

    @app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
    def predict_batch(request: BatchPredictRequest):
        """
        Tags a batch of texts in a single call (up to 100 texts).

        Batching reduces HTTP overhead when tagging many texts — send 100
        texts in one request instead of making 100 separate API calls.

        Response has a "results" list in the same order as the input "texts" list.
        """
        try:
            return app.state.ner_model.predict_batch(request.texts)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return app

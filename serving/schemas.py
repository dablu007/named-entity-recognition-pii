"""
serving/schemas.py
==================
Pydantic request / response models for the NER REST API.

Why Pydantic?
-------------
FastAPI uses Pydantic to:
  1. Validate incoming JSON — reject bad requests before they reach model code
  2. Serialize outgoing objects — convert Python dicts/dataclasses to JSON
  3. Auto-generate OpenAPI docs at /docs — zero extra work

Every field has a description that appears in the /docs Swagger UI.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Outgoing — named entities returned by the model
# ---------------------------------------------------------------------------

class Entity(BaseModel):
    """
    A single named entity detected in the input text.

    Fields
    ------
    text       : the exact surface form as it appears in the input
                 Example: "Barack Obama"
    label      : entity type — PER, ORG, or LOC
    start      : character offset of the first character of the entity
    end        : character offset of the character AFTER the last character
                 (Python slice convention: text[start:end] == entity text)
    confidence : average CRF marginal probability for the tokens in this span,
                 or None if the model was loaded without marginal computation
    """

    text:       str            = Field(..., description="Surface form of the entity")
    label:      str            = Field(..., description="Entity type: PER, ORG, LOC, MISC")
    start:      int            = Field(..., description="Start char offset (inclusive)")
    end:        int            = Field(..., description="End char offset (exclusive)")
    confidence: Optional[float] = Field(None, description="CRF confidence score [0, 1]")

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "text": "Barack Obama",
            "label": "PER",
            "start": 0,
            "end": 12,
            "confidence": 0.97,
        }
    })


# ---------------------------------------------------------------------------
# Predict — single text input
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    """
    Input for /predict — a single text string.

    The API accepts raw text; tokenization happens server-side using a simple
    whitespace splitter that preserves character offsets so Entity.start/end
    correctly point into the original text.
    """

    text: str = Field(
        ...,
        min_length=1,
        description="Raw input text to run NER on.",
        examples=["Barack Obama visited London yesterday."],
    )


class PredictResponse(BaseModel):
    """
    Response for /predict — list of detected named entities.
    """

    text:     str          = Field(..., description="The original input text (echoed back)")
    entities: List[Entity] = Field(..., description="Detected entities in order of appearance")

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "text": "Barack Obama visited London yesterday.",
            "entities": [
                {"text": "Barack Obama", "label": "PER", "start": 0, "end": 12, "confidence": 0.97},
                {"text": "London",       "label": "LOC", "start": 21, "end": 27, "confidence": 0.93},
            ],
        }
    })


# ---------------------------------------------------------------------------
# Batch predict — multiple texts in one call
# ---------------------------------------------------------------------------

class BatchPredictRequest(BaseModel):
    """
    Input for /predict/batch — up to 100 texts in a single HTTP call.

    Why batching?
    -------------
    HTTP round-trip latency is ~1ms locally, ~20ms cross-datacenter.
    For applications that need to tag 100 product descriptions or 50 customer
    messages, sending one batch request is ~100x faster than 100 serial calls.
    """

    texts: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of texts to run NER on. Maximum 100 per request.",
    )


class BatchPredictResponse(BaseModel):
    """
    Response for /predict/batch — one PredictResponse per input text.
    """

    results: List[PredictResponse] = Field(
        ..., description="One result per input text, in the same order."
    )


# ---------------------------------------------------------------------------
# Model info
# ---------------------------------------------------------------------------

class ModelInfoResponse(BaseModel):
    """
    Response for GET /model/info — metadata about the loaded model.

    This endpoint is useful for:
    - Debugging: confirm which model version is deployed
    - Monitoring: surface F1 and training data info for dashboards
    - Multi-model routing: client picks the right endpoint based on entity_types
    """

    model_path:   str        = Field(..., description="Path to the loaded .joblib file")
    algorithm:    str        = Field(..., description="CRF algorithm (e.g. lbfgs)")
    c1:           float      = Field(..., description="L1 regularisation coefficient")
    c2:           float      = Field(..., description="L2 regularisation coefficient")
    entity_types: List[str]  = Field(..., description="Entity types the model can predict")
    test_f1:      Optional[float] = Field(None, description="Span-level F1 on the test set at training time")
    mlflow_run_id: Optional[str]  = Field(None, description="MLflow run ID of the training run")

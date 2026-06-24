"""
tests/acceptance/conftest.py
============================
Session-scoped pytest fixtures for acceptance tests.

What "acceptance tests" mean here
----------------------------------
Acceptance tests verify end-to-end behaviour through the public API.
They call the real HTTP endpoints using FastAPI's TestClient — the same
interface a real client would use — and assert on the response JSON.

They are distinct from:
  - Unit tests (test a single function in isolation with mocks)
  - Integration tests (test multiple components together but below HTTP)
  - curl / manual testing (no automated assertions)

This file does three things
----------------------------
1. Trains a CRF model on sample_ner_data.csv once per test session
   (session scope = runs once regardless of how many test functions run).
2. Saves the model to a temp directory that is cleaned up automatically.
3. Creates a FastAPI TestClient that all test modules share.

Why session scope?
------------------
Training takes ~1–2 seconds.  If each test function spun up a new model,
the suite would be 10x slower.  Session scope trains once, shares the client.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Allow imports from the repo root (data/, training/, serving/ are top-level packages)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from training.train import train
from serving.app import create_app


@pytest.fixture(scope="session")
def model_path(tmp_path_factory) -> str:
    """
    Trains a CRF model on the bundled sample CSV and returns the path to the
    saved .joblib file.

    Uses tmp_path_factory (session-scoped) to create a directory that persists
    for the entire test session and is cleaned up by pytest afterward.

    The model is trained on sample_ner_data.csv — a 50-sentence corpus covering
    PER (Barack Obama, Elon Musk, Angela Merkel, …),
    ORG (Google, Tesla, Microsoft, NASA, …),
    LOC (London, California, San Francisco, …).

    Because training and test data overlap (same 50 sentences split 80/10/10),
    the model should correctly tag tokens it saw during training.  Tests are
    designed around those known tokens for reliable assertions.
    """
    tmp_dir = tmp_path_factory.mktemp("ner_model")
    output  = str(tmp_dir / "crf_model.joblib")

    train(
        data_source="csv",
        data_path=str(REPO_ROOT / "data" / "sample_ner_data.csv"),
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=200,
        output=output,
        experiment="ner-acceptance-tests",
        mlflow_uri=str(tmp_dir / "mlruns"),
    )

    return output


@pytest.fixture(scope="session")
def client(model_path: str) -> TestClient:
    """
    Creates a FastAPI TestClient backed by the trained model.

    TestClient is a thin wrapper around httpx that speaks ASGI directly —
    no actual TCP socket is opened.  Startup/shutdown lifecycle hooks run
    normally (lifespan), so the model is loaded exactly as in production.
    """
    app = create_app(model_path=model_path)
    with TestClient(app) as c:
        yield c

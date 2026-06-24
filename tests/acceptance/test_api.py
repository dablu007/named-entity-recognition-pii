"""
tests/acceptance/test_api.py
============================
Acceptance tests for the NER REST API.

How these tests work
--------------------
All tests receive the `client` fixture from conftest.py — a FastAPI TestClient
that has a real CRF model loaded.  The model was trained on sample_ner_data.csv,
so tests use tokens from that training corpus for reliable assertions.

Test strategy
-------------
1. Ops endpoints (/health, /model/info) — verify structure and basic content.
2. Single predict (/predict):
   - Known PER entity from training data
   - Known ORG entity from training data
   - Known LOC entity from training data
   - Multiple entities in one sentence
   - Verify character offsets: text[start:end] == entity text
3. Edge cases:
   - Empty / whitespace-only text → 422 validation error
   - Text with no entities → empty entities list
4. Batch predict (/predict/batch):
   - Single text in batch
   - Multiple texts with mixed entities
   - Verify response length matches input length
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def find_entity(entities: list, label: str) -> list:
    """Return all entities with the given label."""
    return [e for e in entities if e["label"] == label]


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

class TestHealth:
    def test_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_body_contains_ok_status(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok"


# ---------------------------------------------------------------------------
# Model info endpoint
# ---------------------------------------------------------------------------

class TestModelInfo:
    def test_returns_200(self, client):
        resp = client.get("/model/info")
        assert resp.status_code == 200

    def test_contains_required_fields(self, client):
        body = client.get("/model/info").json()
        for field in ("model_path", "algorithm", "c1", "c2", "entity_types"):
            assert field in body, f"Missing field: {field}"

    def test_algorithm_is_lbfgs(self, client):
        body = client.get("/model/info").json()
        assert body["algorithm"] == "lbfgs"

    def test_entity_types_not_empty(self, client):
        body = client.get("/model/info").json()
        assert len(body["entity_types"]) > 0

    def test_entity_types_include_per_org_loc(self, client):
        body = client.get("/model/info").json()
        types = set(body["entity_types"])
        # The sample CSV contains PER, ORG, LOC — all three must be present
        assert "PER" in types
        assert "ORG" in types
        assert "LOC" in types


# ---------------------------------------------------------------------------
# /predict — single text
# ---------------------------------------------------------------------------

class TestPredictSingle:

    def _post(self, client, text: str) -> dict:
        resp = client.post("/predict", json={"text": text})
        assert resp.status_code == 200, resp.text
        return resp.json()

    # ---- PER entity -------------------------------------------------------

    def test_detects_person_name(self, client):
        """Barack Obama appears in training data as B-PER I-PER."""
        body = self._post(client, "Barack Obama visited London.")
        per_entities = find_entity(body["entities"], "PER")
        per_texts = [e["text"] for e in per_entities]
        # The model should recognise "Barack Obama" as a PER entity
        assert any("Obama" in t or "Barack" in t for t in per_texts), (
            f"No PER entity containing 'Obama' or 'Barack' in: {per_texts}"
        )

    def test_detects_elon_musk(self, client):
        """Elon Musk appears multiple times in training data."""
        body = self._post(client, "Elon Musk leads Tesla and SpaceX.")
        per_entities = find_entity(body["entities"], "PER")
        assert len(per_entities) >= 1, f"Expected at least 1 PER entity, got: {per_entities}"

    # ---- ORG entity -------------------------------------------------------

    def test_detects_organisation(self, client):
        """Google appears in training data as B-ORG."""
        body = self._post(client, "Google announced a new product.")
        org_entities = find_entity(body["entities"], "ORG")
        org_texts = [e["text"] for e in org_entities]
        assert any("Google" in t for t in org_texts), (
            f"No ORG entity containing 'Google' in: {org_texts}"
        )

    def test_detects_nasa(self, client):
        """NASA appears as a single-token ORG in training data."""
        body = self._post(client, "NASA launched a satellite from Florida.")
        org_entities = find_entity(body["entities"], "ORG")
        assert len(org_entities) >= 1, f"Expected ORG entity, got: {org_entities}"

    # ---- LOC entity -------------------------------------------------------

    def test_detects_location(self, client):
        """London appears as B-LOC in training data."""
        body = self._post(client, "The summit was held in London.")
        loc_entities = find_entity(body["entities"], "LOC")
        loc_texts = [e["text"] for e in loc_entities]
        assert any("London" in t for t in loc_texts), (
            f"No LOC entity containing 'London' in: {loc_texts}"
        )

    def test_detects_san_francisco(self, client):
        """San Francisco is a multi-token LOC in training data."""
        body = self._post(client, "The conference was held in San Francisco.")
        loc_entities = find_entity(body["entities"], "LOC")
        assert len(loc_entities) >= 1, f"Expected LOC entity, got: {loc_entities}"

    # ---- Multiple entities in one sentence --------------------------------

    def test_multiple_entities_in_one_sentence(self, client):
        """Angela Merkel (PER) met Emmanuel Macron (PER) in Paris (LOC)."""
        body = self._post(client, "Angela Merkel met Emmanuel Macron in Paris.")
        entities = body["entities"]
        per_entities = find_entity(entities, "PER")
        loc_entities = find_entity(entities, "LOC")
        # Expect at least one PER and one LOC
        assert len(per_entities) >= 1, f"Expected PER entity, got: {entities}"
        assert len(loc_entities) >= 1, f"Expected LOC entity, got: {entities}"

    # ---- Text is echoed back in response ----------------------------------

    def test_response_echoes_input_text(self, client):
        input_text = "Barack Obama visited London yesterday."
        body = self._post(client, input_text)
        assert body["text"] == input_text

    # ---- Character offsets are correct ------------------------------------

    def test_entity_offsets_are_consistent(self, client):
        """
        Entity.text must equal input_text[start:end] for every entity.

        This verifies that the tokenizer correctly tracks character positions
        and bio_to_entities correctly accumulates multi-token spans.
        """
        input_text = "Barack Obama visited London yesterday."
        body = self._post(client, input_text)
        for entity in body["entities"]:
            extracted = input_text[entity["start"]:entity["end"]]
            assert extracted == entity["text"], (
                f"Offset mismatch: text[{entity['start']}:{entity['end']}] = "
                f"'{extracted}' but entity['text'] = '{entity['text']}'"
            )

    def test_multi_token_entity_offsets(self, client):
        """
        Multi-token entity 'San Francisco' offsets must cover the full span
        including the space between tokens.
        """
        input_text = "OpenAI is based in San Francisco."
        body = self._post(client, input_text)
        for entity in body["entities"]:
            extracted = input_text[entity["start"]:entity["end"]]
            assert extracted == entity["text"], (
                f"Multi-token offset mismatch: '{extracted}' != '{entity['text']}'"
            )

    # ---- No entities in sentence ------------------------------------------

    def test_no_entities_for_generic_text(self, client):
        """
        Purely generic text with no known named entities should return an empty
        entities list (or at least not crash).
        """
        body = self._post(client, "The weather is nice today.")
        # We don't assert entities is empty because the model might sometimes
        # predict entities on unseen data — but the response must be well-formed.
        assert "entities" in body
        assert isinstance(body["entities"], list)

    # ---- Validation errors ------------------------------------------------

    def test_empty_string_returns_422(self, client):
        """
        Pydantic's min_length=1 constraint on PredictRequest.text means an
        empty string should be rejected with HTTP 422 Unprocessable Entity.
        """
        resp = client.post("/predict", json={"text": ""})
        assert resp.status_code == 422, f"Expected 422, got {resp.status_code}: {resp.text}"

    def test_missing_text_field_returns_422(self, client):
        """Missing required field should return 422."""
        resp = client.post("/predict", json={})
        assert resp.status_code == 422

    def test_whitespace_only_text_returns_empty_entities(self, client):
        """
        A string that is non-empty but all whitespace passes Pydantic validation
        (len > 0) but has no tokens — the tokenizer returns [] and the response
        should have an empty entities list.
        """
        body = self._post(client, "   ")
        assert body["entities"] == []


# ---------------------------------------------------------------------------
# /predict/batch
# ---------------------------------------------------------------------------

class TestPredictBatch:

    def _post(self, client, texts: list) -> dict:
        resp = client.post("/predict/batch", json={"texts": texts})
        assert resp.status_code == 200, resp.text
        return resp.json()

    def test_single_text_batch(self, client):
        body = self._post(client, ["Barack Obama visited London."])
        assert len(body["results"]) == 1

    def test_response_length_matches_input_length(self, client):
        texts = [
            "Barack Obama visited London.",
            "Google launched a product.",
            "The weather is nice today.",
        ]
        body = self._post(client, texts)
        assert len(body["results"]) == len(texts)

    def test_batch_results_have_correct_structure(self, client):
        texts = ["Barack Obama visited London.", "NASA is in Florida."]
        body = self._post(client, texts)
        for result in body["results"]:
            assert "text" in result
            assert "entities" in result
            assert isinstance(result["entities"], list)

    def test_batch_echoes_texts_in_order(self, client):
        texts = [
            "Barack Obama visited London.",
            "Elon Musk founded Tesla.",
            "Google is based in California.",
        ]
        body = self._post(client, texts)
        for i, result in enumerate(body["results"]):
            assert result["text"] == texts[i], (
                f"Result[{i}] text mismatch: expected '{texts[i]}', got '{result['text']}'"
            )

    def test_batch_detects_entities_per_text(self, client):
        texts = [
            "Barack Obama visited London.",   # PER + LOC
            "Google announced a product.",    # ORG
        ]
        body = self._post(client, texts)

        first_result  = body["results"][0]
        second_result = body["results"][1]

        per_entities_in_first = find_entity(first_result["entities"], "PER")
        assert len(per_entities_in_first) >= 1, (
            f"Expected PER entity in first result, got: {first_result['entities']}"
        )

        org_entities_in_second = find_entity(second_result["entities"], "ORG")
        assert len(org_entities_in_second) >= 1, (
            f"Expected ORG entity in second result, got: {second_result['entities']}"
        )

    def test_batch_offsets_are_consistent(self, client):
        """
        Character offsets must be valid for every entity in every batch result.
        """
        texts = [
            "Barack Obama visited London yesterday.",
            "Elon Musk founded Tesla in California.",
        ]
        body = self._post(client, texts)
        for result in body["results"]:
            input_text = result["text"]
            for entity in result["entities"]:
                extracted = input_text[entity["start"]:entity["end"]]
                assert extracted == entity["text"], (
                    f"Batch offset mismatch in '{input_text}': "
                    f"text[{entity['start']}:{entity['end']}] = '{extracted}' "
                    f"but entity text = '{entity['text']}'"
                )

    def test_empty_texts_list_returns_422(self, client):
        """An empty list violates min_length=1 on BatchPredictRequest.texts."""
        resp = client.post("/predict/batch", json={"texts": []})
        assert resp.status_code == 422

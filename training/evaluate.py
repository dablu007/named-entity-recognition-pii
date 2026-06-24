"""
training/evaluate.py
====================
Entity-level evaluation using seqeval.

Why NOT token-level accuracy?
-------------------------------
Naive token accuracy is misleading for NER.

Imagine the model predicts:
    Gold:  ["B-PER", "I-PER", "O", "B-LOC"]
    Pred:  ["B-PER", "O",     "O", "B-LOC"]

Token accuracy = 3/4 = 75%.  But "Obama" was missed — we got a PARTIAL
entity match on "Barack Obama".  In practice, a partial match is useless:
"Barack" alone doesn't uniquely identify the person.

seqeval uses SPAN-level evaluation:
  - An entity is only counted as correct if EVERY token in the span has
    the correct BIO tag.
  - Partial matches count as FALSE NEGATIVES (missed) and FALSE POSITIVES
    (hallucinated).

This is the standard used in the CoNLL-2003 competition and in virtually
all NLP papers reporting NER results.

Entity types evaluated
----------------------
PER  — person names
ORG  — organisations
LOC  — locations
MISC — miscellaneous (only present in CoNLL-2003; not in the sample CSV)
"""

from __future__ import annotations
from typing import List, Dict, Any

from seqeval.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def evaluate(
    y_true: List[List[str]],
    y_pred: List[List[str]],
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Computes span-level NER metrics.

    Parameters
    ----------
    y_true   : gold BIO tags — list of sentences, each a list of tag strings
               Example: [["B-PER", "I-PER", "O"], ["O", "B-ORG", "O"]]
    y_pred   : predicted BIO tags — same shape as y_true
    verbose  : if True, prints the full per-entity-type report

    Returns
    -------
    dict with keys:
        "precision"  : micro-averaged precision across all entity types
        "recall"     : micro-averaged recall
        "f1"         : micro-averaged F1 — the headline metric
        "report"     : full classification_report string (per-entity breakdown)

    Micro vs. macro averaging
    -------------------------
    Micro-averaging pools all entity predictions before computing P/R/F1.
    This weights common entity types (e.g. LOC, which appears frequently)
    more heavily than rare ones (e.g. MISC).  It gives a single number
    that reflects overall system performance.

    Macro-averaging computes P/R/F1 per entity type and then averages them
    equally.  Use it when entity types are equally important regardless of
    frequency.  The classification_report below shows both.
    """
    # seqeval.metrics functions work identically to sklearn metrics but
    # operate on BIO tag sequences rather than flat label arrays.
    p  = precision_score(y_true, y_pred)
    r  = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    # classification_report gives a breakdown per entity type (PER, ORG, LOC, MISC)
    # plus macro and micro averages — identical in structure to sklearn's report.
    report = classification_report(y_true, y_pred)

    if verbose:
        print("\n" + "=" * 55)
        print("  NER Evaluation  (span-level, seqeval)")
        print("=" * 55)
        print(f"  Precision : {p:.4f}")
        print(f"  Recall    : {r:.4f}")
        print(f"  F1        : {f1:.4f}")
        print()
        print(report)

    return {"precision": p, "recall": r, "f1": f1, "report": report}

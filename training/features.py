"""
training/features.py
====================
Converts raw token sequences into feature dictionaries for the CRF model.

Why feature engineering matters for NER
-----------------------------------------
A CRF (Conditional Random Field) is a discriminative sequence model.
Unlike a neural network that learns representations automatically, a CRF
needs hand-crafted features that capture the *signals* the model should
pay attention to.

For NER, the key signals are:
  - Capitalisation  : "Barack" starts with a capital — likely a name/entity
  - Word shape      : "U.S.A" vs "usa" vs "123" — different structural patterns
  - Affixes         : "-tion" (noun), "micro-" (prefix), "Inc" (organisation suffix)
  - Context window  : what came before and after helps resolve ambiguity
                      ("Apple" the company vs "apple" the fruit)
  - Position        : beginning-of-sentence token has different prior (often a name)

These features are domain-independent and work well across NER tasks.
On CoNLL-2003, a CRF with these features achieves ~85% F1 — close to early
BERT models and much better than a simple rule-based tagger.

Feature format
--------------
sklearn-crfsuite expects each token to be a dict of {feature_name: value}.
Values can be bool, int, float, or str.  Strings act as "indicator features"
(effectively one-hot encoded internally by the CRF library).

Example for token "Obama":
    {
        "bias": 1.0,
        "word.lower()": "obama",
        "word[-3:]": "ama",
        "word[:3]": "Oba",
        "word.istitle()": True,
        "word.isupper()": False,
        "-1:word.lower()": "barack",   # previous token
        "+1:word.lower()": "visited",  # next token
        ...
    }
"""

from __future__ import annotations
from typing import List, Dict, Any


# ---------------------------------------------------------------------------
# Per-token feature extractor
# ---------------------------------------------------------------------------

def word_features(sent_tokens: List[str], i: int) -> Dict[str, Any]:
    """
    Builds the feature dict for the token at position i in sent_tokens.

    Parameters
    ----------
    sent_tokens : list of raw token strings for the whole sentence
    i           : index of the token we are building features for

    Returns
    -------
    dict mapping feature name → value (bool | int | float | str)

    Feature groups
    --------------
    1. Bias term
       A constant 1.0 that acts like the intercept in logistic regression.
       Without this, the CRF cannot learn a baseline probability for each tag.

    2. Current word features
       Properties of the word itself — the primary signal.
       We use lowercased form (normalisation), suffixes/prefixes (morphology),
       and binary shape flags (capitalisation, all-caps, digits).

    3. Context window ±2
       Properties of the two preceding and two following tokens.
       Named with "-1:", "-2:", "+1:", "+2:" prefixes.
       Two-token context catches multi-word patterns like "New York" (two
       capitalised words → LOC) or "Barack Obama" (→ PER).

    4. Sentence boundary flags
       BOS (Begin Of Sentence) and EOS (End Of Sentence) are special
       features that tell the model "the previous context doesn't exist"
       vs. "the next context doesn't exist."  Without these, the model
       would use whatever happens to be in the uninitialized context slot.
    """
    word = sent_tokens[i]

    # ---- 1. Bias -------------------------------------------------------
    features: Dict[str, Any] = {
        "bias": 1.0,
    }

    # ---- 2. Current-word features --------------------------------------

    # Lowercased form: normalises "Google", "GOOGLE", "google" to the same
    # string, letting the model share parameters across capitalisation variants.
    features["word.lower()"] = word.lower()

    # Suffixes: last 2 and 3 characters capture morphological endings.
    # E.g. "Inc", "Ltd", "tion", "ing" are strong entity-type signals.
    features["word[-3:]"] = word[-3:]
    features["word[-2:]"] = word[-2:]

    # Prefixes: first 2 and 3 characters.
    # E.g. "un-", "re-", "micro-" are common prefixes.
    features["word[:3]"] = word[:3]
    features["word[:2]"] = word[:2]

    # Is the first letter capitalised (Title Case)?
    # Very strong signal: most named entities start with a capital.
    # BUT: first word of a sentence is always capitalised — hence the
    # BOS/EOS flags below help the model not over-weight this.
    features["word.istitle()"] = word.istitle()

    # Is the entire word in upper case?
    # Strong signal for abbreviations / acronyms like "NASA", "IBM", "WHO".
    features["word.isupper()"] = word.isupper()

    # Is the word entirely digits?
    # Strong O (non-entity) signal — years, prices, counts are not entities.
    features["word.isdigit()"] = word.isdigit()

    # Does the word contain a hyphen?
    # Compound entities like "Coca-Cola" or locations like "Washington D.C."
    features["word.has_hyphen"] = "-" in word

    # Does the word contain a period?
    # Helps distinguish "U.S.A." (entity) from "." (punctuation).
    features["word.has_dot"] = "." in word

    # ---- 3. Left context: previous two tokens --------------------------

    if i > 0:
        prev = sent_tokens[i - 1]
        features["-1:word.lower()"]  = prev.lower()
        features["-1:word.istitle()"] = prev.istitle()
        features["-1:word.isupper()"] = prev.isupper()
        features["-1:word[-3:]"]     = prev[-3:]
    else:
        # No previous token — we are at the beginning of the sentence.
        # Adding BOS as a boolean feature lets the CRF learn: "first-word
        # capitalisation is less informative than mid-sentence capitalisation."
        features["BOS"] = True

    if i > 1:
        prev2 = sent_tokens[i - 2]
        features["-2:word.lower()"]  = prev2.lower()
        features["-2:word.istitle()"] = prev2.istitle()

    # ---- 4. Right context: next two tokens -----------------------------

    if i < len(sent_tokens) - 1:
        nxt = sent_tokens[i + 1]
        features["+1:word.lower()"]  = nxt.lower()
        features["+1:word.istitle()"] = nxt.istitle()
        features["+1:word.isupper()"] = nxt.isupper()
        features["+1:word[-3:]"]     = nxt[-3:]
    else:
        # No next token — we are at the end of the sentence.
        features["EOS"] = True

    if i < len(sent_tokens) - 2:
        nxt2 = sent_tokens[i + 2]
        features["+2:word.lower()"]  = nxt2.lower()
        features["+2:word.istitle()"] = nxt2.istitle()

    return features


# ---------------------------------------------------------------------------
# Sentence-level feature extractor
# ---------------------------------------------------------------------------

def sentence_to_features(sentence: List[tuple]) -> List[Dict[str, Any]]:
    """
    Converts a sentence (list of (word, tag) tuples) to a list of feature dicts.

    This is what the CRF sees during training:
        input  → list of feature dicts, one per token
        output → list of tag strings, one per token

    Parameters
    ----------
    sentence : list of (word, tag) tuples, e.g. [("Barack", "B-PER"), ...]

    Returns
    -------
    List of feature dicts — one dict per token.
    """
    # Extract just the tokens (drop tags — the CRF uses features, not tags, as input)
    tokens = [word for word, _ in sentence]
    return [word_features(tokens, i) for i in range(len(tokens))]


def sentence_to_labels(sentence: List[tuple]) -> List[str]:
    """
    Extracts the BIO tag sequence from a sentence.

    This is the ground truth the CRF learns to predict:
        ["B-PER", "I-PER", "O", "B-LOC", "O"]
    """
    return [tag for _, tag in sentence]


# ---------------------------------------------------------------------------
# Corpus-level conversion
# ---------------------------------------------------------------------------

def corpus_to_XY(sentences: List[List[tuple]]):
    """
    Converts a list of sentences into (X, y) ready for CRF training.

    Parameters
    ----------
    sentences : list of sentences, each a list of (word, tag) tuples

    Returns
    -------
    X : list of list of feature dicts  — shape (n_sentences, n_tokens)
    y : list of list of tag strings    — shape (n_sentences, n_tokens)

    sklearn-crfsuite API:
        crf.fit(X_train, y_train)
        y_pred = crf.predict(X_test)
    """
    X = [sentence_to_features(sent) for sent in sentences]
    y = [sentence_to_labels(sent) for sent in sentences]
    return X, y

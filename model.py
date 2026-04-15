"""
model.py
--------
ML model interface: load a pre-trained RandomForestClassifier from disk
and use it to score candidate transitions.

Labels:
  0 = bad     (jarring, off-beat, energy mismatch)
  1 = okay    (functional but not ideal)
  2 = smooth  (beat-aligned, harmonically compatible, energy-matched)
"""

import os
import numpy as np
import joblib
from feature_extraction import features_to_matrix, FEATURE_NAMES

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "model.pkl")


def load_model(path: str = MODEL_PATH):
    """
    Load a pre-trained sklearn model from disk.
    Raises FileNotFoundError if the model hasn't been trained yet.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at '{path}'. Run train_model.py first to generate it."
        )
    model = joblib.load(path)
    return model


def score_candidates(
    candidates: list[dict],
    feature_list: list[dict],
    model=None,
) -> list[dict]:
    """
    Score all candidate transitions using the ML model.
    
    For each candidate, appends:
      - ml_label:       predicted class (0/1/2)
      - ml_confidence:  probability of the predicted class
      - ml_score:       weighted score = sum(class * prob) for ranking

    If model is None, falls back to a rule-based heuristic scorer.

    Returns the candidates list with scores added (sorted best→worst).
    """
    if model is None:
        # Fallback: heuristic scoring without ML
        return _heuristic_score(candidates, feature_list)

    X = features_to_matrix(feature_list)

    try:
        proba = model.predict_proba(X)        # shape: (n_candidates, 3)
        labels = model.predict(X)             # shape: (n_candidates,)
    except Exception as e:
        print(f"[WARNING] Model inference failed: {e}. Using heuristic fallback.")
        return _heuristic_score(candidates, feature_list)

    # Attach scores to each candidate
    class_weights = np.array([0.0, 1.0, 2.0])  # weight by quality label
    for i, candidate in enumerate(candidates):
        pred_label = int(labels[i])
        confidence = float(proba[i][pred_label])
        ml_score = float(np.dot(proba[i], class_weights))  # expected quality

        candidate["ml_label"] = pred_label
        candidate["ml_confidence"] = confidence
        candidate["ml_score"] = ml_score

    # Sort by ml_score descending (best first)
    candidates.sort(key=lambda c: c["ml_score"], reverse=True)
    return candidates


def _heuristic_score(candidates: list[dict], feature_list: list[dict]) -> list[dict]:
    """
    Rule-based fallback when no ML model is available.
    Scores transitions based on:
      - BPM similarity (lower bpm_diff = better)
      - Beat alignment (lower error = better)
      - Energy match (lower rms_diff = better)
      - Chroma similarity (higher = better)
    """
    for i, (candidate, feats) in enumerate(zip(candidates, feature_list)):
        # Normalize each component to [0, 1] range roughly
        bpm_score = max(0.0, 1.0 - feats["bpm_diff_abs"] / 50.0)
        beat_score = max(0.0, 1.0 - feats["beat_align_error_ms"] / 500.0)
        rms_score = max(0.0, 1.0 - feats["rms_diff_abs"] / 0.1)
        chroma_score = feats["chroma_similarity"]

        heuristic = (bpm_score * 0.35 + beat_score * 0.30 + rms_score * 0.20 + chroma_score * 0.15)
        # Map to [0, 2] range to match ML scale
        ml_score = heuristic * 2.0

        candidate["ml_label"] = 2 if heuristic > 0.7 else (1 if heuristic > 0.4 else 0)
        candidate["ml_confidence"] = heuristic
        candidate["ml_score"] = ml_score

    candidates.sort(key=lambda c: c["ml_score"], reverse=True)
    return candidates


def pick_best_candidate(scored_candidates: list[dict]) -> dict:
    """
    Return the top-scored candidate.
    Assumes the list is already sorted best→worst.
    """
    if not scored_candidates:
        raise ValueError("No candidates to select from.")
    return scored_candidates[0]

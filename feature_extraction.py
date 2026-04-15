"""
feature_extraction.py
----------------------
Extracts a fixed-length feature vector for each candidate transition.
These features are fed to the ML model for scoring.

Features computed per candidate:
  bpm_a, bpm_b, bpm_diff_abs,
  beat_align_error_ms,
  rms_mean_a, rms_mean_b, rms_diff_abs,
  rms_slope_a, rms_slope_b,
  spectral_centroid_diff_abs,
  chroma_similarity,
  overlap_duration_sec
"""

import numpy as np
from audio_analysis import (
    get_rms_at_time,
    get_rms_slope,
    get_chroma_at_time,
    get_spectral_centroid_at_time,
)


FEATURE_NAMES = [
    "bpm_a",
    "bpm_b",
    "bpm_diff_abs",
    "beat_align_error_ms",
    "rms_mean_a",
    "rms_mean_b",
    "rms_diff_abs",
    "rms_slope_a",
    "rms_slope_b",
    "spectral_centroid_diff_abs",
    "chroma_similarity",
    "overlap_duration_sec",
]


def compute_beat_align_error(t_a: float, beat_times_b: np.ndarray, t_b: float) -> float:
    """
    Estimate beat alignment error in milliseconds.

    We check: if Song B starts at t_b, and Song A exits at t_a,
    how well do the beats of B align when shifted by (t_a - t_b)?
    
    Returns the mean error in ms between nearest beats.
    """
    if len(beat_times_b) == 0:
        return 999.0

    # Estimate beat period of Song B from its beat times
    if len(beat_times_b) > 1:
        beat_period_b = float(np.median(np.diff(beat_times_b)))
    else:
        beat_period_b = 0.5  # fallback: assume 120 BPM

    # The transition offset: Song B beats should align to this phase
    phase_offset = t_a % beat_period_b
    beat_phase_b = t_b % beat_period_b

    error_sec = abs(phase_offset - beat_phase_b)
    # Wrap to half-period (alignment error can't exceed half a beat)
    error_sec = min(error_sec, beat_period_b - error_sec)
    return error_sec * 1000.0  # convert to ms


def compute_chroma_similarity(chroma_a_vec: np.ndarray, chroma_b_vec: np.ndarray) -> float:
    """
    Compute cosine similarity between chroma vectors.
    Range: 0 (completely different harmonics) to 1 (same key/chord).
    Higher = better harmonic compatibility.
    """
    norm_a = np.linalg.norm(chroma_a_vec)
    norm_b = np.linalg.norm(chroma_b_vec)
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return float(np.dot(chroma_a_vec, chroma_b_vec) / (norm_a * norm_b))


def extract_features_for_candidate(
    candidate: dict,
    analysis_a: dict,
    analysis_b: dict,
) -> dict:
    """
    Compute the full feature vector for a single candidate transition.
    
    Parameters
    ----------
    candidate   : dict with transition_start_a_sec, transition_start_b_sec, overlap_duration_sec
    analysis_a  : result from audio_analysis.analyze_song() for Song A
    analysis_b  : result from audio_analysis.analyze_song() for Song B

    Returns a dict mapping feature name → float value.
    """
    t_a = candidate["transition_start_a_sec"]
    t_b = candidate["transition_start_b_sec"]
    overlap = candidate["overlap_duration_sec"]

    # --- BPM features ---
    bpm_a = analysis_a["bpm"]
    bpm_b = analysis_b["bpm"]
    bpm_diff_abs = abs(bpm_a - bpm_b)

    # --- Beat alignment error ---
    beat_align_error_ms = compute_beat_align_error(
        t_a, analysis_b["beat_times"], t_b
    )

    # --- RMS energy features ---
    rms_mean_a = get_rms_at_time(analysis_a["rms"], t_a, analysis_a["sr"])
    rms_mean_b = get_rms_at_time(analysis_b["rms"], t_b, analysis_b["sr"])
    rms_diff_abs = abs(rms_mean_a - rms_mean_b)
    rms_slope_a = get_rms_slope(analysis_a["rms"], t_a, analysis_a["sr"])
    rms_slope_b = get_rms_slope(analysis_b["rms"], t_b, analysis_b["sr"])

    # --- Spectral centroid difference ---
    sc_a = get_spectral_centroid_at_time(analysis_a["spectral_centroid"], t_a, analysis_a["sr"])
    sc_b = get_spectral_centroid_at_time(analysis_b["spectral_centroid"], t_b, analysis_b["sr"])
    spectral_centroid_diff_abs = abs(sc_a - sc_b)

    # --- Chroma (harmonic) similarity ---
    chroma_a_vec = get_chroma_at_time(analysis_a["chroma"], t_a, analysis_a["sr"])
    chroma_b_vec = get_chroma_at_time(analysis_b["chroma"], t_b, analysis_b["sr"])
    chroma_similarity = compute_chroma_similarity(chroma_a_vec, chroma_b_vec)

    return {
        "bpm_a": bpm_a,
        "bpm_b": bpm_b,
        "bpm_diff_abs": bpm_diff_abs,
        "beat_align_error_ms": beat_align_error_ms,
        "rms_mean_a": rms_mean_a,
        "rms_mean_b": rms_mean_b,
        "rms_diff_abs": rms_diff_abs,
        "rms_slope_a": rms_slope_a,
        "rms_slope_b": rms_slope_b,
        "spectral_centroid_diff_abs": spectral_centroid_diff_abs,
        "chroma_similarity": chroma_similarity,
        "overlap_duration_sec": overlap,
    }


def extract_all_features(
    candidates: list[dict],
    analysis_a: dict,
    analysis_b: dict,
) -> list[dict]:
    """
    Extract features for every candidate transition.
    Returns list of feature dicts (one per candidate).
    """
    all_features = []
    for candidate in candidates:
        feats = extract_features_for_candidate(candidate, analysis_a, analysis_b)
        all_features.append(feats)
    return all_features


def features_to_matrix(feature_list: list[dict]) -> np.ndarray:
    """
    Convert list of feature dicts to a (n_candidates, n_features) numpy matrix.
    Column order follows FEATURE_NAMES.
    """
    rows = []
    for f in feature_list:
        row = [f[name] for name in FEATURE_NAMES]
        rows.append(row)
    return np.array(rows, dtype=np.float32)

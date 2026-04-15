"""
utils.py
--------
Shared utility functions used across the project.
"""

import os
import time
import hashlib
import numpy as np


def make_output_filename(file_a: str, file_b: str, suffix: str = "mix") -> str:
    """
    Generate a unique output filename based on input file names.
    E.g., "songA_songB_mix_<hash>.wav"
    """
    base_a = os.path.splitext(os.path.basename(file_a))[0]
    base_b = os.path.splitext(os.path.basename(file_b))[0]
    # Short hash for uniqueness
    h = hashlib.md5(f"{base_a}{base_b}{time.time()}".encode()).hexdigest()[:6]
    return f"{base_a}_x_{base_b}_{suffix}_{h}.wav"


def format_time(seconds: float) -> str:
    """Format seconds as mm:ss string."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def label_to_name(label: int) -> str:
    """Convert numeric ML label to human-readable string."""
    return {0: "Bad", 1: "Okay", 2: "Smooth"}.get(label, "Unknown")


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value to [min_val, max_val]."""
    return max(min_val, min(max_val, value))


def validate_audio_file(file_path: str) -> None:
    """
    Validate that a file exists and has a supported audio extension.
    Raises ValueError with descriptive message on failure.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: '{file_path}'")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in (".mp3", ".wav", ".wave"):
        raise ValueError(
            f"Unsupported audio format '{ext}'. Only .mp3 and .wav are supported."
        )

    size_bytes = os.path.getsize(file_path)
    if size_bytes < 1024:
        raise ValueError(f"Audio file appears too small (< 1KB): '{file_path}'")


def print_candidate_table(candidates: list[dict], feature_list: list[dict]) -> None:
    """
    Print a summary table of candidates (for CLI debugging).
    """
    header = f"{'ID':>3} | {'A exit':>8} | {'B start':>8} | {'Overlap':>7} | {'BPM diff':>8} | {'ML Score':>8} | {'Label':>6}"
    print(header)
    print("-" * len(header))
    for c, f in zip(candidates, feature_list):
        label = label_to_name(c.get("ml_label", -1))
        print(
            f"{c['candidate_id']:>3} | "
            f"{format_time(c['transition_start_a_sec']):>8} | "
            f"{format_time(c['transition_start_b_sec']):>8} | "
            f"{c['overlap_duration_sec']:>6.1f}s | "
            f"{f.get('bpm_diff_abs', 0):>8.1f} | "
            f"{c.get('ml_score', 0):>8.3f} | "
            f"{label:>6}"
        )

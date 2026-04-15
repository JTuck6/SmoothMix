"""
generate_dataset.py
-------------------
Generates a synthetic training dataset (sample_dataset.csv) for the
transition quality classifier.

Each row represents one candidate transition with extracted features
and a quality label (0=bad, 1=okay, 2=smooth).

The synthetic data is generated using domain knowledge rules:
  - Smooth mixes: similar BPM, low beat error, similar energy, high chroma similarity
  - Bad mixes:    very different BPM, high beat error, energy spikes, low chroma similarity
  - Okay mixes:  in between
"""

import numpy as np
import pandas as pd
import os

from feature_extraction import FEATURE_NAMES

# Output path
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "data", "sample_dataset.csv")
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)


def generate_smooth_sample(rng: np.random.Generator) -> dict:
    """Generate a 'smooth' transition sample (label=2)."""
    bpm = rng.uniform(100, 140)
    return {
        "bpm_a": bpm,
        "bpm_b": bpm + rng.uniform(-3, 3),
        "bpm_diff_abs": rng.uniform(0, 5),
        "beat_align_error_ms": rng.uniform(0, 30),
        "rms_mean_a": rng.uniform(0.05, 0.12),
        "rms_mean_b": rng.uniform(0.05, 0.12),
        "rms_diff_abs": rng.uniform(0, 0.02),
        "rms_slope_a": rng.uniform(-0.005, 0.0),     # energy dropping in A
        "rms_slope_b": rng.uniform(0.0, 0.005),      # energy rising in B
        "spectral_centroid_diff_abs": rng.uniform(0, 500),
        "chroma_similarity": rng.uniform(0.75, 1.0),
        "overlap_duration_sec": rng.uniform(8, 16),
        "label": 2,
    }


def generate_okay_sample(rng: np.random.Generator) -> dict:
    """Generate an 'okay' transition sample (label=1)."""
    bpm = rng.uniform(90, 150)
    return {
        "bpm_a": bpm,
        "bpm_b": bpm + rng.uniform(-8, 8),
        "bpm_diff_abs": rng.uniform(5, 15),
        "beat_align_error_ms": rng.uniform(30, 150),
        "rms_mean_a": rng.uniform(0.05, 0.20),
        "rms_mean_b": rng.uniform(0.05, 0.20),
        "rms_diff_abs": rng.uniform(0.01, 0.06),
        "rms_slope_a": rng.uniform(-0.01, 0.01),
        "rms_slope_b": rng.uniform(-0.01, 0.01),
        "spectral_centroid_diff_abs": rng.uniform(500, 1500),
        "chroma_similarity": rng.uniform(0.45, 0.75),
        "overlap_duration_sec": rng.uniform(5, 12),
        "label": 1,
    }


def generate_bad_sample(rng: np.random.Generator) -> dict:
    """Generate a 'bad' transition sample (label=0)."""
    bpm_a = rng.uniform(80, 160)
    bpm_b = bpm_a + rng.uniform(15, 50) * rng.choice([-1, 1])
    return {
        "bpm_a": bpm_a,
        "bpm_b": bpm_b,
        "bpm_diff_abs": abs(bpm_a - bpm_b),
        "beat_align_error_ms": rng.uniform(150, 500),
        "rms_mean_a": rng.uniform(0.02, 0.25),
        "rms_mean_b": rng.uniform(0.02, 0.25),
        "rms_diff_abs": rng.uniform(0.06, 0.20),
        "rms_slope_a": rng.uniform(0.005, 0.02),     # energy RISING in A (bad exit)
        "rms_slope_b": rng.uniform(-0.02, -0.005),   # energy DROPPING in B (bad entry)
        "spectral_centroid_diff_abs": rng.uniform(1500, 4000),
        "chroma_similarity": rng.uniform(0.0, 0.45),
        "overlap_duration_sec": rng.uniform(1, 5),
        "label": 0,
    }


def generate_dataset(n_per_class: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Generate a balanced synthetic dataset with n_per_class samples per label.
    Total rows = 3 * n_per_class.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n_per_class):
        rows.append(generate_smooth_sample(rng))
        rows.append(generate_okay_sample(rng))
        rows.append(generate_bad_sample(rng))

    df = pd.DataFrame(rows)
    # Shuffle rows
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


if __name__ == "__main__":
    print("Generating synthetic dataset...")
    df = generate_dataset(n_per_class=600)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} samples to '{OUTPUT_PATH}'")
    print(f"Label distribution:\n{df['label'].value_counts().sort_index()}")
    print(f"\nFeature columns: {list(df.columns)}")

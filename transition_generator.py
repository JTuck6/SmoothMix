"""
transition_generator.py
------------------------
Rule-based generation of candidate transition points between two songs.

Rules applied:
  1. Pick points near the END of Song A (last 30% of the track)
  2. Snap each point to the nearest beat in Song A
  3. Prefer lower-energy sections in Song A (good exit point)
  4. Snap Song B start to its nearest strong downbeat
  5. Generate a range of overlap durations (4–16 seconds)
"""

import numpy as np
from audio_analysis import get_rms_at_time


def find_nearest_beat(time_sec: float, beat_times: np.ndarray) -> float:
    """
    Snap a time to the nearest beat timestamp.
    Returns the beat time closest to the given time.
    """
    if len(beat_times) == 0:
        return time_sec
    idx = np.argmin(np.abs(beat_times - time_sec))
    return float(beat_times[idx])


def find_nearest_downbeat(beat_times: np.ndarray, bpm: float, n_beats_per_bar: int = 4) -> np.ndarray:
    """
    Estimate downbeat positions (beat 1 of each bar) from beat timestamps.
    Every 4th beat starting from beat 0 is treated as a downbeat.
    Returns array of downbeat times.
    """
    if len(beat_times) < n_beats_per_bar:
        return beat_times
    downbeats = beat_times[::n_beats_per_bar]
    return downbeats


def generate_candidates(
    analysis_a: dict,
    analysis_b: dict,
    n_candidates: int = 8,
) -> list[dict]:
    """
    Generate N candidate transition points using rule-based heuristics.

    Each candidate specifies:
      - transition_start_a_sec: where in Song A to begin the crossfade
      - transition_start_b_sec: where in Song B to begin playing
      - overlap_duration_sec:   how long the crossfade lasts

    Returns a list of candidate dicts.
    """
    duration_a = analysis_a["duration"]
    beat_times_a = analysis_a["beat_times"]
    beat_times_b = analysis_b["beat_times"]
    bpm_b = analysis_b["bpm"]
    rms_a = analysis_a["rms"]
    sr_a = analysis_a["sr"]

    candidates = []

    # Rule 1: only consider the last 30% of Song A for transitions
    start_search = duration_a * 0.55
    end_search = duration_a * 0.90

    # Filter beats of Song A in the search window
    beats_in_window = beat_times_a[
        (beat_times_a >= start_search) & (beat_times_a <= end_search)
    ]

    if len(beats_in_window) == 0:
        # Fallback: use time-spaced points if no beats found
        beats_in_window = np.linspace(start_search, end_search, n_candidates)

    # Rule 2: sample candidate beat positions evenly across the search window
    step = max(1, len(beats_in_window) // n_candidates)
    candidate_beats_a = beats_in_window[::step][:n_candidates]

    # Song B: find downbeat positions in first 40% of track for good entry points
    downbeats_b = find_nearest_downbeat(beat_times_b, bpm_b)
    max_b_start = analysis_b["duration"] * 0.40
    valid_downbeats_b = downbeats_b[downbeats_b <= max_b_start]

    # Default Song B entry: first strong downbeat (after a short intro skip)
    # Skip the very first beat (might be a pickup or noise)
    default_b_start = float(valid_downbeats_b[1]) if len(valid_downbeats_b) > 1 else float(downbeats_b[0])

    # Rule 3: vary overlap durations (4, 6, 8, 12, 16 seconds)
    overlap_options = [4.0, 6.0, 8.0, 12.0, 16.0]

    for i, beat_a in enumerate(candidate_beats_a):
        # Rule 4: snap Song A exit to nearest beat
        t_a = find_nearest_beat(float(beat_a), beat_times_a)

        # Rule 5: prefer lower-energy sections — compute RMS at this point
        rms_here = get_rms_at_time(rms_a, t_a, sr_a)

        # Vary Song B entry slightly across candidates (pick different downbeats)
        b_idx = i % max(1, len(valid_downbeats_b))
        t_b = float(valid_downbeats_b[b_idx]) if len(valid_downbeats_b) > 0 else default_b_start

        # Vary overlap duration across candidates
        overlap = overlap_options[i % len(overlap_options)]

        candidates.append({
            "candidate_id": i,
            "transition_start_a_sec": t_a,
            "transition_start_b_sec": t_b,
            "overlap_duration_sec": overlap,
            "rms_at_transition": rms_here,  # used for sorting/scoring
        })

    # Rule 6: sort by energy (prefer lower energy exit points first)
    candidates.sort(key=lambda c: c["rms_at_transition"])

    return candidates

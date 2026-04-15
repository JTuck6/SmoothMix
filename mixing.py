"""
mixing.py
---------
Audio mixing engine: applies beat-aligned crossfade between two songs.

Pipeline:
  1. Load both songs as pydub AudioSegments
  2. Trim Song A at the chosen transition point
  3. Trim Song B from its chosen start point
  4. Apply a linear crossfade of `overlap_duration_sec`
  5. Export the final mix to a .wav file
"""

import os
import numpy as np
from pydub import AudioSegment
from pydub.effects import normalize


def ms(seconds: float) -> int:
    """Convert seconds to integer milliseconds (pydub uses ms)."""
    return int(seconds * 1000)


def load_audio_segment(file_path: str) -> AudioSegment:
    """
    Load an audio file into a pydub AudioSegment.
    Supports .mp3 and .wav.
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".mp3":
        segment = AudioSegment.from_mp3(file_path)
    elif ext in (".wav", ".wave"):
        segment = AudioSegment.from_wav(file_path)
    else:
        # Attempt generic load
        segment = AudioSegment.from_file(file_path)
    return segment


def apply_fade(
    segment: AudioSegment,
    fade_in_ms: int = 0,
    fade_out_ms: int = 0,
) -> AudioSegment:
    """Apply fade in and/or fade out to a segment."""
    if fade_in_ms > 0:
        segment = segment.fade_in(fade_in_ms)
    if fade_out_ms > 0:
        segment = segment.fade_out(fade_out_ms)
    return segment


def normalize_loudness(segment: AudioSegment, target_dbfs: float = -14.0) -> AudioSegment:
    """
    Normalize a segment to a target dBFS level.
    This ensures both songs have comparable loudness before mixing.
    """
    delta = target_dbfs - segment.dBFS
    return segment.apply_gain(delta)


def mix_songs(
    file_a: str,
    file_b: str,
    transition_start_a_sec: float,
    transition_start_b_sec: float,
    overlap_duration_sec: float,
    output_path: str,
) -> str:
    """
    Core mixing function. Produces a crossfaded audio mix.

    Parameters
    ----------
    file_a                  : path to Song A
    file_b                  : path to Song B
    transition_start_a_sec  : time in Song A where crossfade begins
    transition_start_b_sec  : time in Song B where it enters
    overlap_duration_sec    : duration of the crossfade overlap
    output_path             : where to save the output .wav file

    Returns the output file path.
    """
    # --- Step 1: Load both songs ---
    seg_a = load_audio_segment(file_a)
    seg_b = load_audio_segment(file_b)

    # --- Step 2: Normalize loudness of both tracks ---
    seg_a = normalize_loudness(seg_a)
    seg_b = normalize_loudness(seg_b)

    # --- Step 3: Ensure mono compatibility → convert to stereo 44.1kHz ---
    seg_a = seg_a.set_frame_rate(44100).set_channels(2).set_sample_width(2)
    seg_b = seg_b.set_frame_rate(44100).set_channels(2).set_sample_width(2)

    # --- Step 4: Trim Song A up to (transition_start + overlap_duration) ---
    # Song A plays from its start through the beginning of the crossfade,
    # then fades out over overlap_duration_sec.
    end_a_ms = ms(transition_start_a_sec + overlap_duration_sec)
    end_a_ms = min(end_a_ms, len(seg_a))  # don't exceed track length

    part_a = seg_a[:end_a_ms]
    part_a = apply_fade(part_a, fade_out_ms=ms(overlap_duration_sec))

    # --- Step 5: Trim Song B starting from transition_start_b_sec ---
    # Song B fades in over overlap_duration_sec, then continues to its end.
    start_b_ms = ms(transition_start_b_sec)
    start_b_ms = max(0, min(start_b_ms, len(seg_b) - ms(overlap_duration_sec)))

    part_b = seg_b[start_b_ms:]
    part_b = apply_fade(part_b, fade_in_ms=ms(overlap_duration_sec))

    # --- Step 6: Overlay Song B on Song A at the transition point ---
    # The overlay starts at transition_start_a_sec in the Song A track.
    mix_start_ms = ms(transition_start_a_sec)
    mix_start_ms = min(mix_start_ms, len(part_a))

    # Combine: Song A is the base; overlay Song B starting at the transition
    final_mix = part_a.overlay(part_b, position=mix_start_ms)

    # If Song B is longer than the overlay region, append the rest of Song B
    # Calculate how much of Song B extends past the end of part_a
    b_end_in_mix_ms = mix_start_ms + len(part_b)
    if b_end_in_mix_ms > len(final_mix):
        # Append the tail of Song B that wasn't covered by the overlay
        tail_start_in_b = len(final_mix) - mix_start_ms
        if tail_start_in_b < len(part_b):
            tail_b = part_b[tail_start_in_b:]
            final_mix = final_mix + tail_b

    # --- Step 7: Apply a gentle master fade-out at the very end (last 3s) ---
    if len(final_mix) > ms(3):
        final_mix = final_mix.fade_out(ms(3))

    # --- Step 8: Export ---
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_mix.export(output_path, format="wav")

    return output_path


def get_mix_duration(output_path: str) -> float:
    """Return duration of the exported mix file in seconds."""
    seg = AudioSegment.from_wav(output_path)
    return len(seg) / 1000.0

"""
audio_analysis.py
-----------------
Rule-based audio analysis using librosa.
Extracts: BPM, beat timestamps, RMS energy, spectral centroid, chroma features.
"""

import librosa
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def load_audio(file_path: str, sr: int = 22050) -> tuple[np.ndarray, int]:
    """
    Load an audio file into a numpy array.
    Returns (audio_array, sample_rate).
    """
    try:
        y, sr = librosa.load(file_path, sr=sr, mono=True)
        return y, sr
    except Exception as e:
        raise ValueError(f"Could not load audio file '{file_path}': {e}")


def extract_bpm_and_beats(y: np.ndarray, sr: int) -> tuple[float, np.ndarray]:
    """
    Estimate tempo (BPM) and beat timestamps from audio.
    Returns (bpm, beat_times_in_seconds).
    """
    # Use librosa's beat tracker — returns tempo and beat frame indices
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    bpm = float(tempo) if np.isscalar(tempo) else float(tempo[0])
    return bpm, beat_times


def extract_rms_energy(y: np.ndarray, sr: int, hop_length: int = 512) -> np.ndarray:
    """
    Compute frame-level RMS (root mean square) energy.
    Higher RMS = louder / more energetic section.
    Returns array of RMS values aligned to time frames.
    """
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    return rms


def extract_spectral_centroid(y: np.ndarray, sr: int, hop_length: int = 512) -> np.ndarray:
    """
    Compute spectral centroid over time (center of mass of frequency spectrum).
    Higher value = brighter/harsher sound. Useful for detecting drops vs. breakdowns.
    Returns array of centroid values (Hz).
    """
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
    return centroid


def extract_chroma_features(y: np.ndarray, sr: int, hop_length: int = 512) -> np.ndarray:
    """
    Compute chromagram (12-dimensional pitch class representation over time).
    Useful for harmonic compatibility between songs.
    Returns shape (12, n_frames).
    """
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    return chroma


def get_rms_at_time(rms: np.ndarray, time_sec: float, sr: int, hop_length: int = 512) -> float:
    """
    Get mean RMS energy in a 2-second window centered around a given time.
    Used to evaluate the energy level at a candidate transition point.
    """
    frame = librosa.time_to_frames(time_sec, sr=sr, hop_length=hop_length)
    window = 2  # frames to average (±1 sec)
    start = max(0, frame - window)
    end = min(len(rms), frame + window)
    return float(np.mean(rms[start:end]))


def get_rms_slope(rms: np.ndarray, time_sec: float, sr: int, hop_length: int = 512) -> float:
    """
    Estimate the slope (trend) of RMS energy around a transition point.
    Negative slope = energy is dropping (good for song A exit).
    Positive slope = energy is rising (good for song B entry).
    """
    frame = librosa.time_to_frames(time_sec, sr=sr, hop_length=hop_length)
    window = 4
    start = max(0, frame - window)
    end = min(len(rms), frame + window)
    segment = rms[start:end]
    if len(segment) < 2:
        return 0.0
    x = np.arange(len(segment), dtype=float)
    slope = float(np.polyfit(x, segment, 1)[0])
    return slope


def get_chroma_at_time(chroma: np.ndarray, time_sec: float, sr: int, hop_length: int = 512) -> np.ndarray:
    """
    Extract the mean chroma vector in a 2-second window around a time point.
    Returns a 12-dim vector representing harmonic content.
    """
    frame = librosa.time_to_frames(time_sec, sr=sr, hop_length=hop_length)
    window = 2
    start = max(0, frame - window)
    end = min(chroma.shape[1], frame + window)
    return np.mean(chroma[:, start:end], axis=1)


def get_spectral_centroid_at_time(centroid: np.ndarray, time_sec: float, sr: int, hop_length: int = 512) -> float:
    """
    Get mean spectral centroid in a 2-second window around a time point.
    """
    frame = librosa.time_to_frames(time_sec, sr=sr, hop_length=hop_length)
    window = 2
    start = max(0, frame - window)
    end = min(len(centroid), frame + window)
    return float(np.mean(centroid[start:end]))


def analyze_song(file_path: str) -> dict:
    """
    Full analysis pipeline for a single song.
    Returns a dictionary with all extracted features.
    """
    y, sr = load_audio(file_path)
    bpm, beat_times = extract_bpm_and_beats(y, sr)
    rms = extract_rms_energy(y, sr)
    centroid = extract_spectral_centroid(y, sr)
    chroma = extract_chroma_features(y, sr)
    duration = librosa.get_duration(y=y, sr=sr)

    return {
        "y": y,
        "sr": sr,
        "bpm": bpm,
        "beat_times": beat_times,
        "rms": rms,
        "spectral_centroid": centroid,
        "chroma": chroma,
        "duration": duration,
    }

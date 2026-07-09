"""
audio_processing.py

Handles low-level audio I/O operations: loading, validating, and preparing
waveform data for feature extraction and visualization. Also contains
helper functions for the RAVDESS filename-based label parsing and for
generating waveform / MFCC plots used in the Streamlit UI.
"""

import os
import io
import numpy as np
import librosa
import librosa.display
import soundfile as sf
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for Streamlit/server use
import matplotlib.pyplot as plt


# RAVDESS emotion code -> human readable label
# Filename format: modality-vocal_channel-emotion-intensity-statement-repetition-actor.wav
# Example: 03-01-06-01-02-01-12.wav -> emotion code "06" = fearful
RAVDESS_EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}

# Emoji shown in the Streamlit UI for each emotion
EMOTION_EMOJI_MAP = {
    "neutral": "😐",
    "calm": "😌",
    "happy": "😄",
    "sad": "😢",
    "angry": "😠",
    "fear": "😨",
    "disgust": "🤢",
    "surprise": "😲",
}


def parse_emotion_from_filename(filename: str) -> str:
    """
    Extract the emotion label from a RAVDESS-formatted filename.

    Parameters
    ----------
    filename : str
        The base filename, e.g. "03-01-06-01-02-01-12.wav"

    Returns
    -------
    str
        Human readable emotion label, e.g. "fear".

    Raises
    ------
    ValueError
        If the filename does not follow the expected RAVDESS convention.
    """
    base = os.path.basename(filename)
    name_no_ext = os.path.splitext(base)[0]
    parts = name_no_ext.split("-")

    if len(parts) < 3:
        raise ValueError(f"Filename '{filename}' does not match RAVDESS naming convention.")

    emotion_code = parts[2]

    if emotion_code not in RAVDESS_EMOTION_MAP:
        raise ValueError(f"Unknown emotion code '{emotion_code}' in filename '{filename}'.")

    return RAVDESS_EMOTION_MAP[emotion_code]


def load_audio_bytes(audio_bytes: bytes, sample_rate: int = 22050):
    """
    Load audio from raw bytes (e.g. an uploaded Streamlit file) into a
    numpy waveform array.

    Parameters
    ----------
    audio_bytes : bytes
        Raw audio file content.
    sample_rate : int
        Target sample rate for resampling.

    Returns
    -------
    tuple(np.ndarray, int)
        The waveform array and the sample rate it was loaded at.
    """
    try:
        with io.BytesIO(audio_bytes) as buffer:
            audio, sr = sf.read(buffer, dtype="float32", always_2d=False)

        # Convert stereo to mono if necessary
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Resample if the source sample rate does not match target
        if sr != sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
            sr = sample_rate

        return audio, sr

    except Exception as exc:
        raise RuntimeError(f"Could not read uploaded audio file: {exc}") from exc


def plot_waveform(audio: np.ndarray, sr: int):
    """
    Generate a waveform plot for the given audio signal.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 3))
    librosa.display.waveshow(audio, sr=sr, ax=ax, color="#00C9A7")
    ax.set_title("Waveform", color="white")
    ax.set_xlabel("Time (s)", color="white")
    ax.set_ylabel("Amplitude", color="white")
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")
    fig.tight_layout()
    return fig


def plot_mfcc(audio: np.ndarray, sr: int, n_mfcc: int = 40):
    """
    Generate an MFCC heatmap plot for the given audio signal.

    Returns
    -------
    matplotlib.figure.Figure
    """
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)

    fig, ax = plt.subplots(figsize=(8, 3))
    img = librosa.display.specshow(mfcc, x_axis="time", sr=sr, ax=ax, cmap="viridis")
    ax.set_title("MFCC", color="white")
    fig.colorbar(img, ax=ax)
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")
    fig.tight_layout()
    return fig


def validate_audio_file(filename: str) -> bool:
    """
    Basic validation to ensure the uploaded file has a supported extension.
    """
    allowed_extensions = (".wav", ".mp3", ".ogg", ".flac", ".m4a")
    return filename.lower().endswith(allowed_extensions)

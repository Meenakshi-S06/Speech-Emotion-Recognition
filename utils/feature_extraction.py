"""
feature_extraction.py

Handles extraction of acoustic features from speech audio signals.
Combines MFCC, Delta MFCC, Delta-Delta MFCC, Chroma, Mel Spectrogram,
Zero Crossing Rate, RMS Energy, and Spectral Centroid into a single
fixed-length feature vector suitable for feeding into a CNN classifier.
"""

import numpy as np
import librosa


# Number of MFCC coefficients to extract
N_MFCC = 40

# Target sample rate used across the whole project
SAMPLE_RATE = 22050


def _safe_mean(feature_matrix: np.ndarray) -> np.ndarray:
    """
    Collapse a (n_features, n_frames) matrix into a (n_features,) vector
    by averaging across time frames. Using the mean keeps the final
    feature vector a fixed length regardless of audio duration.
    """
    return np.mean(feature_matrix, axis=1)


def extract_features(file_path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract a combined acoustic feature vector from an audio file.

    Parameters
    ----------
    file_path : str
        Path to the .wav audio file.
    sample_rate : int
        Target sample rate to resample the audio to.

    Returns
    -------
    np.ndarray
        1D feature vector combining all extracted features.

    Raises
    ------
    RuntimeError
        If the audio file cannot be loaded or processed.
    """
    try:
        # Load audio file, resample to a consistent sample rate, mono channel
        audio, sr = librosa.load(file_path, sr=sample_rate, mono=True)

        # Trim leading/trailing silence to reduce noise in features
        audio, _ = librosa.effects.trim(audio, top_db=25)

        # Guard against completely silent / empty clips
        if audio.size == 0:
            raise RuntimeError("Loaded audio is empty after trimming silence.")

        feature_list = []

        # 1. MFCC (40 coefficients)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        feature_list.append(_safe_mean(mfcc))

        # 2. Delta MFCC (first derivative - captures temporal dynamics)
        delta_mfcc = librosa.feature.delta(mfcc)
        feature_list.append(_safe_mean(delta_mfcc))

        # 3. Delta-Delta MFCC (second derivative - acceleration of change)
        delta2_mfcc = librosa.feature.delta(mfcc, order=2)
        feature_list.append(_safe_mean(delta2_mfcc))

        # 4. Chroma feature (pitch class energy distribution)
        stft = np.abs(librosa.stft(audio))
        chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
        feature_list.append(_safe_mean(chroma))

        # 5. Mel Spectrogram (perceptually scaled spectral energy)
        mel = librosa.feature.melspectrogram(y=audio, sr=sr)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        feature_list.append(_safe_mean(mel_db))

        # 6. Zero Crossing Rate (how often the signal changes sign - noisiness)
        zcr = librosa.feature.zero_crossing_rate(audio)
        feature_list.append(_safe_mean(zcr))

        # 7. RMS Energy (loudness / energy of the signal)
        rms = librosa.feature.rms(y=audio)
        feature_list.append(_safe_mean(rms))

        # 8. Spectral Centroid (brightness of the sound)
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        feature_list.append(_safe_mean(spectral_centroid))

        # Concatenate everything into one flat feature vector
        combined_features = np.concatenate(feature_list)

        return combined_features.astype(np.float32)

    except Exception as exc:
        raise RuntimeError(f"Failed to extract features from '{file_path}': {exc}") from exc


def get_feature_vector_length() -> int:
    """
    Utility to compute the expected length of the combined feature vector.
    Useful for building the CNN input shape without hardcoding numbers.

    Feature breakdown:
        MFCC            -> 40
        Delta MFCC      -> 40
        Delta-Delta MFCC-> 40
        Chroma          -> 12
        Mel Spectrogram -> 128
        ZCR             -> 1
        RMS             -> 1
        Spectral Centroid -> 1
    Total = 263
    """
    return N_MFCC + N_MFCC + N_MFCC + 12 + 128 + 1 + 1 + 1

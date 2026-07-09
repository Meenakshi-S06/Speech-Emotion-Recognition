"""
predict.py

Command-line tool to predict the emotion of a single speech audio file
using the trained model, label encoder, and feature scaler saved by
train.py.

Usage
-----
    python predict.py --file path/to/audio.wav
"""

import os
import sys
import argparse

import numpy as np
import joblib
import tensorflow as tf

from utils.feature_extraction import extract_features
from utils.audio_processing import EMOTION_EMOJI_MAP


MODEL_PATH = os.path.join("models", "emotion_model.keras")
ENCODER_PATH = os.path.join("models", "label_encoder.pkl")
SCALER_PATH = os.path.join("models", "scaler.pkl")


def load_artifacts(model_path: str = MODEL_PATH, encoder_path: str = ENCODER_PATH,
                    scaler_path: str = SCALER_PATH):
    """
    Load the trained Keras model, label encoder, and feature scaler from disk.

    Raises
    ------
    FileNotFoundError
        If any of the required artifact files are missing.
    """
    missing = [p for p in [model_path, encoder_path, scaler_path] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"Missing required artifact(s): {missing}. "
            "Please run train.py first to generate the model, encoder, and scaler."
        )

    model = tf.keras.models.load_model(model_path)
    label_encoder = joblib.load(encoder_path)
    scaler = joblib.load(scaler_path)

    return model, label_encoder, scaler


def predict_emotion(file_path: str, model=None, label_encoder=None, scaler=None) -> dict:
    """
    Predict the emotion of a given audio file.

    Parameters
    ----------
    file_path : str
        Path to a .wav (or other supported) audio file.
    model, label_encoder, scaler : optional
        Pre-loaded artifacts. If not provided, they are loaded from disk.

    Returns
    -------
    dict
        {
            "emotion": str,
            "emoji": str,
            "confidence": float,          # 0-100
            "all_probabilities": dict     # emotion -> probability (0-100)
        }
    """
    if model is None or label_encoder is None or scaler is None:
        model, label_encoder, scaler = load_artifacts()

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    # Extract raw features, then scale using the SAME scaler fit during training
    features = extract_features(file_path)
    features_scaled = scaler.transform(features.reshape(1, -1))
    features_reshaped = features_scaled.reshape(1, features_scaled.shape[1], 1)

    probabilities = model.predict(features_reshaped, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_label = label_encoder.inverse_transform([predicted_index])[0]
    confidence = float(probabilities[predicted_index]) * 100.0

    all_probs = {
        label_encoder.inverse_transform([i])[0]: float(prob) * 100.0
        for i, prob in enumerate(probabilities)
    }

    return {
        "emotion": predicted_label,
        "emoji": EMOTION_EMOJI_MAP.get(predicted_label, "🎧"),
        "confidence": round(confidence, 2),
        "all_probabilities": {k: round(v, 2) for k, v in all_probs.items()},
    }


def main():
    parser = argparse.ArgumentParser(description="Predict emotion from a speech audio file.")
    parser.add_argument("--file", type=str, required=True, help="Path to the audio file (.wav)")
    args = parser.parse_args()

    try:
        result = predict_emotion(args.file)

        print("\n===== Speech Emotion Recognition - Prediction =====")
        print(f"File            : {args.file}")
        print(f"Predicted Emotion: {result['emotion'].upper()} {result['emoji']}")
        print(f"Confidence       : {result['confidence']}%")
        print("\nProbability breakdown:")
        for emotion, prob in sorted(result["all_probabilities"].items(), key=lambda x: -x[1]):
            print(f"  {emotion:<10}: {prob:>6.2f}%")
        print("====================================================\n")

    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

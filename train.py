"""
train.py

End-to-end training pipeline for the Speech Emotion Recognition project.

Steps performed:
    1. Recursively scan the dataset/ directory for RAVDESS .wav files.
    2. Parse the emotion label from each filename.
    3. Extract combined acoustic features (MFCC, Delta, Delta-Delta,
       Chroma, Mel Spectrogram, ZCR, RMS, Spectral Centroid) for every file.
    4. Normalize features and encode labels.
    5. Split into train/validation/test sets.
    6. Build and train a 1D-CNN classifier with Batch Normalization,
       Dropout, EarlyStopping, ModelCheckpoint, and TensorBoard logging.
    7. Evaluate on the held-out test set and print a classification report
       and confusion matrix.
    8. Save the trained model (.keras), the label encoder (.pkl), and the
       feature scaler (.pkl) to the models/ directory.

Usage
-----
    python train.py --dataset dataset --epochs 100 --batch_size 32
"""

import os
import argparse
import datetime
import glob
import sys

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers, utils as keras_utils

from utils.feature_extraction import extract_features, get_feature_vector_length
from utils.audio_processing import parse_emotion_from_filename


# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def build_dataset(dataset_dir: str) -> pd.DataFrame:
    """
    Walk the dataset directory, extract features and labels for every
    .wav file found (including files inside Actor_XX subfolders, which is
    how RAVDESS ships its archive).

    Returns
    -------
    pd.DataFrame
        Columns: ['file_path', 'emotion', 'features']
    """
    wav_files = glob.glob(os.path.join(dataset_dir, "**", "*.wav"), recursive=True)

    if len(wav_files) == 0:
        raise FileNotFoundError(
            f"No .wav files found under '{dataset_dir}'. "
            "Please download the RAVDESS dataset and place it inside the dataset/ folder. "
            "See README.md for instructions."
        )

    print(f"[INFO] Found {len(wav_files)} audio files. Extracting features...")

    records = []
    for idx, file_path in enumerate(wav_files, start=1):
        try:
            emotion = parse_emotion_from_filename(file_path)
            features = extract_features(file_path)
            records.append({"file_path": file_path, "emotion": emotion, "features": features})
        except Exception as exc:
            print(f"[WARN] Skipping '{file_path}': {exc}")

        if idx % 50 == 0 or idx == len(wav_files):
            print(f"[INFO] Processed {idx}/{len(wav_files)} files")

    if len(records) == 0:
        raise RuntimeError("Feature extraction failed for every file. Check dataset integrity.")

    return pd.DataFrame(records)


def build_cnn_model(input_shape: tuple, num_classes: int) -> tf.keras.Model:
    """
    Build a 1D-CNN architecture for emotion classification from the
    flattened acoustic feature vector.

    The feature vector is reshaped into (features, 1) so that Conv1D
    layers can learn local patterns across the feature dimension.
    """
    model = models.Sequential(name="SER_CNN")

    model.add(layers.Input(shape=input_shape))

    # Convolutional Block 1
    model.add(layers.Conv1D(256, kernel_size=5, padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling1D(pool_size=2))
    model.add(layers.Dropout(0.3))

    # Convolutional Block 2
    model.add(layers.Conv1D(128, kernel_size=5, padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling1D(pool_size=2))
    model.add(layers.Dropout(0.3))

    # Convolutional Block 3
    model.add(layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling1D(pool_size=2))
    model.add(layers.Dropout(0.3))

    # Fully Connected Head
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.4))

    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.3))

    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def plot_training_history(history, output_dir: str):
    """
    Save accuracy and loss curves for training and validation sets.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history.history["accuracy"], label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Validation Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    save_path = os.path.join(output_dir, "training_history.png")
    fig.savefig(save_path)
    print(f"[INFO] Training curves saved to {save_path}")
    plt.close(fig)


def plot_confusion(y_true, y_pred, class_names, output_dir: str):
    """
    Save a confusion matrix heatmap comparing true vs predicted labels.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    save_path = os.path.join(output_dir, "confusion_matrix.png")
    fig.savefig(save_path)
    print(f"[INFO] Confusion matrix saved to {save_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train the Speech Emotion Recognition model.")
    parser.add_argument("--dataset", type=str, default="dataset", help="Path to dataset directory")
    parser.add_argument("--models_dir", type=str, default="models", help="Where to save model artifacts")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size")
    parser.add_argument("--test_size", type=float, default=0.15, help="Fraction of data for the test set")
    parser.add_argument("--val_size", type=float, default=0.15, help="Fraction of data for the validation set")
    args = parser.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Build dataset (features + labels)
    # ------------------------------------------------------------------
    df = build_dataset(args.dataset)
    print(f"[INFO] Emotion distribution:\n{df['emotion'].value_counts()}")

    X = np.stack(df["features"].values)
    y_raw = df["emotion"].values

    expected_len = get_feature_vector_length()
    if X.shape[1] != expected_len:
        print(f"[WARN] Feature length {X.shape[1]} does not match expected {expected_len}. Continuing anyway.")

    # ------------------------------------------------------------------
    # 2. Encode labels
    # ------------------------------------------------------------------
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)
    num_classes = len(label_encoder.classes_)
    print(f"[INFO] Classes found: {list(label_encoder.classes_)}")

    y_categorical = keras_utils.to_categorical(y_encoded, num_classes=num_classes)

    # ------------------------------------------------------------------
    # 3. Normalize features
    # ------------------------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ------------------------------------------------------------------
    # 4. Train / validation / test split (stratified to preserve class balance)
    # ------------------------------------------------------------------
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y_categorical, test_size=(args.test_size + args.val_size),
        stratify=y_encoded, random_state=SEED
    )

    relative_test_size = args.test_size / (args.test_size + args.val_size)
    temp_labels = np.argmax(y_temp, axis=1)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_size,
        stratify=temp_labels, random_state=SEED
    )

    print(f"[INFO] Train samples: {X_train.shape[0]}, Val samples: {X_val.shape[0]}, Test samples: {X_test.shape[0]}")

    # Reshape for Conv1D: (samples, features, 1)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    # ------------------------------------------------------------------
    # 5. Handle class imbalance
    # ------------------------------------------------------------------
    y_train_labels = np.argmax(y_train, axis=1)
    class_weights_array = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train_labels), y=y_train_labels
    )
    class_weights = {i: w for i, w in enumerate(class_weights_array)}
    print(f"[INFO] Class weights: {class_weights}")

    # ------------------------------------------------------------------
    # 6. Build model
    # ------------------------------------------------------------------
    model = build_cnn_model(input_shape=(X_train.shape[1], 1), num_classes=num_classes)
    model.summary()

    # ------------------------------------------------------------------
    # 7. Callbacks: EarlyStopping, ModelCheckpoint, TensorBoard, LR reduction
    # ------------------------------------------------------------------
    best_model_path = os.path.join(args.models_dir, "emotion_model.keras")
    log_dir = os.path.join("logs", "fit", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))

    callback_list = [
        callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint(best_model_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6, verbose=1),
        callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1),
    ]

    # ------------------------------------------------------------------
    # 8. Train
    # ------------------------------------------------------------------
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callback_list,
        verbose=1,
    )

    # ------------------------------------------------------------------
    # 9. Evaluate on test set
    # ------------------------------------------------------------------
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"[RESULT] Test Loss: {test_loss:.4f} | Test Accuracy: {test_accuracy:.4f}")

    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    print("\n[RESULT] Classification Report:\n")
    print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))

    # ------------------------------------------------------------------
    # 10. Save plots
    # ------------------------------------------------------------------
    plot_training_history(history, args.models_dir)
    plot_confusion(y_true, y_pred, label_encoder.classes_, args.models_dir)

    # ------------------------------------------------------------------
    # 11. Save artifacts: model, label encoder, scaler
    # ------------------------------------------------------------------
    model.save(best_model_path)  # ensures final save even if checkpoint didn't trigger
    joblib.dump(label_encoder, os.path.join(args.models_dir, "label_encoder.pkl"))
    joblib.dump(scaler, os.path.join(args.models_dir, "scaler.pkl"))

    print(f"[SUCCESS] Model saved to {best_model_path}")
    print(f"[SUCCESS] Label encoder saved to {os.path.join(args.models_dir, 'label_encoder.pkl')}")
    print(f"[SUCCESS] Scaler saved to {os.path.join(args.models_dir, 'scaler.pkl')}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] Training failed: {e}", file=sys.stderr)
        sys.exit(1)

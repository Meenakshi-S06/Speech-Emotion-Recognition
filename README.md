# 🎙️ Speech Emotion Recognition (SER)

An end-to-end deep learning application that detects human emotion
(Happy, Sad, Angry, Fear, Calm, Neutral, Surprise, Disgust) from speech
audio, using acoustic feature extraction (MFCC, Chroma, Mel Spectrogram
and more) and a 1D Convolutional Neural Network, wrapped in a modern
Streamlit web interface.

---

## 📁 Project Structure

```
SpeechEmotionRecognition/
│
├── dataset/                     # Place the RAVDESS dataset here
├── models/                      # Saved model, encoder, scaler, plots
├── utils/
│   ├── audio_processing.py      # Audio I/O, RAVDESS label parsing, plots
│   └── feature_extraction.py    # MFCC / Chroma / Mel / ZCR / RMS extraction
├── train.py                     # Training pipeline
├── predict.py                   # CLI prediction script
├── app.py                       # Streamlit web app
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Installation

1. **Clone / download this project** and move into the folder:

   ```bash
   cd SpeechEmotionRecognition
   ```

2. **Create a virtual environment** (recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   > Note: `librosa` requires `ffmpeg` for non-WAV formats. On Ubuntu/Debian:
   > `sudo apt-get install ffmpeg`. On macOS: `brew install ffmpeg`.

---

## 📦 Dataset Setup (RAVDESS)

1. Download the **RAVDESS Emotional Speech Audio** dataset from Zenodo:
   https://zenodo.org/record/1188976

2. Extract the archive. It will contain folders named `Actor_01` through
   `Actor_24`, each containing `.wav` files named like:

   ```
   03-01-06-01-02-01-12.wav
   ```

   The third number (`06` in this example) encodes the emotion:

   | Code | Emotion  |
   |------|----------|
   | 01   | neutral  |
   | 02   | calm     |
   | 03   | happy    |
   | 04   | sad      |
   | 05   | angry    |
   | 06   | fear     |
   | 07   | disgust  |
   | 08   | surprise |

3. Place all `Actor_XX` folders directly inside the `dataset/` directory:

   ```
   dataset/
   ├── Actor_01/
   │   ├── 03-01-01-01-01-01-01.wav
   │   └── ...
   ├── Actor_02/
   └── ...
   ```

   `train.py` recursively scans `dataset/` for `.wav` files, so nested
   subfolders are handled automatically.

---

## 🏋️ Training

Run the training script from the project root:

```bash
python train.py --dataset dataset --epochs 100 --batch_size 32
```

Optional arguments:

| Flag           | Default   | Description                             |
|----------------|-----------|------------------------------------------|
| `--dataset`    | `dataset` | Path to the dataset folder               |
| `--models_dir` | `models`  | Where to save model, encoder, and scaler |
| `--epochs`     | `100`     | Max training epochs (EarlyStopping used) |
| `--batch_size` | `32`      | Training batch size                      |
| `--test_size`  | `0.15`    | Fraction of data held out for testing    |
| `--val_size`   | `0.15`    | Fraction of data held out for validation |

During training you will see:
- Live per-epoch accuracy/loss and validation accuracy/loss in the console
- A final **classification report** (precision, recall, F1 per emotion)
- Saved plots: `models/training_history.png` and `models/confusion_matrix.png`
- TensorBoard logs under `logs/fit/` — view with `tensorboard --logdir logs/fit`

At the end, three files are saved to `models/`:
- `emotion_model.keras` — the trained CNN
- `label_encoder.pkl` — maps class indices back to emotion names
- `scaler.pkl` — the `StandardScaler` fit on training features (required at inference time)

---

## 🔮 Prediction (CLI)

Once a model is trained, predict the emotion of any audio file:

```bash
python predict.py --file path/to/your_audio.wav
```

Example output:

```
===== Speech Emotion Recognition - Prediction =====
File            : path/to/your_audio.wav
Predicted Emotion: HAPPY 😄
Confidence       : 91.42%

Probability breakdown:
  happy     :  91.42%
  surprise  :   4.10%
  neutral   :   2.05%
  ...
====================================================
```

---

## 🖥️ Running the Streamlit App

```bash
streamlit run app.py
```

Then open the URL shown in your terminal (usually `http://localhost:8501`).

**Features available in the app:**
- Upload an audio file (WAV/MP3/OGG/FLAC/M4A) or record directly via microphone
- Playback the audio in-browser
- View the waveform and MFCC heatmap
- Click **Predict Emotion** to run inference
- See the predicted emotion, emoji, and confidence bar
- View the full probability breakdown across all emotions
- Review prediction history in the sidebar for the current session
- Use **Reset Session** to clear history and start fresh

> If you see an error about missing model artifacts, run `train.py` first.

---

## 🖼️ Screenshots

_Add screenshots of the running app here once available:_

- `docs/screenshot_upload.png` — Upload & playback view
- `docs/screenshot_prediction.png` — Prediction result view
- `docs/screenshot_history.png` — Prediction history sidebar

---

## 🔧 Future Improvements

- Real-time streaming emotion detection from a live microphone feed
- Fine-tune on additional datasets (CREMA-D, TESS, SAVEE) for better generalization
- Experiment with spectrogram-based 2D CNN / CRNN / Transformer architectures
- Hyperparameter tuning via Keras Tuner or Optuna
- Data augmentation: pitch shifting, time stretching, noise injection
- Deploy as a REST API (FastAPI) alongside the Streamlit front end
- Multi-language emotion recognition support

---

## ⚠️ Disclaimer

This project is intended for **research and educational purposes only**.
It is not validated for clinical, diagnostic, or safety-critical use.

---

## 📜 License

This project is provided as-is for educational use. The RAVDESS dataset
has its own license terms — please review them on the official Zenodo page
before use.


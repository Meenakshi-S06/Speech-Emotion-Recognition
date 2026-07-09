"""
app.py

Streamlit web application for the Speech Emotion Recognition project.

Features:
    - Dark, modern themed UI
    - Upload audio (.wav, .mp3, .ogg, .flac, .m4a)
    - In-browser audio playback
    - Waveform and MFCC visualization
    - Emotion prediction with confidence score and emoji
    - Full probability breakdown chart
    - Prediction history table (persisted for the session)
    - Reset button
    - Graceful error handling if the model artifacts are missing

Run with:
    streamlit run app.py
"""

import os
import io
import datetime

import numpy as np
import pandas as pd
import streamlit as st

from utils.audio_processing import (
    load_audio_bytes,
    plot_waveform,
    plot_mfcc,
    validate_audio_file,
    EMOTION_EMOJI_MAP,
)
from predict import load_artifacts, predict_emotion, MODEL_PATH, ENCODER_PATH, SCALER_PATH


# ----------------------------------------------------------------------
# Page configuration
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# Custom dark theme styling
# ----------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00C9A7, #845EC2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .subtitle {
        color: #B0B0B0;
        font-size: 1.05rem;
        margin-top: 0px;
    }
    .result-card {
        background: linear-gradient(135deg, #1a1c24, #23262f);
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        border: 1px solid #2f333d;
    }
    .emotion-emoji {
        font-size: 4.5rem;
    }
    .emotion-label {
        font-size: 1.8rem;
        font-weight: 700;
        color: #00C9A7;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .confidence-text {
        font-size: 1.1rem;
        color: #B0B0B0;
    }
    section[data-testid="stSidebar"] {
        background-color: #14161c;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Session state initialization
# ----------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: timestamp, filename, emotion, confidence

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_audio" not in st.session_state:
    st.session_state.last_audio = None


# ----------------------------------------------------------------------
# Cached artifact loading
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_model_artifacts():
    """Load and cache the trained model, label encoder, and scaler."""
    return load_artifacts()


def artifacts_available() -> bool:
    return os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH) and os.path.exists(SCALER_PATH)


# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown('<p class="main-title">🎙️ Speech Emotion Recognition</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Upload a speech clip and let a CNN deep learning model detect the '
    'underlying human emotion — Happy, Sad, Angry, Fear, Calm, Neutral, Surprise, or Disgust.</p>',
    unsafe_allow_html=True,
)
st.write("")

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Controls")

    if st.button("🔄 Reset Session", use_container_width=True):
        st.session_state.history = []
        st.session_state.last_result = None
        st.session_state.last_audio = None
        st.rerun()

    st.markdown("---")
    st.subheader("📜 Prediction History")
    if len(st.session_state.history) == 0:
        st.caption("No predictions yet. Upload an audio file to get started.")
    else:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.caption("Built with TensorFlow, Librosa & Streamlit")


# ----------------------------------------------------------------------
# Guard: check that trained model artifacts exist
# ----------------------------------------------------------------------
if not artifacts_available():
    st.error(
        "⚠️ Model artifacts not found. Please train the model first by running:\n\n"
        "`python train.py --dataset dataset`\n\n"
        "This will generate `models/emotion_model.keras`, `models/label_encoder.pkl`, "
        "and `models/scaler.pkl`."
    )
    st.stop()

try:
    model, label_encoder, scaler = _load_model_artifacts()
except Exception as e:
    st.error(f"⚠️ Failed to load model artifacts: {e}")
    st.stop()


# ----------------------------------------------------------------------
# Audio input section
# ----------------------------------------------------------------------
col_upload, col_mic = st.columns([2, 1])

with col_upload:
    st.subheader("📤 Upload Audio")
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "ogg", "flac", "m4a"],
        help="Supported formats: WAV, MP3, OGG, FLAC, M4A",
    )

with col_mic:
    st.subheader("🎤 Record Audio")
    mic_audio = st.audio_input("Record a short speech clip")

# Determine which audio source to use (uploaded file takes priority if both present)
audio_bytes = None
audio_filename = None

if uploaded_file is not None:
    if not validate_audio_file(uploaded_file.name):
        st.error("Unsupported file type. Please upload a .wav, .mp3, .ogg, .flac, or .m4a file.")
    else:
        audio_bytes = uploaded_file.read()
        audio_filename = uploaded_file.name
elif mic_audio is not None:
    audio_bytes = mic_audio.read()
    audio_filename = f"microphone_recording_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"

# ----------------------------------------------------------------------
# Process audio and run prediction
# ----------------------------------------------------------------------
if audio_bytes is not None:
    st.markdown("---")
    st.subheader("🔊 Audio Playback")
    st.audio(audio_bytes)

    try:
        waveform, sr = load_audio_bytes(audio_bytes)

        col_wave, col_mfcc = st.columns(2)
        with col_wave:
            st.pyplot(plot_waveform(waveform, sr), use_container_width=True)
        with col_mfcc:
            st.pyplot(plot_mfcc(waveform, sr), use_container_width=True)

        if st.button("🔮 Predict Emotion", type="primary", use_container_width=True):
            with st.spinner("Analyzing speech patterns..."):
                # Save bytes to a temporary file since feature extraction reads from disk
                temp_path = os.path.join("dataset", "_temp_prediction_audio.wav")
                os.makedirs("dataset", exist_ok=True)
                with open(temp_path, "wb") as f:
                    f.write(audio_bytes)

                try:
                    result = predict_emotion(temp_path, model=model, label_encoder=label_encoder, scaler=scaler)
                finally:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

                st.session_state.last_result = result
                st.session_state.history.append({
                    "Time": datetime.datetime.now().strftime("%H:%M:%S"),
                    "File": audio_filename,
                    "Emotion": f"{result['emotion']} {result['emoji']}",
                    "Confidence (%)": result["confidence"],
                })

    except Exception as e:
        st.error(f"⚠️ Error processing audio: {e}")

# ----------------------------------------------------------------------
# Display prediction result
# ----------------------------------------------------------------------
if st.session_state.last_result is not None:
    result = st.session_state.last_result
    st.markdown("---")
    st.subheader("🎯 Prediction Result")

    col_result, col_chart = st.columns([1, 2])

    with col_result:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="emotion-emoji">{result['emoji']}</div>
                <div class="emotion-label">{result['emotion']}</div>
                <div class="confidence-text">Confidence: {result['confidence']}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(int(result["confidence"]), 100))

    with col_chart:
        st.markdown("**Probability Breakdown (all emotions)**")
        probs_df = pd.DataFrame(
            list(result["all_probabilities"].items()), columns=["Emotion", "Probability (%)"]
        ).sort_values("Probability (%)", ascending=False)
        st.bar_chart(probs_df.set_index("Emotion"))

# ----------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------
st.markdown("---")
st.caption(
    "⚠️ This tool is for research and educational purposes only and should not be used "
    "for clinical or diagnostic decisions."
)

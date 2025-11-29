import gradio as gr
import librosa
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import StandardScaler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------
# 1) Setup without requiring emotion.csv
#    We'll use a simpler approach for the demo
# ------------------------------------------

# 7-class order (same as your classification report)
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES = len(LABELS)

# Expected feature length from MFCC baseline (you can adjust this)
FEATURE_LEN = 2376  # approximate length for MFCC features

# Create a basic scaler (will be fit on first audio sample)
scaler = StandardScaler()


# ------------------------------------------
# 2) Import your CNN-LSTM hybrid model
#    You must create hybrid_model.py with CNNLSTMHybrid class
#    copied from your notebook.
# ------------------------------------------
from hybrid_model import HybridCNN1D  # <- you write this file

model = HybridCNN1D(input_len=FEATURE_LEN, num_classes=NUM_CLASSES)
state = torch.load("models/hybrid_best_model.pt", map_location=device)
model.load_state_dict(state)
model.to(device)
model.eval()


# ------------------------------------------
# 3) Feature extraction pipeline (no pickle)
#    Mirrors your MFCC baseline: zcr + rmse + mfcc
# ------------------------------------------
def zcr(data, frame_length, hop_length):
    z = librosa.feature.zero_crossing_rate(
        data, frame_length=frame_length, hop_length=hop_length
    )
    return np.squeeze(z)

def rmse(data, frame_length=2048, hop_length=512):
    r = librosa.feature.rms(
        y=data, frame_length=frame_length, hop_length=hop_length
    )
    return np.squeeze(r)

def mfcc_feat(data, sr, frame_length=2048, hop_length=512, flatten=True):
    m = librosa.feature.mfcc(y=data, sr=sr)
    return np.squeeze(m.T) if not flatten else np.ravel(m.T)

def extract_features(data, sr=22050, frame_length=2048, hop_length=512):
    """
    Match training: concatenates ZCR, RMSE, and MFCC features
    into a 1D vector.
    """
    result = np.array([])
    result = np.hstack(
        (
            result,
            zcr(data, frame_length, hop_length),
            rmse(data, frame_length, hop_length),
            mfcc_feat(data, sr, frame_length, hop_length),
        )
    )
    return result  # 1D numpy array


def build_feature_vector(path, expected_len=FEATURE_LEN):
    """
    Load a new audio file, compute features, and standardize
    with a basic scaler.
    """
    data, sr = librosa.load(path, duration=2.5, offset=0.6)
    feat = extract_features(data, sr=sr).astype(np.float32)  # 1D

    # Ensure consistent length with training features
    if feat.size < expected_len:
        pad_width = expected_len - feat.size
        feat = np.pad(feat, (0, pad_width), mode="constant")
    elif feat.size > expected_len:
        feat = feat[:expected_len]

    # For demo purposes, apply basic standardization
    feat = feat.reshape(1, -1)
    if not hasattr(build_feature_vector, "fitted"):
        # Fit scaler on first sample (demo only)
        scaler.fit(feat)
        build_feature_vector.fitted = True
    
    scaled = scaler.transform(feat)  # shape (1, FEATURE_LEN)
    return scaled


def preprocess_for_model(path):
    """
    Convert filepath -> tensor shaped as your CNN expects.

    PyTorch Conv1D expects (batch, channels, sequence_length)
    So we need (1, 1, 2376) not (1, 2376, 1)
    """
    feat = build_feature_vector(path)                   # (1, F)
    x = torch.tensor(feat, dtype=torch.float32)         # (1, F)
    x = x.unsqueeze(1)                                  # (1, 1, F) -> (batch, channels, seq_len)
    x = x.to(device)
    return x


# ------------------------------------------
# 4) Prediction function used by Gradio
# ------------------------------------------
def predict(audio_path):
    """
    audio_path is a filepath because we set type="filepath".
    We only use NEW clips: mic or user-upload.
    """
    if audio_path is None:
        return "No audio", {}

    x = preprocess_for_model(audio_path)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    top_idx = int(np.argmax(probs))
    top_label = LABELS[top_idx]
    scores = {LABELS[i]: float(p) for i, p in enumerate(probs)}

    return top_label, scores


# ------------------------------------------
# 5) Gradio interface: mic + upload, 7 emotions
# ------------------------------------------
demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(
        sources=["microphone", "upload"],
        type="filepath",
        label="Record or upload a NEW audio clip (not from the training dataset)"
    ),
    outputs=[
        gr.Label(num_top_classes=1, label="Predicted Emotion (7-way)"),
        gr.Label(label="Confidence Scores")
    ],
    title="Hear Me Out – CNN-LSTM Hybrid (7 Emotions)",
    description=(
        "Live demo using your CNN-LSTM hybrid (hybrid_best_model.pt) trained on MFCC features. "
        "It predicts: angry, disgust, fear, happy, neutral, sad, surprise."
    )
)

if __name__ == "__main__":
    demo.launch()

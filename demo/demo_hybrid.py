import gradio as gr
import librosa
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import StandardScaler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------
# 1) Load training features to rebuild scaler
#    emotion.csv: 65608 rows x 2377 columns
#    (2376 features + 'Emotions') from your MFCC baseline
# ------------------------------------------
EMOTION_CSV_PATH = "../kaggle/working/emotion.csv"  # adjust path if needed

Emotions_df = pd.read_csv(EMOTION_CSV_PATH).fillna(0)

# X: all feature columns, Y: label column
X_all = Emotions_df.iloc[:, :-1].values
y_all = Emotions_df["Emotions"].values

# Rebuild StandardScaler the same way you did in training
scaler = StandardScaler()
scaler.fit(X_all)  # fit ONLY once at startup

# 7-class order (same as your classification report)
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES = len(LABELS)

FEATURE_LEN = X_all.shape[1]  # should be 2376


# ------------------------------------------
# 2) Import your CNN-LSTM hybrid model
#    You must create hybrid_model.py with CNNLSTMHybrid class
#    copied from your notebook.
# ------------------------------------------
from hybrid_model import HybridCNN1D  # <- you write this file

model = HybridCNN1D(num_classes=NUM_CLASSES)
state = torch.load("hybrid_best_model.pt", map_location=device)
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
    with the scaler fit on emotion.csv.
    """
    data, sr = librosa.load(path, duration=2.5, offset=0.6)
    feat = extract_features(data, sr=sr).astype(np.float32)  # 1D

    # Ensure consistent length with training features
    if feat.size < expected_len:
        pad_width = expected_len - feat.size
        feat = np.pad(feat, (0, pad_width), mode="constant")
    elif feat.size > expected_len:
        feat = feat[:expected_len]

    # Scale with global scaler (same as training)
    scaled = scaler.transform(feat.reshape(1, -1))  # shape (1, FEATURE_LEN)
    return scaled


def preprocess_for_model(path):
    """
    Convert filepath -> tensor shaped as your CNN-LSTM expects.

    In Keras you used (batch, 2376, 1) for Conv1D.
    A typical PyTorch CNN-LSTM hybrid might expect:
        (batch, seq_len, feat_dim)  e.g. (1, 2376, 1)
    Adjust if your hybrid uses a different layout.
    """
    feat = build_feature_vector(path)                   # (1, F)
    x = torch.tensor(feat, dtype=torch.float32)         # (1, F)
    x = x.unsqueeze(-1)                                 # (1, F, 1) -> (batch, seq_len, feat_dim)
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

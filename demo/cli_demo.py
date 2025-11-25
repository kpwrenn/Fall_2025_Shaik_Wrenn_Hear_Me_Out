#!/usr/bin/env python3
"""
Command Line Emotion Recognition Demo
Simple CLI version for testing your emotion recognition model
"""

import torch
import torch.nn as nn
import numpy as np
import librosa
import argparse
import os
import sys

class HybridCNN1D(nn.Module):
    """CNN-LSTM Hybrid model architecture"""
    def __init__(self, input_len: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(1, 512, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.MaxPool1d(kernel_size=5, stride=2, padding=2),

            # Block 2
            nn.Conv1d(512, 512, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.MaxPool1d(kernel_size=5, stride=2, padding=2),
            nn.Dropout(0.2),

            # Block 3
            nn.Conv1d(512, 256, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.MaxPool1d(kernel_size=5, stride=2, padding=2),

            # Block 4
            nn.Conv1d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.MaxPool1d(kernel_size=5, stride=2, padding=2),
            nn.Dropout(0.2),
        )

        # Infer the flattened dimension dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_len)
            feat = self.features(dummy)
            flat_dim = feat.view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def extract_features(data, sr=22050, frame_length=2048, hop_length=512):
    """Extract audio features matching training pipeline"""
    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(data, frame_length=frame_length, hop_length=hop_length)
    zcr = np.squeeze(zcr)
    
    # Root Mean Square Energy
    rms = librosa.feature.rms(y=data, frame_length=frame_length, hop_length=hop_length)
    rms = np.squeeze(rms)
    
    # MFCC features
    mfcc = librosa.feature.mfcc(y=data, sr=sr, n_mfcc=13)
    mfcc = np.ravel(mfcc.T)
    
    # Combine features
    result = np.hstack((zcr, rms, mfcc))
    
    # Pad or truncate to target length
    target_length = 2376
    if len(result) < target_length:
        result = np.pad(result, (0, target_length - len(result)), 'constant')
    elif len(result) > target_length:
        result = result[:target_length]
    
    return result

def load_model(model_path=None):
    """Load the emotion recognition model"""
    device = torch.device("cpu")
    
    # Model parameters
    input_len = 2376
    num_classes = 7
    
    model = HybridCNN1D(input_len=input_len, num_classes=num_classes)
    
    # Try to find model file
    if model_path and os.path.exists(model_path):
        model_file = model_path
    else:
        # Search for available models
        model_files = [
            "../models/hybrid_best_model.pt",
            "../models/mel_best_model.pt", 
            "../models/mfcc_best_model.pt",
            "../models/mel3c_resnet_best_7cls.pt"
        ]
        
        model_file = None
        for mf in model_files:
            if os.path.exists(mf):
                model_file = mf
                break
    
    if not model_file or not os.path.exists(model_file):
        print("❌ No model file found!")
        print("Please ensure you have a trained model (.pt) in the models/ directory")
        return None, None
    
    try:
        state_dict = torch.load(model_file, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        print(f"✅ Loaded model: {model_file}")
        return model, device
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None

def predict_emotion(model, device, audio_path, duration=2.5, offset=0.6):
    """Predict emotion from audio file"""
    emotion_labels = [
        "Neutral", "Happy", "Sad", "Angry", 
        "Fearful", "Disgusted", "Surprised"
    ]
    
    try:
        # Load and preprocess audio
        data, sr = librosa.load(audio_path, duration=duration, offset=offset, sr=22050)
        features = extract_features(data, sr)
        
        # Convert to tensor
        features = torch.tensor(features.reshape(1, 1, -1), dtype=torch.float32)
        
        # Predict
        with torch.no_grad():
            features = features.to(device)
            outputs = model(features)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
        
        return emotion_labels[predicted_class], confidence, probabilities[0].cpu().numpy()
    
    except Exception as e:
        print(f"❌ Error processing audio: {e}")
        return None, None, None

def main():
    parser = argparse.ArgumentParser(description="Emotion Recognition from Voice")
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument("--model", help="Path to model file (optional)")
    parser.add_argument("--duration", type=float, default=2.5, help="Audio duration to analyze")
    parser.add_argument("--offset", type=float, default=0.6, help="Audio offset to start from")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show detailed probabilities")
    
    args = parser.parse_args()
    
    # Check if audio file exists
    if not os.path.exists(args.audio_file):
        print(f"❌ Audio file not found: {args.audio_file}")
        return 1
    
    # Load model
    print("Loading emotion recognition model...")
    model, device = load_model(args.model)
    if model is None:
        return 1
    
    # Predict emotion
    print(f"Analyzing audio: {args.audio_file}")
    emotion, confidence, probabilities = predict_emotion(
        model, device, args.audio_file, args.duration, args.offset
    )
    
    if emotion is None:
        return 1
    
    # Display results
    print("\n" + "="*50)
    print("🎭 EMOTION RECOGNITION RESULTS")
    print("="*50)
    print(f"🎯 Predicted Emotion: {emotion}")
    print(f"📊 Confidence: {confidence:.1%}")
    
    if args.verbose:
        print("\n📈 All Probabilities:")
        emotions = ["Neutral", "Happy", "Sad", "Angry", "Fearful", "Disgusted", "Surprised"]
        for i, (emo, prob) in enumerate(zip(emotions, probabilities)):
            bar = "█" * int(prob * 20)  # Simple progress bar
            print(f"  {emo:12}: {prob:6.1%} {bar}")
    
    print("="*50)
    return 0

if __name__ == "__main__":
    sys.exit(main())
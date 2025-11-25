#!/usr/bin/env python3
"""
Model Analysis Tool
Check if your model is overfitted and analyze confidence patterns
"""

import torch
import torch.nn as nn
import numpy as np
import librosa
import os
import glob

class HybridCNN1D(nn.Module):
    """CNN-LSTM Hybrid model architecture"""
    def __init__(self, input_len: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 512, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.MaxPool1d(kernel_size=5, stride=2, padding=2),
            nn.Conv1d(512, 512, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.MaxPool1d(kernel_size=5, stride=2, padding=2),
            nn.Dropout(0.2),
            nn.Conv1d(512, 256, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.MaxPool1d(kernel_size=5, stride=2, padding=2),
            nn.Conv1d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.MaxPool1d(kernel_size=5, stride=2, padding=2),
            nn.Dropout(0.2),
        )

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
    """Extract audio features"""
    zcr = librosa.feature.zero_crossing_rate(data, frame_length=frame_length, hop_length=hop_length)
    zcr = np.squeeze(zcr)
    
    rms = librosa.feature.rms(y=data, frame_length=frame_length, hop_length=hop_length)
    rms = np.squeeze(rms)
    
    mfcc = librosa.feature.mfcc(y=data, sr=sr, n_mfcc=13)
    mfcc = np.ravel(mfcc.T)
    
    result = np.hstack((zcr, rms, mfcc))
    
    target_length = 2376
    if len(result) < target_length:
        result = np.pad(result, (0, target_length - len(result)), 'constant')
    elif len(result) > target_length:
        result = result[:target_length]
    
    return result

def analyze_model_behavior():
    """Analyze model for signs of overfitting"""
    print("🔬 MODEL OVERFITTING ANALYSIS")
    print("=" * 50)
    
    # Load model
    device = torch.device("cpu")
    model = HybridCNN1D(input_len=2376, num_classes=7)
    emotion_labels = ["Neutral", "Happy", "Sad", "Angry", "Fearful", "Disgusted", "Surprised"]
    
    model_files = [
        "../models/hybrid_best_model.pt",
        "../models/mel_best_model.pt",
        "../models/mfcc_best_model.pt", 
        "../models/mel3c_resnet_best_7cls.pt"
    ]
    
    model_loaded = False
    for model_file in model_files:
        if os.path.exists(model_file):
            try:
                state_dict = torch.load(model_file, map_location=device)
                model.load_state_dict(state_dict)
                model.eval()
                model_loaded = True
                print(f"✅ Loaded: {model_file}")
                break
            except:
                continue
    
    if not model_loaded:
        print("❌ No model found!")
        return
    
    # Test with different types of audio
    test_scenarios = []
    
    # 1. Test with silence
    print("\n🔍 Testing edge cases:")
    silence = np.zeros(int(22050 * 2.5))
    features = extract_features(silence)
    features = torch.tensor(features.reshape(1, 1, -1), dtype=torch.float32)
    
    with torch.no_grad():
        outputs = model(features)
        probs = torch.softmax(outputs, dim=1)
        max_conf = probs.max().item()
        pred_emotion = emotion_labels[probs.argmax().item()]
    
    print(f"   Silence: {pred_emotion} ({max_conf:.1%})")
    test_scenarios.append(("Silence", max_conf))
    
    # 2. Test with noise
    noise = np.random.normal(0, 0.1, int(22050 * 2.5))
    features = extract_features(noise)
    features = torch.tensor(features.reshape(1, 1, -1), dtype=torch.float32)
    
    with torch.no_grad():
        outputs = model(features)
        probs = torch.softmax(outputs, dim=1)
        max_conf = probs.max().item()
        pred_emotion = emotion_labels[probs.argmax().item()]
    
    print(f"   Random Noise: {pred_emotion} ({max_conf:.1%})")
    test_scenarios.append(("Noise", max_conf))
    
    # 3. Test with sine wave
    t = np.linspace(0, 2.5, int(22050 * 2.5))
    sine_wave = 0.3 * np.sin(2 * np.pi * 440 * t)
    features = extract_features(sine_wave)
    features = torch.tensor(features.reshape(1, 1, -1), dtype=torch.float32)
    
    with torch.no_grad():
        outputs = model(features)
        probs = torch.softmax(outputs, dim=1)
        max_conf = probs.max().item()
        pred_emotion = emotion_labels[probs.argmax().item()]
    
    print(f"   Sine Wave: {pred_emotion} ({max_conf:.1%})")
    test_scenarios.append(("Sine Wave", max_conf))
    
    # Analysis
    print("\n📊 OVERFITTING INDICATORS:")
    print("-" * 30)
    
    high_confidence_count = sum(1 for _, conf in test_scenarios if conf > 0.8)
    
    if high_confidence_count >= 2:
        print("🚨 LIKELY OVERFITTED:")
        print("   • Model shows high confidence on nonsensical inputs")
        print("   • This suggests memorization rather than learning")
    elif max([conf for _, conf in test_scenarios]) > 0.9:
        print("⚠️  POSSIBLY OVERFITTED:")
        print("   • Very high confidence on non-speech audio")
        print("   • May not generalize well to real-world data")
    else:
        print("✅ Model seems reasonable")
    
    print("\n💡 SOLUTIONS FOR DEMO:")
    print("-" * 25)
    print("1. 📱 Record your own voice expressing emotions")
    print("2. 🎵 Use audio from different sources (not RAVDESS)")
    print("3. 🔊 Add background noise to test robustness")
    print("4. 👥 Test with different speakers/accents")
    print("5. 🎛️  Add confidence thresholding in demo")
    
    print("\n🎯 REALISTIC CONFIDENCE RANGES:")
    print("   • 60-80%: Good, realistic confidence")
    print("   • 80-90%: High but acceptable") 
    print("   • >95%: Suspiciously high (likely overfitted)")
    
    return test_scenarios

def suggest_demo_improvements():
    """Suggest ways to make demo more realistic"""
    print("\n🛠️  DEMO IMPROVEMENT SUGGESTIONS")
    print("=" * 40)
    
    print("\n1. 📊 Add Confidence Calibration:")
    print("   • Show warning for >95% confidence")
    print("   • Suggest trying different audio")
    
    print("\n2. 🎵 Create Test Audio:")
    print("   • Record yourself speaking with emotions")
    print("   • Use text-to-speech with different voices")
    print("   • Download samples from other emotion datasets")
    
    print("\n3. 🔧 Add Noise Testing:")
    print("   • Mix in background noise")
    print("   • Test model robustness")
    print("   • Show how confidence changes")
    
    print("\n4. 📈 Show Uncertainty:")
    print("   • Display entropy of predictions")
    print("   • Show when model is unsure")
    print("   • Highlight reliable vs unreliable predictions")

def main():
    """Run model analysis"""
    try:
        analyze_model_behavior()
        suggest_demo_improvements()
        
        print("\n🎤 NEXT STEPS:")
        print("1. Run: python voice_recorder.py (if you have microphone)")
        print("2. Or find emotion audio samples online")
        print("3. Test with the simple_gui_demo.py")
        print("4. Look for more realistic confidence scores!")
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        print("Make sure you have a trained model in models/ directory")

if __name__ == "__main__":
    main()
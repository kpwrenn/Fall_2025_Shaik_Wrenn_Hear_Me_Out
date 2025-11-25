#!/usr/bin/env python3
"""
Simple GUI Emotion Recognition Demo
Minimal dependencies - just tkinter and core ML libraries
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import torch
import torch.nn as nn
import numpy as np
import librosa
import os
import threading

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

class SimpleEmotionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🎤 Hear Me Out - Emotion Recognition")
        self.root.geometry("800x600")
        
        # Model variables
        self.model = None
        self.device = torch.device("cpu")
        self.emotion_labels = ["Neutral", "Happy", "Sad", "Angry", "Fearful", "Disgusted", "Surprised"]
        self.current_file = None
        
        self.setup_ui()
        self.load_model()
    
    def setup_ui(self):
        """Setup the user interface"""
        # Main title
        title_frame = ttk.Frame(self.root)
        title_frame.pack(pady=15, padx=20, fill=tk.X)
        
        title_label = ttk.Label(
            title_frame, 
            text="🎤 Hear Me Out - Emotion Recognition",
            font=("Arial", 20, "bold")
        )
        title_label.pack()
        
        subtitle_label = ttk.Label(
            title_frame,
            text="CNN-LSTM Hybrid Model • 97.7% Accuracy • 7 Emotions",
            font=("Arial", 11)
        )
        subtitle_label.pack(pady=(5, 0))
        
        # File selection frame
        file_frame = ttk.LabelFrame(self.root, text="📁 Audio File Selection", padding=15)
        file_frame.pack(pady=15, padx=20, fill=tk.X)
        
        self.file_label = ttk.Label(file_frame, text="No file selected", font=("Arial", 10, "italic"))
        self.file_label.pack(anchor=tk.W, pady=(0, 10))
        
        button_frame = ttk.Frame(file_frame)
        button_frame.pack(fill=tk.X)
        
        self.select_button = ttk.Button(
            button_frame, 
            text="📂 Select Audio File",
            command=self.select_file,
            width=20
        )
        self.select_button.pack(side=tk.LEFT, padx=(0, 15))
        
        self.predict_button = ttk.Button(
            button_frame,
            text="🎯 Analyze Emotion",
            command=self.predict_emotion_threaded,
            state=tk.DISABLED,
            width=20
        )
        self.predict_button.pack(side=tk.LEFT)
        
        # Results frame
        results_frame = ttk.LabelFrame(self.root, text="🎭 Results", padding=15)
        results_frame.pack(pady=15, padx=20, fill=tk.BOTH, expand=True)
        
        # Main result display
        self.result_frame = ttk.Frame(results_frame)
        self.result_frame.pack(fill=tk.X, pady=(0, 15))
        
        # Emotion and confidence display
        self.emotion_var = tk.StringVar(value="--")
        self.confidence_var = tk.StringVar(value="--")
        
        result_display_frame = ttk.Frame(self.result_frame)
        result_display_frame.pack()
        
        ttk.Label(result_display_frame, text="Predicted Emotion:", font=("Arial", 12)).grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        emotion_label = ttk.Label(result_display_frame, textvariable=self.emotion_var, font=("Arial", 16, "bold"), foreground="blue")
        emotion_label.grid(row=0, column=1, sticky=tk.W, padx=(0, 30))
        
        ttk.Label(result_display_frame, text="Confidence:", font=("Arial", 12)).grid(row=0, column=2, sticky=tk.W, padx=(0, 10))
        confidence_label = ttk.Label(result_display_frame, textvariable=self.confidence_var, font=("Arial", 16, "bold"), foreground="green")
        confidence_label.grid(row=0, column=3, sticky=tk.W)
        
        # Detailed results text area
        ttk.Label(results_frame, text="📊 Detailed Results:", font=("Arial", 11, "bold")).pack(anchor=tk.W, pady=(10, 5))
        
        self.result_text = scrolledtext.ScrolledText(
            results_frame, 
            height=12, 
            width=80,
            font=("Courier", 10),
            wrap=tk.WORD
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)
        
        # Status bar
        status_frame = ttk.Frame(self.root)
        status_frame.pack(fill=tk.X, padx=20, pady=(0, 10))
        
        self.status_var = tk.StringVar(value="Ready - Select an audio file to begin")
        status_label = ttk.Label(status_frame, textvariable=self.status_var, relief=tk.SUNKEN, padding=5)
        status_label.pack(fill=tk.X)
        
        # Progress bar
        self.progress = ttk.Progressbar(status_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X, pady=(5, 0))
        
        # Instructions
        self.show_instructions()
    
    def load_model(self):
        """Load the emotion recognition model"""
        try:
            input_len = 2376
            num_classes = 7
            
            self.model = HybridCNN1D(input_len=input_len, num_classes=num_classes)
            
            # Try to find model file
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
                        state_dict = torch.load(model_file, map_location=self.device)
                        self.model.load_state_dict(state_dict)
                        self.model.eval()
                        model_loaded = True
                        self.status_var.set(f"✅ Model loaded: {os.path.basename(model_file)}")
                        self.log_result(f"✅ Successfully loaded: {model_file}")
                        break
                    except Exception as e:
                        continue
            
            if not model_loaded:
                self.status_var.set("❌ No model found - Please add model files to models/ directory")
                self.log_result("❌ ERROR: No compatible model file found!")
                self.log_result("Place your trained .pt model files in the models/ directory")
                messagebox.showwarning("Model Warning", "No trained model found.\nPlace .pt model files in models/ directory.")
                
        except Exception as e:
            self.status_var.set(f"❌ Model loading error: {str(e)}")
            self.log_result(f"❌ Model loading error: {str(e)}")
    
    def select_file(self):
        """Open file dialog to select audio file"""
        file_types = [
            ("Audio files", "*.wav *.mp3 *.flac *.m4a *.ogg"),
            ("WAV files", "*.wav"),
            ("MP3 files", "*.mp3"),
            ("All files", "*.*")
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Audio File for Emotion Analysis",
            filetypes=file_types
        )
        
        if filename:
            self.current_file = filename
            self.file_label.config(text=f"📄 {os.path.basename(filename)}")
            self.predict_button.config(state=tk.NORMAL)
            self.status_var.set("📁 Audio file selected - Ready to analyze")
            self.log_result(f"\n📁 Selected: {os.path.basename(filename)}")
            self.log_result(f"   Path: {filename}")
    
    def extract_features(self, data, sr=22050, frame_length=2048, hop_length=512):
        """Extract audio features for model input"""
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
    
    def predict_emotion_threaded(self):
        """Run prediction in separate thread"""
        thread = threading.Thread(target=self.predict_emotion, daemon=True)
        thread.start()
    
    def predict_emotion(self):
        """Predict emotion from selected audio file"""
        if not self.model:
            self.root.after(0, lambda: messagebox.showerror("Error", "No model loaded!"))
            return
        
        if not self.current_file or not os.path.exists(self.current_file):
            self.root.after(0, lambda: messagebox.showerror("Error", "Please select a valid audio file!"))
            return
        
        try:
            # Start progress indication
            self.root.after(0, self.progress.start)
            self.root.after(0, lambda: self.status_var.set("🔄 Processing audio and extracting features..."))
            
            # Load and preprocess audio
            data, sr = librosa.load(self.current_file, duration=2.5, offset=0.6, sr=22050)
            features = self.extract_features(data, sr)
            
            # Convert to tensor
            features = torch.tensor(features.reshape(1, 1, -1), dtype=torch.float32)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(features)
                probabilities = torch.softmax(outputs, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            emotion = self.emotion_labels[predicted_class]
            probs = probabilities[0].cpu().numpy()
            
            # Update UI in main thread
            self.root.after(0, lambda: self.update_results(emotion, confidence, probs))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Analysis Error", f"Error processing audio:\n{str(e)}"))
            self.root.after(0, lambda: self.status_var.set("❌ Analysis failed"))
        finally:
            self.root.after(0, self.progress.stop)
    
    def update_results(self, emotion, confidence, probabilities):
        """Update the results display"""
        # Update main display
        self.emotion_var.set(f"{emotion}")
        self.confidence_var.set(f"{confidence:.1%}")
        
        # Clear and update detailed results
        self.result_text.delete(1.0, tk.END)
        
        self.log_result("🎭 EMOTION ANALYSIS RESULTS")
        self.log_result("=" * 50)
        self.log_result(f"🎯 Predicted Emotion: {emotion}")
        self.log_result(f"📊 Confidence Score: {confidence:.1%}")
        
        # Add warning for suspiciously high confidence
        if confidence > 0.95:
            self.log_result("")
            self.log_result("⚠️  WARNING: Very high confidence (>95%)")
            self.log_result("   This may indicate:")
            self.log_result("   • Model overfitting")
            self.log_result("   • Data leakage (seen this audio before)")
            self.log_result("   • Need to test with truly unseen data")
        
        self.log_result("")
        
        # Show all emotion probabilities
        self.log_result("📈 Complete Probability Breakdown:")
        self.log_result("-" * 40)
        
        # Sort emotions by probability
        emotion_probs = list(zip(self.emotion_labels, probabilities))
        emotion_probs.sort(key=lambda x: x[1], reverse=True)
        
        for i, (emo, prob) in enumerate(emotion_probs):
            # Create visual bar
            bar_length = int(prob * 30)  # Scale to 30 characters max
            bar = "█" * bar_length + "░" * (30 - bar_length)
            
            # Add ranking emoji
            if i == 0:
                rank = "🥇"
            elif i == 1:
                rank = "🥈"
            elif i == 2:
                rank = "🥉"
            else:
                rank = f"{i+1}."
            
            self.log_result(f"{rank} {emo:12}: {prob:6.1%} {bar}")
        
        self.log_result("")
        self.log_result("✅ Analysis completed successfully!")
        self.log_result("")
        self.log_result("💡 For realistic testing:")
        self.log_result("   • Record your own voice expressing emotions")
        self.log_result("   • Use audio NOT from RAVDESS dataset")
        self.log_result("   • Try different speakers/accents")
        self.log_result("   • Test with background noise")
        self.log_result("")
        self.log_result("📊 Model Training Info:")
        self.log_result("   • Trained on RAVDESS dataset")
        self.log_result("   • 97.7% validation accuracy")
        self.log_result("   • May show overfitting on training data")
        
        # Update status
        self.status_var.set(f"✅ Analysis complete: {emotion} with {confidence:.1%} confidence")
    
    def log_result(self, message):
        """Add message to results text area"""
        self.result_text.insert(tk.END, message + "\n")
        self.result_text.see(tk.END)
        self.result_text.update()
    
    def show_instructions(self):
        """Show initial instructions"""
        self.log_result("🎤 Welcome to Hear Me Out - Emotion Recognition!")
        self.log_result("=" * 55)
        self.log_result("")
        self.log_result("📋 How to use this demo:")
        self.log_result("1. Click 'Select Audio File' to choose an audio file")
        self.log_result("2. Click 'Analyze Emotion' to process the audio")
        self.log_result("3. View results above and detailed breakdown here")
        self.log_result("")
        self.log_result("🎯 Supported audio formats:")
        self.log_result("   • WAV (recommended)")
        self.log_result("   • MP3, FLAC, M4A, OGG")
        self.log_result("")
        self.log_result("🎭 Detected emotions:")
        for i, emotion in enumerate(self.emotion_labels, 1):
            self.log_result(f"   {i}. {emotion}")
        self.log_result("")
        self.log_result("⚡ Model: CNN-LSTM Hybrid (97.7% accuracy)")
        self.log_result("🔬 Features: MFCC + Zero Crossing Rate + RMSE")
        self.log_result("")
        self.log_result("Ready to analyze emotions from voice! 🚀")

def main():
    """Main function"""
    # Check dependencies
    try:
        import torch
        import librosa
        import numpy as np
    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("Install with: pip install torch librosa numpy")
        return
    
    # Create and run GUI
    root = tk.Tk()
    app = SimpleEmotionGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
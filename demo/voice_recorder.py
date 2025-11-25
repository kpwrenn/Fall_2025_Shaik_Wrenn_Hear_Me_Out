#!/usr/bin/env python3
"""
Record Your Own Voice for Testing
Simple audio recorder to create test data that the model hasn't seen
"""

import sounddevice as sd
import soundfile as sf
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import threading
import os
from datetime import datetime

class VoiceRecorder:
    def __init__(self, root):
        self.root = root
        self.root.title("🎙️ Voice Recorder - Create Test Data")
        self.root.geometry("500x400")
        
        self.is_recording = False
        self.recording = None
        self.sample_rate = 22050
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the recording interface"""
        # Title
        title_frame = ttk.Frame(self.root)
        title_frame.pack(pady=15, padx=20, fill=tk.X)
        
        ttk.Label(title_frame, text="🎙️ Voice Recorder", font=("Arial", 18, "bold")).pack()
        ttk.Label(title_frame, text="Create your own test audio for emotion recognition", font=("Arial", 10)).pack()
        
        # Instructions
        instructions_frame = ttk.LabelFrame(self.root, text="📋 Instructions", padding=15)
        instructions_frame.pack(pady=10, padx=20, fill=tk.X)
        
        instructions = [
            "1. Choose an emotion to express",
            "2. Click 'Start Recording'", 
            "3. Speak for 2-4 seconds with that emotion",
            "4. Click 'Stop Recording'",
            "5. Save and test with the emotion demo"
        ]
        
        for instruction in instructions:
            ttk.Label(instructions_frame, text=instruction, font=("Arial", 9)).pack(anchor=tk.W)
        
        # Emotion selection
        emotion_frame = ttk.LabelFrame(self.root, text="🎭 Choose Emotion to Express", padding=15)
        emotion_frame.pack(pady=10, padx=20, fill=tk.X)
        
        self.emotion_var = tk.StringVar(value="happy")
        emotions = ["neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised"]
        
        for emotion in emotions:
            ttk.Radiobutton(
                emotion_frame, 
                text=emotion.title(), 
                variable=self.emotion_var, 
                value=emotion
            ).pack(side=tk.LEFT, padx=5)
        
        # Recording controls
        control_frame = ttk.LabelFrame(self.root, text="🎙️ Recording Controls", padding=15)
        control_frame.pack(pady=10, padx=20, fill=tk.X)
        
        self.status_var = tk.StringVar(value="Ready to record")
        ttk.Label(control_frame, textvariable=self.status_var, font=("Arial", 10, "bold")).pack(pady=(0, 10))
        
        button_frame = ttk.Frame(control_frame)
        button_frame.pack()
        
        self.record_button = ttk.Button(
            button_frame,
            text="🔴 Start Recording",
            command=self.toggle_recording,
            width=20
        )
        self.record_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.save_button = ttk.Button(
            button_frame,
            text="💾 Save Recording",
            command=self.save_recording,
            state=tk.DISABLED,
            width=20
        )
        self.save_button.pack(side=tk.LEFT)
        
        # Progress and info
        self.progress = ttk.Progressbar(control_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X, pady=(10, 0))
        
        # Tips
        tips_frame = ttk.LabelFrame(self.root, text="💡 Recording Tips", padding=15)
        tips_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        tips = [
            "• Speak clearly and expressively",
            "• Record in a quiet environment", 
            "• Express the emotion naturally in your voice",
            "• Try saying: 'Hello, how are you today?' with the chosen emotion",
            "• Record multiple versions of the same emotion",
            "• Test different intensities (subtle vs strong emotions)"
        ]
        
        for tip in tips:
            ttk.Label(tips_frame, text=tip, font=("Arial", 9)).pack(anchor=tk.W, pady=1)
    
    def toggle_recording(self):
        """Start or stop recording"""
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        """Start recording audio"""
        try:
            self.is_recording = True
            self.recording = []
            
            # Update UI
            self.record_button.config(text="⏹️ Stop Recording")
            self.status_var.set("🔴 Recording... Express the emotion now!")
            self.save_button.config(state=tk.DISABLED)
            self.progress.start()
            
            # Start recording in separate thread
            def record_audio():
                def callback(indata, frames, time, status):
                    if self.is_recording:
                        self.recording.append(indata.copy())
                
                with sd.InputStream(samplerate=self.sample_rate, channels=1, callback=callback):
                    while self.is_recording:
                        sd.sleep(100)
            
            self.record_thread = threading.Thread(target=record_audio, daemon=True)
            self.record_thread.start()
            
        except Exception as e:
            messagebox.showerror("Recording Error", f"Could not start recording:\n{str(e)}")
            self.is_recording = False
    
    def stop_recording(self):
        """Stop recording audio"""
        self.is_recording = False
        self.progress.stop()
        
        if self.recording:
            # Update UI
            self.record_button.config(text="🔴 Start Recording")
            self.status_var.set("✅ Recording complete - Ready to save")
            self.save_button.config(state=tk.NORMAL)
            
            # Convert recording to numpy array
            self.audio_data = np.concatenate(self.recording, axis=0)
            duration = len(self.audio_data) / self.sample_rate
            
            self.status_var.set(f"✅ Recorded {duration:.1f} seconds - Ready to save")
        else:
            self.status_var.set("❌ No audio recorded")
    
    def save_recording(self):
        """Save the recorded audio"""
        if not hasattr(self, 'audio_data') or self.audio_data is None:
            messagebox.showerror("Error", "No recording to save")
            return
        
        # Create recordings directory
        os.makedirs("my_recordings", exist_ok=True)
        
        # Generate filename
        emotion = self.emotion_var.get()
        timestamp = datetime.now().strftime("%H%M%S")
        filename = f"my_recordings/{emotion}_{timestamp}.wav"
        
        try:
            # Save audio file
            sf.write(filename, self.audio_data, self.sample_rate)
            
            # Show success message
            messagebox.showinfo(
                "Recording Saved", 
                f"Saved as: {filename}\n\nYou can now test this with the emotion recognition demo!"
            )
            
            # Reset for next recording
            self.status_var.set("Ready for next recording")
            self.save_button.config(state=tk.DISABLED)
            self.audio_data = None
            
        except Exception as e:
            messagebox.showerror("Save Error", f"Could not save recording:\n{str(e)}")

def main():
    """Main function"""
    try:
        import sounddevice
        import soundfile
    except ImportError as e:
        print("❌ Missing audio recording packages")
        print("Install with: pip install sounddevice soundfile")
        return
    
    root = tk.Tk()
    app = VoiceRecorder(root)
    
    # Show initial message
    messagebox.showinfo(
        "Voice Recorder Ready", 
        "🎙️ Ready to record your voice!\n\n" +
        "This will create test audio files that your model hasn't seen before, " +
        "giving you realistic confidence scores instead of 100%."
    )
    
    root.mainloop()

if __name__ == "__main__":
    main()
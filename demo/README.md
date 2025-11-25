# 🎤 Hear Me Out - Live Demo

A simple GUI demo for emotion recognition from voice using your trained CNN-LSTM hybrid model.

## 🚀 Quick Start

1. **Install dependencies:**
   ```bash
   python setup_demo.py
   ```

2. **Run the main demo:**
   ```bash
   python simple_gui_demo.py
   ```

## 📁 Demo Files

### Main Demo
- **`simple_gui_demo.py`** - Main GUI application for emotion recognition
- **`cli_demo.py`** - Command-line version for quick testing

### Setup & Analysis
- **`setup_demo.py`** - Installs required dependencies automatically
- **`analyze_model.py`** - Checks if your model is overfitted (explains 100% confidence)

### Audio Tools
- **`voice_recorder.py`** - Record your own voice for realistic testing
- **`generate_test_audio.py`** - Creates synthetic test audio files

## 🎯 How to Use

### For Presentations (Recommended):
```bash
python simple_gui_demo.py
```
- Upload audio files via GUI
- See predictions with confidence scores
- Visual probability display
- Professional interface

### For Quick Testing:
```bash
python cli_demo.py your_audio_file.wav --verbose
```

### To Create Test Audio:
```bash
python voice_recorder.py
```
or
```bash
python generate_test_audio.py
```

## 📊 Understanding Results

### Confidence Scores:
- **60-80%**: Good, realistic confidence
- **80-90%**: High but acceptable
- **>95%**: May indicate overfitting (model seen similar data)

### If Getting 100% Confidence:
1. Run `python analyze_model.py` to check for overfitting
2. Use `python voice_recorder.py` to record your own voice
3. Test with audio NOT from your training dataset

## 🎵 Supported Audio Formats
- WAV (recommended)
- MP3, FLAC, M4A, OGG

## 🎭 Detected Emotions
1. Neutral
2. Happy  
3. Sad
4. Angry
5. Fearful
6. Disgusted
7. Surprised

## 💡 Tips for Best Results
- Use 2-4 second audio clips
- Clear speech with natural emotion expression
- Minimize background noise
- Test with voices NOT in your training data

## ⚡ Requirements
- Python 3.8+
- PyTorch
- librosa
- numpy
- tkinter (usually built-in)

Perfect for showcasing your 97.7% accuracy CNN-LSTM hybrid model! 🎉
#!/bin/bash

# Hear Me Out Project Setup Script
# This script sets up the complete directory structure for the emotion recognition project

echo "=========================================="
echo "Hear Me Out - Emotion Recognition Setup"
echo "=========================================="

# Create main project directories
echo "Creating project directory structure..."

# Create kaggle directory structure
mkdir -p kaggle/input/cremad
mkdir -p kaggle/input/ravdess-emotional-speech-audio
mkdir -p kaggle/input/surrey-audiovisual-expressed-emotion-savee
mkdir -p kaggle/input/toronto-emotional-speech-set-tess/tess-toronto-emotional-speech-set-data
mkdir -p kaggle/working

# Create other required directories
mkdir -p models
mkdir -p npz

echo "✅ Created directory structure:"
echo "   📁 kaggle/"
echo "      📁 input/"
echo "         📁 cremad/"
echo "         📁 ravdess-emotional-speech-audio/"
echo "         📁 surrey-audiovisual-expressed-emotion-savee/"
echo "         📁 toronto-emotional-speech-set-tess/"
echo "            📁 tess-toronto-emotional-speech-set-data/"
echo "      📁 working/"
echo "   📁 models/"
echo "   📁 npz/"

echo ""
echo "=========================================="
echo "NEXT STEPS - MANUAL DATA DOWNLOAD"
echo "=========================================="
echo ""
echo "📥 Please download the following data files from Google Drive:"
echo "🔗 https://drive.google.com/drive/folders/1b9x3QB2yezBIpcjyOkNyT80fcL-2h_XP?usp=share_link"
echo ""
echo "Place the following ZIP files in their respective directories:"
echo ""
echo "1. 📁 kaggle/input/cremad/"
echo "   └── 📄 AudioWAV.zip"
echo ""
echo "2. 📁 kaggle/input/ravdess-emotional-speech-audio/"
echo "   └── 📄 audio_speech_actors_01-24.zip"
echo ""
echo "3. 📁 kaggle/input/surrey-audiovisual-expressed-emotion-savee/"
echo "   └── 📄 ALL.zip"
echo ""
echo "4. 📁 kaggle/input/toronto-emotional-speech-set-tess/tess-toronto-emotional-speech-set-data/"
echo "   └── 📄 TESS Toronto emotional speech set data.zip"
echo ""
echo "⚠️  Do NOT unzip the files - the notebooks will handle extraction"
echo ""
echo "=========================================="
echo "TROUBLESHOOTING"
echo "=========================================="
echo "If you encounter any issues, please contact:"
echo "📧 kpwrenn@bu.edu"
echo "📱 781-783-3258"
echo ""
echo "✅ Setup script completed successfully!"
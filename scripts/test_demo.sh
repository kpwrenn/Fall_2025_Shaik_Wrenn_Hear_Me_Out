#!/bin/bash

# Demo Test Script
# Run this after completing all notebooks to test the interactive demo

echo "=========================================="
echo "🎤 Testing Hear Me Out Demo"
echo "=========================================="

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Run scripts/complete_setup.sh first"
    exit 1
fi

# Check if models exist
if [ ! -d "models" ] || [ -z "$(ls -A models/)" ]; then
    echo "❌ No trained models found in models/ directory"
    echo "   Please run all notebooks first to train the models"
    exit 1
fi

echo "🔍 Checking demo files..."
if [ ! -f "demo/demo_hybrid.py" ]; then
    echo "❌ Demo file not found: demo/demo_hybrid.py"
    exit 1
fi

if [ ! -f "demo/hybrid_model.py" ]; then
    echo "❌ Model file not found: demo/hybrid_model.py"
    exit 1
fi

echo "✅ Demo files found!"
echo ""
echo "🚀 Starting demo server..."
echo ""
echo "📝 Instructions:"
echo "1. The demo will start on http://127.0.0.1:7860"
echo "2. Open this URL in your browser"
echo "3. Upload an audio file or record via microphone"
echo "4. Get emotion predictions with confidence scores"
echo "5. Press Ctrl+C to stop the demo"
echo ""
echo "▶️  Starting demo now..."

# Activate environment and run demo
source .venv/bin/activate
python demo/demo_hybrid.py
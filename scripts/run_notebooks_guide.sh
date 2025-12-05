#!/bin/bash

# Notebook Execution Order Verification Script
# This script helps ensure notebooks are run in the correct sequence

echo "=========================================="
echo "Hear Me Out - Notebook Execution Guide"
echo "=========================================="

echo ""
echo "📚 REQUIRED NOTEBOOK EXECUTION ORDER:"
echo ""
echo "1️⃣  eda.ipynb                    - Exploratory Data Analysis"
echo "2️⃣  processing.ipynb             - Data preprocessing and feature extraction"
echo "3️⃣  cnn_2d_mel_baseline.ipynb    - 2D CNN with mel-spectrograms"
echo "4️⃣  cnn_mfcc_baseline.ipynb      - 1D CNN with MFCC features"
echo "5️⃣  mel_mfcc_cnn_lstm_comparison.ipynb - Feature comparison analysis"
echo "6️⃣  cnn_lstm_hybrid.ipynb        - CNN-LSTM hybrid model"
echo "7️⃣  interpretability.ipynb       - Model interpretability analysis"
echo "8️⃣  held_out_experiment.ipynb    - Final evaluation on held-out test set"

echo ""
echo "⚠️  CRITICAL: Run notebooks in EXACT order above!"
echo ""

# Check if notebooks exist
echo "🔍 Verifying notebook files exist..."
notebooks=(
    "eda.ipynb"
    "processing.ipynb" 
    "cnn_2d_mel_baseline.ipynb"
    "cnn_mfcc_baseline.ipynb"
    "mel_mfcc_cnn_lstm_comparison.ipynb"
    "cnn_lstm_hybrid.ipynb"
    "interpretability.ipynb"
    "held_out_experiment.ipynb"
)

missing_notebooks=()
for notebook in "${notebooks[@]}"; do
    if [ -f "notebooks/$notebook" ]; then
        echo "✅ notebooks/$notebook"
    else
        echo "❌ notebooks/$notebook - NOT FOUND"
        missing_notebooks+=("$notebook")
    fi
done

if [ ${#missing_notebooks[@]} -gt 0 ]; then
    echo ""
    echo "⚠️  WARNING: Missing notebooks detected!"
    echo "Please ensure all notebooks are present before proceeding."
    exit 1
fi

echo ""
echo "✅ All notebooks found!"
echo ""
echo "📝 IMPORTANT NOTES:"
echo ""
echo "• Make sure data is downloaded to kaggle/input/ before starting"
echo "• Activate virtual environment: source .venv/bin/activate"
echo "• Update paths in notebooks if project location differs from:"
echo "  /projectnb/ds340/projects/Fall_2025_Wrenn_Hear_Me_Out"
echo ""
echo "🚀 You're ready to start with eda.ipynb!"
echo ""
echo "📞 Need help? Contact kpwrenn@bu.edu | 781-783-3258"
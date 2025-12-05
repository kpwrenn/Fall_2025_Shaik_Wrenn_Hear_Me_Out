#!/bin/bash

# Complete SCC Setup Script for Hear Me Out Project
# Run this after cloning the repository on SCC

echo "=========================================="
echo "🎤 Hear Me Out - Complete SCC Setup"
echo "=========================================="

# Check if we're in the right directory (should be run from project root)
if [[ ! -f "README.md" ]] || [[ ! -d "notebooks" ]]; then
    echo "❌ Error: Please run this script from the project root directory"
    echo "   Usage: scripts/complete_setup.sh"
    echo "   Expected: /projectnb/ds340/projects/Fall_2025_Shaik_Wrenn_Hear_Me_Out"
    exit 1
fi

# We're already in the project root directory
echo "📁 Running from project root: $(pwd)"

echo ""

# Create directory structure
echo "🏗️  Creating project directory structure..."
scripts/setup_project.sh

echo ""
echo "🐍 Setting up Python environment..."

# Create and activate virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

echo "Activating virtual environment..."
source .venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "✅ Environment setup complete!"
echo ""

# Display notebook execution guide
scripts/run_notebooks_guide.sh

echo ""
echo "=========================================="
echo "🚀 READY TO START!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Download data files from Google Drive to kaggle/input/"
echo "2. Launch VS Code Server with GPU allocation"
echo "3. Run notebooks in the specified order"
echo "4. Test the demo: python demo/demo_hybrid.py"
echo ""
echo "💡 Activate environment anytime with: source .venv/bin/activate"
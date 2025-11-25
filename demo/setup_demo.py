#!/usr/bin/env python3
"""
Setup script for Hear Me Out Emotion Recognition Demo
Helps users install dependencies and run the demo
"""

import subprocess
import sys
import os
import platform

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def install_requirements():
    """Install required packages"""
    print("\n📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        return False

def check_model_files():
    """Check if model files exist"""
    print("\n🔍 Checking for model files...")
    model_files = [
        "models/hybrid_best_model.pt",
        "models/mel_best_model.pt", 
        "models/mfcc_best_model.pt",
        "models/mel3c_resnet_best_7cls.pt"
    ]
    
    found_models = []
    for model_file in model_files:
        if os.path.exists(model_file):
            found_models.append(model_file)
            print(f"✅ Found: {model_file}")
    
    if not found_models:
        print("❌ No model files found in models/ directory")
        print("Please ensure you have trained model files (.pt) in the models/ folder")
        return False
    
    return True



def main():
    print("🎤 Hear Me Out - Emotion Recognition Demo Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return 1
    
    # Install requirements
    if not install_requirements():
        return 1
    
    # Check model files
    if not check_model_files():
        print("\n⚠️  No model files found, but you can still test the setup")
    
    print("\n✅ Setup complete! You can run the demos with:")
    print("  Simple GUI: python simple_gui_demo.py")
    print("  CLI demo: python cli_demo.py <audio_file.wav>")
    print("  Desktop GUI: python desktop_demo.py")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
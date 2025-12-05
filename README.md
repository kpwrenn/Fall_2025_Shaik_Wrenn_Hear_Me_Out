# Hear Me Out: Emotion Recognition from Audio

## Project Overview

This project implements deep learning models for emotion recognition from speech audio using multiple datasets (RAVDESS, CREMA-D, TESS, SAVEE). We compare different architectures (CNN, CNN-LSTM hybrid) and feature extraction methods (MFCCs vs Mel-spectrograms) to classify 7 emotions: angry, disgust, fear, happy, neutral, sad, and surprise.

## 🚀 Quick Start for Graders

### Step 1: Clone and Setup on SCC

1. **Go to /projectnb/ds340/projects/ and open in terminal to select the scc1 login node**

2. **If the repository already exists, remove it first:**
   ```bash
   rm -rf Fall_2025_Shaik_Wrenn_Hear_Me_Out
   ```

3. **Clone the repository in one of the scc login nodes:**
   ```bash
   git clone git@github.com:kpwrennbu/Fall_2025_Shaik_Wrenn_Hear_Me_Out.git #Remember to set up your ssh key
   cd Fall_2025_Shaik_Wrenn_Hear_Me_Out
   ```

### Step 2: Download Required Data

Download data files (in data directory) from Google Drive and place them as instructed by the setup script:
🔗 **Google Drive Link:** https://drive.google.com/drive/folders/1b9x3QB2yezBIpcjyOkNyT80fcL-2h_XP?usp=sharing

**Required file placement:**
```
kaggle/input/
├── cremad/AudioWAV.zip
├── ravdess-emotional-speech-audio/audio_speech_actors_01-24.zip
├── surrey-audiovisual-expressed-emotion-savee/ALL.zip
└── toronto-emotional-speech-set-tess/tess-toronto-emotional-speech-set-data/TESS Toronto emotional speech set data.zip
```

### Step 3: Launch VS Code Server on SCC

Use the SCC OnDemand interface with these specifications:
- **CodeServer Version:** 4.105.1
- **Working Directory:** `/projectnb/ds340/projects/Fall_2025_Shaik_Wrenn_Hear_Me_Out`
- **Number of hours:** 10
- **Number of cores:** 10
- **Number of gpus:** 1
- **GPU compute capability:** 8.0
- **Project:** ds340

### Step 4: Setup Virtual Environment (VS Code Auto-Setup)

When you open the first notebook in VS Code:

1. **Open any notebook** (e.g., `processing.ipynb`)

2. **VS Code will prompt you to create a virtual environment**:
   - Click "Create environment" when prompted
   - Select **Python 3.11.5** (or latest available)
   - Select **requirements.txt** for dependencies
   - VS Code will automatically create `.venv` and install all packages

This automatic setup ensures you have the correct Python version and all dependencies installed before running any code.

### Step 5: Run Notebooks in Order

Execute the following notebooks in **EXACT ORDER** (see below if encountering errrors):

1. **`processing.ipynb`** - Data preprocessing and feature extraction  
2. **`eda.ipynb`** - Exploratory Data Analysis
3. **`cnn_2d_mel_baseline.ipynb`** - 2D CNN with mel-spectrograms
4. **`cnn_mfcc_baseline.ipynb`** - 1D CNN with MFCC features
5. **`cnn_lstm_hybrid.ipynb`** - CNN-LSTM hybrid model
6. **`mel_mfcc_cnn_lstm_comparison.ipynb`** - Feature comparison analysis
7. **`interpretability.ipynb`** - Model interpretability analysis
8. **`held_out_experiment.ipynb`** - Final evaluation on held-out test set

### Step 6: Test the Demo

After running all notebooks, test the interactive demo:
```bash
scripts/test_demo.sh
```
Or manually:
```bash
# Activate virtual environment first
source .venv/bin/activate
# (or: .venv/bin/activate if source doesn't work)

python demo/demo_hybrid.py
```
Open the provided URL to test emotion recognition with audio input.

## 🛠️ Important Path Configurations

If you clone the project to a different location than `/projectnb/ds340/projects/Fall_2025_Shaik_Wrenn_Hear_Me_Out`, update these paths in the notebooks:

**In `eda.ipynb`:**
```python
root = "/projectnb/ds340/projects/Fall_2025_Shaik_Wrenn_Hear_Me_Out/kaggle/input"
```

**In `processing.ipynb`:**
```python
root = "/projectnb/ds340/projects/Fall_2025_Shaik_Wrenn_Hear_Me_Out/kaggle/input"
```

**In `cnn_2d_mel_baseline.ipynb`:**
```python
root = "/projectnb/ds340/projects/Fall_2025_Shaik_Wrenn_Hear_Me_Out/kaggle/input"
```

## 📊 Project Structure

```
Fall_2025_Shaik_Wrenn_Hear_Me_Out/
├── notebooks/          # Jupyter notebooks (run in order)
│   ├── eda.ipynb
│   ├── processing.ipynb
│   ├── cnn_2d_mel_baseline.ipynb
│   ├── cnn_mfcc_baseline.ipynb
│   ├── mel_mfcc_cnn_lstm_comparison.ipynb
│   ├── cnn_lstm_hybrid.ipynb
│   ├── interpretability.ipynb
│   └── held_out_experiment.ipynb
├── scripts/            # Setup and utility scripts
│   ├── complete_setup.sh
│   ├── setup_project.sh
│   ├── run_notebooks_guide.sh
│   └── test_demo.sh
├── demo/               # Interactive demo application
│   ├── demo_hybrid.py
│   └── hybrid_model.py
├── models/             # Trained model checkpoints (auto-generated)
├── npz/               # Cached feature arrays (auto-generated)
├── kaggle/            # Data directory structure
│   ├── input/         # Raw datasets (download required)
│   └── working/       # Processed data cache
└── requirements.txt   # Python dependencies
```

## 🎯 Model Architectures

### 1D CNN (MFCC Features)
- **Input:** 1D MFCC feature vectors
- **Architecture:** Conv1D → BatchNorm → MaxPool → Dropout → Dense
- **Use Case:** Efficient processing of spectral coefficients

### 2D CNN (Mel-Spectrograms) 
- **Input:** 2D mel-spectrogram images
- **Architecture:** Conv2D → BatchNorm → MaxPool → SpecAugment → Dense
- **Use Case:** Spatial-temporal pattern recognition

### CNN-LSTM Hybrid
- **Input:** 1D MFCC sequences 
- **Architecture:** Conv1D → LSTM → Dense
- **Use Case:** Capturing both local patterns and temporal dependencies

## 🔧 Troubleshooting

**Common Issues:**
1. **CUDA kernel errors:** Your Python version is too old (3.6/3.7). Make sure venv uses an up to date python version.
2. **Memory errors:** Re-create your interactive session or reduce batch size in notebook configurations
3. **GPU not detected:** Verify CUDA installation and GPU allocation on SCC
4. **Path errors:** Update root paths in notebooks if project location differs
5. **Package conflicts:** Use the provided virtual environment
6. **Accelerator errors:** Re-create your interactive session with GPU compute capability 8.9

**Contact for Support:**
- **Email:** kpwrenn@bu.edu  
- **Phone:** 781-783-3258

## 📚 Datasets Used

- **RAVDESS:** Ryerson Audio-Visual Database (English, acted emotions)
- **CREMA-D:** Crowdsourced Emotional Multimodal Actors Dataset  
- **TESS:** Toronto Emotional Speech Set
- **SAVEE:** Surrey Audio-Visual Expressed Emotion Database

## 🎤 Interactive Demo

The final demo (`demo/demo_hybrid.py`) provides a web interface for real-time emotion recognition:
- Upload audio files or record directly via microphone
- Get predictions for 7 emotion categories with confidence scores
- Uses the best-performing CNN-LSTM hybrid model

## 🛠️ Utility Scripts

The project includes several bash scripts in the `scripts/` directory to streamline the setup and execution process:

### Setup Scripts
- **`complete_setup.sh`** - Complete project setup (run this first)
- **`setup_project.sh`** - Creates directory structure only
- **`run_notebooks_guide.sh`** - Displays notebook execution order
- **`test_demo.sh`** - Tests the interactive demo

### Usage
```bash
# Complete setup (recommended)
scripts/complete_setup.sh

# Check notebook order anytime
scripts/run_notebooks_guide.sh  

# Test demo after training models
scripts/test_demo.sh
```

## 👥 Team

- **Parin Shaik** (pshaik@bu.edu)
- **Kevin Wrenn** (kpwrenn@bu.edu)

## 📝 References

- RAVDESS Dataset: https://zenodo.org/record/1188976
- CREMA-D: https://github.com/CheyneyComputerScience/CREMA-D
- TESS: https://tspace.library.utoronto.ca/handle/1807/24487
- SAVEE: http://kahlan.eps.surrey.ac.uk/savee/

# Scripts Directory

This directory contains utility scripts to help with project setup and execution.

## Scripts Overview

### 🚀 **complete_setup.sh**
**Primary setup script - run this first!**
- Creates complete directory structure
- Sets up Python virtual environment  
- Installs all dependencies
- Displays execution guide

**Usage:** `./scripts/complete_setup.sh`

### 📁 **setup_project.sh** 
Creates the required directory structure:
- `kaggle/input/` with dataset subdirectories
- `kaggle/working/` for processed data
- `models/` for trained model checkpoints
- `npz/` for cached feature arrays

**Usage:** `./scripts/setup_project.sh`

### 📚 **run_notebooks_guide.sh**
Displays the correct notebook execution order and verifies all notebook files exist.

**Usage:** `./scripts/run_notebooks_guide.sh`

### 🎤 **test_demo.sh**
Tests the interactive emotion recognition demo after model training is complete.

**Usage:** `./scripts/test_demo.sh`

## Quick Start

For new users, simply run:
```bash
./scripts/complete_setup.sh
```

This will handle everything except downloading the data files from Google Drive.

## Support

Contact: kpwrenn@bu.edu | 781-783-3258
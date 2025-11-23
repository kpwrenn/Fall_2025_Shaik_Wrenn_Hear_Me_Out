#!/bin/bash
#
#SBATCH --job-name=hearmeout_interp       # job name
#SBATCH --output=logs/hearmeout_interp_%j.out   # standard output
#SBATCH --error=logs/hearmeout_interp_%j.err    # standard error
#SBATCH --time=04:00:00                   # max run time (hh:mm:ss)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1                      # remove if you don't need GPU
#SBATCH --partition=gpu                   # or whatever partition you use on SCC

echo "Starting job on host: $(hostname)"
date

# === Adjust this path to your actual project root if needed ===
PROJECT_DIR="/projectnb/ds340/projects/Fall_2025_Shaik_Wrenn_Hear_Me_Out"

cd "$PROJECT_DIR" || { echo "Project dir not found"; exit 1; }

# Make sure logs/ exists
mkdir -p logs

# === Load modules if your SCC uses them ===
# Example (comment/uncomment based on your cluster setup):
# module load python/3.10.4
# module load cuda/12.1
# module load gcc/whatever
# module list

# === Activate your virtualenv (adjust path if needed) ===
source .venv/bin/activate

# Optional: ensure papermill is installed in this env (run once; then you can remove)
pip install --upgrade pip
pip install papermill nbclient

echo "Python: $(which python)"
echo "Papermill: $(which papermill)"

# === Run the pipeline script ===
python run_all.py

echo "Job finished."
date

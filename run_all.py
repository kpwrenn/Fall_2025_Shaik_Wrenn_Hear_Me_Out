import papermill as pm
import os

notebooks_dir = "/projectnb/ds340/projects/Fall_2025_Wrenn_Hear_Me_Out/notebooks"

pipeline = [
    "cnn_2d_mel_baseline.ipynb",
    "cnn_mfcc_baseline.ipynb",
    "cnn_lstm_hybrid.ipynb",
    "interpretability.ipynb",
]

for nb in pipeline:
    input_path = os.path.join(notebooks_dir, nb)
    output_path = os.path.join(notebooks_dir, f"executed_{nb}")

    print(f"\n=== Running {nb} ===")
    pm.execute_notebook(
        input_path,
        output_path,
        parameters={}   # if you want to pass parameters later
    )
    print(f"Finished: {nb}\n")

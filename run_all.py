"""Rebuild the dataset and run all four notebooks in order (outputs saved in place).

Usage:  python run_all.py            (dataset merge + notebooks)
        python run_all.py --skip-data
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOKS = [
    "01_dataset_and_eda.ipynb",
    "02_regression.ipynb",
    "03_classification.ipynb",
    "04_neural_networks_and_application.ipynb",
]

if "--skip-data" not in sys.argv:
    print("Merging per-paper extractions into data/processed/pet_glycolysis_dataset.csv ...", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, "src", "merge_dataset.py")], check=True)
    subprocess.run([sys.executable, os.path.join(HERE, "src", "apply_props.py")], check=True)

for nb in NOTEBOOKS:
    start = time.time()
    print(f"Running {nb} ...", flush=True)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=2400", nb], cwd=os.path.join(HERE, "notebooks"), check=True)
    print(f"  done in {time.time() - start:.0f} s")
print("Finished. Figures are in figures/, result tables in results/.")

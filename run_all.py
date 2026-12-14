"""Execute every project notebook in order (reproducibility).

Usage: python run_all.py
Each notebook is executed in place with jupyter nbconvert. Notebooks that do
not exist yet (later milestones) are skipped with a message.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = [
    "01_scoping_eda.ipynb",
    "02_preparation.ipynb",
    "03_baseline_linear_svm_knn.ipynb",
    "04_trees_ensembles.ipynb",
    "05_evaluation_selection.ipynb",
    "06_text_unsupervised.ipynb",
    "07_interpretation_fairness_final.ipynb",
]

for name in NOTEBOOKS:
    path = ROOT / "notebooks" / name
    if not path.exists():
        print(f"[skip] {name} (not created yet)")
        continue
    print(f"[run ] {name}")
    subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
         "--execute", "--inplace", "--ExecutePreprocessor.timeout=-1", str(path)],
        cwd=path.parent, check=True,
    )
print("All available notebooks executed.")

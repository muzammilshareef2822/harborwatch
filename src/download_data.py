"""Download the Kaggle dataset and copy the CSVs into data/raw."""
import shutil
from pathlib import Path

import kagglehub

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

path = Path(kagglehub.dataset_download("kartik2112/fraud-detection"))
RAW_DIR.mkdir(parents=True, exist_ok=True)

for name in ["fraudTrain.csv", "fraudTest.csv"]:
    shutil.copy(path / name, RAW_DIR / name)
    print("Copied", name)
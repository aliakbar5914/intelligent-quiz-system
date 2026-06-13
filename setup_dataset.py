"""
Download the Kaggle RACE dataset and prepare 80/10/10 splits.
Usage: python setup_dataset.py

Requires: pip install kagglehub
Also requires Kaggle API credentials (~/.kaggle/kaggle.json).
"""

import sys
import shutil
from pathlib import Path

RAW_DIR = Path(__file__).parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Step 1 — Download from Kaggle
# ---------------------------------------------------------------------------
try:
    import kagglehub
except ImportError:
    print("kagglehub not installed. Run: pip install kagglehub")
    sys.exit(1)

print("Downloading RACE dataset from Kaggle (ankitdhiman7/race-dataset)...")
path = kagglehub.dataset_download("ankitdhiman7/race-dataset")
print("Downloaded to:", path)

# ---------------------------------------------------------------------------
# Step 2 — Copy CSV to data/raw/race_dataset.csv
# ---------------------------------------------------------------------------
download_path = Path(path)
csv_files = list(download_path.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in {download_path}. "
        "Check the Kaggle dataset structure."
    )

print("CSV files found:")
for f in csv_files:
    print(" -", f)

# Pick the largest CSV as the main dataset file
main_csv = max(csv_files, key=lambda f: f.stat().st_size)
target   = RAW_DIR / "race_dataset.csv"
shutil.copy(main_csv, target)
print(f"\nCopied '{main_csv.name}' -> {target}")

# ---------------------------------------------------------------------------
# Step 3 — Run prepare_dataset.py to create 80/10/10 splits
# ---------------------------------------------------------------------------
print("\nPreparing 80/10/10 splits...")
import importlib.util, types

src_dir = Path(__file__).parent / "src"
spec    = importlib.util.spec_from_file_location("prepare_dataset", src_dir / "prepare_dataset.py")
prep    = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)
prep.prepare(target)

print("\nSetup complete. Run training with:")
print("  python src/train_all.py --mode sample   # fast test")
print("  python src/train_all.py --mode full     # full training")

"""
check_setup.py - run this if something fails:   python check_setup.py
It checks folders, files and your CSV column names, and tells you what is wrong.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

print("Python version  :", sys.version.split()[0])
print("Project folder  :", ROOT)
print("Terminal folder :", Path.cwd())
print()

for name in ["main.py", "requirements.txt", "src", "data", "data/heart.csv"]:
    print(f"{'OK     ' if (ROOT / name).exists() else 'MISSING'}  {name}")
for name in ["__init__.py", "config.py", "data_understanding.py", "data_cleaning.py", "eda.py", "model_training.py"]:
    print(f"{'OK     ' if (ROOT / 'src' / name).exists() else 'MISSING'}  src/{name}")

print()
try:
    from src import config
    print("OK      'src' can be imported")
    print("OK      COLUMN_MAP found" if hasattr(config, "COLUMN_MAP") else
          "OLD     src/config.py is an old version (no COLUMN_MAP) -> replace it")
except Exception as error:
    print("FAILED  importing src:", error)

print()
csv_path = ROOT / "data" / "heart.csv"
if csv_path.exists():
    try:
        import pandas as pd
        df = pd.read_csv(csv_path, sep=None, engine="python", encoding="utf-8-sig")
        print(f"CSV rows: {len(df)}   columns: {df.shape[1]}")
        print("Column names exactly as Python reads them:", [repr(c) for c in df.columns])
    except Exception as error:
        print("Could not read CSV:", error)
else:
    print("heart.csv not found at", csv_path)

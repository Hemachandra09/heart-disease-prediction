"""
data_understanding.py
Step 1: Load the dataset safely and rename its columns to the names used in this project.
Step 2: Check data quality (missing values, duplicates, wrong data types, unusual values).
"""
import re

import pandas as pd
from src import config


def _normalise(name):
    """'  \ufeffST_Slope ' -> 'stslope'. Removes hidden characters, spaces, quotes, underscores."""
    return re.sub(r"[^a-z0-9]", "", str(name).replace("\ufeff", "").lower())


def standardise_column_names(df):
    """Rename columns like 'cp' -> 'ChestPainType'. Ignores capitals, spaces, quotes, hidden BOM."""
    lookup = {}
    lookup.update({_normalise(k): v for k, v in config.COLUMN_ALIASES.items()})
    lookup.update({_normalise(v): v for v in config.COLUMN_MAP.values()})  # already-correct names
    lookup.update({_normalise(k): v for k, v in config.COLUMN_MAP.items()})  # main mapping wins

    new_names = {}
    for col in df.columns:
        fallback = str(col).replace("\ufeff", "").strip()
        new_names[col] = lookup.get(_normalise(col), fallback)

    renamed = {old: new for old, new in new_names.items() if old != new}
    df = df.rename(columns=new_names)

    if df.columns.duplicated().any():
        raise ValueError(f"After renaming, some columns have the same name: "
                         f"{df.columns[df.columns.duplicated()].tolist()}")
    return df, renamed


def load_data(path=config.DATA_PATH):
    """Read the CSV file. Gives a clear message if something is wrong."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Place your heart.csv inside the 'data' folder of the project."
        )
    try:
        # utf-8-sig removes the hidden BOM character that Excel adds;
        # sep=None lets pandas detect commas, semicolons or tabs by itself.
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    except Exception as error:
        raise RuntimeError(f"Could not read the CSV file: {error}") from error

    if df.empty:
        raise ValueError("The CSV file is empty.")

    original_columns = list(df.columns)
    df, renamed = standardise_column_names(df)

    print("Reading file:", path)
    print(f"Rows: {len(df)}   Columns found in your CSV: {original_columns}")
    if renamed:
        print("Columns renamed:")
        for old, new in renamed.items():
            print(f"   {old!r}  ->  {new}")

    missing_columns = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Required columns still missing after renaming: {missing_columns}\n"
            f"Exact column names Python read (repr shows hidden characters): "
            f"{[repr(c) for c in original_columns]}\n"
            f"File used: {path}\n"
            "Fix: open src/config.py and add the missing name to COLUMN_MAP, "
            "or check that data/heart.csv is the right file."
        )
    return df


def data_quality_report(df):
    """Print and save a report of problems found in the raw data."""
    lines = []

    def add(text=""):
        print(text)
        lines.append(str(text))

    cat_cols = config.categorical_columns(df)
    num_cols = config.numeric_columns(df)

    add("=" * 60)
    add("DATA QUALITY REPORT (raw data, before cleaning)")
    add("=" * 60)
    add(f"Rows: {df.shape[0]}   Columns: {df.shape[1]}")
    add("\n--- First 5 rows ---")
    add(df.head().to_string())
    add("\n--- Data types ---")
    add(df.dtypes.to_string())
    add("\nNote: these columns are stored as numbers but are really CATEGORY CODES "
        f"(0, 1, 2 ...): {cat_cols}\nThe cleaning step converts them to categories.")
    add("\n--- Missing values (NaN) per column ---")
    add(df.isna().sum().to_string())
    add(f"\n--- Duplicate rows ---\n{df.duplicated().sum()}")

    add("\n--- Unusual values ---")
    for col in ["RestingBP", "Cholesterol"]:
        add(f"{col} equal to 0 (impossible for a living person): {(df[col] == 0).sum()}")
    add(f"Oldpeak below 0: {(df['Oldpeak'] < 0).sum()}")
    add(f"Age range: {df['Age'].min()} to {df['Age'].max()}")
    if "NumMajorVessels" in df.columns:
        add(f"NumMajorVessels above 3 (valid values are 0-3; 4 is a known placeholder): "
            f"{(df['NumMajorVessels'] > 3).sum()}")
    if "Thalassemia" in df.columns:
        add(f"Thalassemia equal to 0 (not a valid category in the original data): "
            f"{(df['Thalassemia'] == 0).sum()}")

    add("\n--- Summary statistics (numeric columns) ---")
    add(df[num_cols].describe().round(2).to_string())

    add("\n--- Codes found in category columns ---")
    for col in cat_cols:
        add(f"{col}: {df[col].value_counts().sort_index().to_dict()}")

    add("\n--- Target balance (HeartDisease) ---")
    add(df[config.TARGET].value_counts().sort_index().to_string())

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "data_quality_report.txt").write_text("\n".join(lines), encoding="utf-8")

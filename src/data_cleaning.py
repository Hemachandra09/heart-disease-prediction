"""
data_cleaning.py
Cleans the raw data and writes down every decision in a log.
IMPORTANT: We do NOT fill missing values here. Filling is done later inside the
model pipeline using only training data (this avoids "data leakage").
"""
import numpy as np
import pandas as pd
from src import config


def _to_category_text(series):
    """Turn a column into text categories.
    Numeric codes 0,1,2 become the text "0","1","2". Missing values become "Missing"."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == series.notna().sum():      # the whole column is numeric codes
        text = numeric.round().astype("Int64").astype("string")
    else:                                                  # real text such as "M"/"F"
        text = series.astype("string").str.strip()
    return text.fillna("Missing").astype(str)


def clean_data(df):
    df = df.copy()
    log = [f"Starting rows: {len(df)}"]
    T = config.TARGET

    cat_cols = config.categorical_columns(df)
    num_cols = config.numeric_columns(df)

    # Decision 1: keep only known columns, and say so if anything is left out
    keep = cat_cols + num_cols + [T]
    unknown = [c for c in df.columns if c not in keep]
    df = df[keep].copy()
    if unknown:
        log.append(f"1. Left out unknown columns not used by this project: {unknown}")
    else:
        log.append("1. No unknown columns. Every column in your CSV is used "
                   f"(including extra columns: {[c for c in num_cols + cat_cols if c in config.OPTIONAL_NUMERIC_COLUMNS + config.OPTIONAL_CATEGORICAL_COLUMNS]}).")

    # Decision 2: number columns must really be numbers
    for col in num_cols:
        before = df[col].isna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        log.append(f"2. Converted '{col}' to numeric ({df[col].isna().sum() - before} bad values became NaN).")

    # Decision 3: code columns become categories (so 2 is not treated as "bigger than" 1)
    for col in cat_cols:
        df[col] = _to_category_text(df[col])
    log.append(f"3. Converted code columns to categories: {cat_cols}")

    # Decision 4: target must be numeric 0/1; drop rows without a target
    df[T] = pd.to_numeric(df[T], errors="coerce")
    n_missing_target = df[T].isna().sum()
    df = df.dropna(subset=[T])
    if df[T].max() > 1:
        log.append(f"4. Target had values above 1 ({sorted(df[T].unique())}); "
                   "converted to 0 (none) / 1 (any).")
        df[T] = (df[T] > 0)
    df[T] = df[T].astype(int)
    log.append(f"4. Dropped {n_missing_target} rows with missing target. Target is now 0/1.")

    # Decision 5: impossible zeros -> missing
    for col in ["RestingBP", "Cholesterol"]:
        n_zero = int((df[col] == 0).sum())
        df.loc[df[col] == 0, col] = np.nan
        log.append(f"5. Replaced {n_zero} impossible zero values in '{col}' with NaN (missing).")

    # Decision 6: invalid codes in the extra columns -> missing
    if "NumMajorVessels" in df.columns:
        n_bad = int((df["NumMajorVessels"] > 3).sum())
        df.loc[df["NumMajorVessels"] > 3, "NumMajorVessels"] = np.nan
        log.append(f"6. NumMajorVessels: {n_bad} values above 3 (placeholder code 4) set to NaN. "
                   "Column is KEPT as a numeric feature.")
    if "Thalassemia" in df.columns:
        n_bad = int((df["Thalassemia"] == "0").sum())
        df.loc[df["Thalassemia"] == "0", "Thalassemia"] = "Missing"
        log.append(f"6. Thalassemia: {n_bad} rows with code 0 (not a valid category) set to 'Missing'.")

    # Decision 7: remove exact duplicate rows
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(f"7. Removed {n_dup} duplicate rows. "
               "(Duplicates are removed so the same patient cannot appear in both train and test sets.)")

    # Decision 8: flag missing cholesterol, but only if there is any
    if df["Cholesterol"].isna().any():
        df["Cholesterol_Missing"] = df["Cholesterol"].isna().astype(int)
        log.append("8. Created 'Cholesterol_Missing' column (1 = cholesterol was missing).")
    else:
        log.append("8. No missing cholesterol, so no 'Cholesterol_Missing' column was needed.")

    log.append("9. Negative 'Oldpeak' values (if any) are kept; they are not clearly wrong.")
    log.append("10. Remaining missing numbers are filled with the MEDIAN inside the model pipeline.")
    log.append(f"Final rows: {len(df)}   Final columns: {df.shape[1]}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "cleaning_log.txt").write_text("\n".join(log), encoding="utf-8")
    df.to_csv(config.CLEAN_DATA_PATH, index=False)

    print("\n" + "=" * 60)
    print("DATA CLEANING SUMMARY")
    print("=" * 60)
    print("\n".join(log))
    still_missing = df.isna().sum()[df.isna().sum() > 0]
    print("\nMissing values after cleaning:")
    print(still_missing.to_string() if len(still_missing) else "None")
    return df

"""
config.py
Central place for all settings (file paths, column names, model settings).
If you want to change something, you only change it here.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------- File paths ----------
DATA_PATH = PROJECT_ROOT / "data" / "heart.csv"                # the Kaggle file you downloaded
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "heart_cleaned.csv"  # created by the project
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

# ---------- Column renaming ----------
# Left side = name in your CSV (matching ignores upper/lower case).
# Right side = name used everywhere inside this project.
COLUMN_MAP = {
    "age": "Age",
    "sex": "Sex",
    "cp": "ChestPainType",
    "trestbps": "RestingBP",
    "chol": "Cholesterol",
    "fbs": "FastingBS",
    "restecg": "RestingECG",
    "thalach": "MaxHR",
    "exang": "ExerciseAngina",
    "oldpeak": "Oldpeak",
    "slope": "ST_Slope",
    "ca": "NumMajorVessels",   # extra column: number of major blood vessels (0-3) seen on a scan
    "thal": "Thalassemia",     # only used if your file has it (many versions of the dataset do)
    "target": "HeartDisease",
}

# Other common spellings of the same columns (used only if the main names are not found).
COLUMN_ALIASES = {
    "trtbps": "RestingBP",
    "thalachh": "MaxHR",
    "exng": "ExerciseAngina",
    "slp": "ST_Slope",
    "caa": "NumMajorVessels",
    "thall": "Thalassemia",
    "output": "HeartDisease",
    "num": "HeartDisease",
    "condition": "HeartDisease",
    "gender": "Sex",
}

TARGET = "HeartDisease"  # 1 or 0 (check on your Kaggle page what 1 means)

# ---------- Column groups ----------
# Category columns: numbers here are CODES (e.g. cp = 0,1,2,3), not real quantities.
CATEGORICAL_COLUMNS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
OPTIONAL_CATEGORICAL_COLUMNS = ["Thalassemia"]
# Real numbers
NUMERIC_COLUMNS = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
OPTIONAL_NUMERIC_COLUMNS = ["NumMajorVessels"]

REQUIRED_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS + [TARGET]

# ---------- Model settings ----------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


# ---------- Helper functions: pick only the columns that really exist in the data ----------
def categorical_columns(df):
    return [c for c in CATEGORICAL_COLUMNS + OPTIONAL_CATEGORICAL_COLUMNS if c in df.columns]


def numeric_columns(df):
    return [c for c in NUMERIC_COLUMNS + OPTIONAL_NUMERIC_COLUMNS if c in df.columns]


def model_numeric_columns(df):
    """Numeric columns used by the model (includes the Cholesterol_Missing flag if it exists)."""
    extra = ["Cholesterol_Missing"] if "Cholesterol_Missing" in df.columns else []
    return numeric_columns(df) + extra

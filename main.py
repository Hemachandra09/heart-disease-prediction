"""
main.py  -  RUN THIS FILE from the heart_disease_project folder:   python main.py
Steps: load -> quality check -> clean -> EDA -> model -> evaluate
"""
import sys
from pathlib import Path

# FIX for "No module named 'src'":
# put the folder that contains main.py at the FRONT of Python's search path,
# so 'src' is always found, whatever folder the terminal is currently in.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_project_layout():
    """Stop early with a clear message if the folders are not where they should be."""
    src_dir = PROJECT_ROOT / "src"
    if not src_dir.is_dir():
        print("\nSETUP ERROR: the folder 'src' was not found next to main.py.")
        print(f"main.py is here : {PROJECT_ROOT}")
        print("Files/folders found there:", sorted(p.name for p in PROJECT_ROOT.iterdir()))
        print("Fix: the 'src' folder must be INSIDE the same folder as main.py (check spelling).")
        sys.exit(1)
    try:
        (src_dir / "__init__.py").touch(exist_ok=True)   # makes 'src' a proper package
    except OSError:
        pass
    needed = ["config.py", "data_understanding.py", "data_cleaning.py", "eda.py", "model_training.py"]
    missing = [name for name in needed if not (src_dir / name).exists()]
    if missing:
        print(f"\nSETUP ERROR: these files are missing inside src/: {missing}")
        sys.exit(1)


def main():
    check_project_layout()
    try:
        from src import config
        from src.data_understanding import load_data, data_quality_report
        from src.data_cleaning import clean_data
        from src.eda import run_eda
        from src.model_training import run_modeling

        for folder in (config.FIGURES_DIR, config.RESULTS_DIR, config.MODELS_DIR):
            folder.mkdir(parents=True, exist_ok=True)

        raw = load_data()
        data_quality_report(raw)
        clean = clean_data(raw)
        run_eda(clean)
        run_modeling(clean)
    except FileNotFoundError as error:
        print(f"\nFILE ERROR: {error}")
        sys.exit(1)
    except ValueError as error:
        print(f"\nDATA ERROR: {error}")
        sys.exit(1)
    except ModuleNotFoundError as error:
        if error.name and error.name.split(".")[0] == "src":
            print(f"\nIMPORT ERROR: {error}\nRun  python check_setup.py  and read what it prints.")
        else:
            print(f"\nMISSING LIBRARY: {error}\nRun:  pip install -r requirements.txt")
        sys.exit(1)
    except AttributeError as error:
        print(f"\nOLD/MIXED FILES ERROR: {error}\n"
              "One of your src files is from an older version. Replace ALL files inside src/ "
              "with the ones from the latest zip, then run again.")
        sys.exit(1)
    print("\nDONE! Open the 'outputs' folder to see charts, results and the saved model.")


if __name__ == "__main__":
    main()

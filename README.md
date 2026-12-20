# Heart Disease Prediction Using Boosting Models

AI Minor Project (Boosting) - Python + VS Code

## 1. Problem Statement
Heart disease is a leading cause of death. Doctors need quick screening tools that flag patients who may need further tests. This project predicts whether a patient has heart disease from simple clinical measurements.

## 2. Objective
- Clean and explore the heart disease dataset.
- Compare a simple baseline (Logistic Regression) with boosting models (AdaBoost, Gradient Boosting).
- Judge models mainly by **Recall** (not missing sick patients) and **ROC-AUC**, not only accuracy.
- Study how changing the decision threshold changes missed patients (our own extra question).

## 3. Dataset
Kaggle heart disease CSV (`heart.csv`) with columns: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, (thal), target.
(Add your exact Kaggle dataset link, description and license here - copy them from the dataset page.)
The code renames columns automatically (cp -> ChestPainType, thalach -> MaxHR, target -> HeartDisease, ca -> NumMajorVessels, ...). See `COLUMN_MAP` in `src/config.py`.
Category columns (sex, cp, restecg, exang, slope, thal) are stored as numeric CODES; the project treats them as categories and does not guess their text meaning.
Place the file at `data/heart.csv`.

## 4. Project Structure
```
heart_disease_project/
|-- data/heart.csv            (you download this)
|-- src/ (config, data_understanding, data_cleaning, eda, model_training)
|-- outputs/ (figures, results, models - created automatically)
|-- main.py
|-- requirements.txt
`-- README.md
```

## 5. How to Run
```
pip install -r requirements.txt
python main.py
```

## 6. Method
1. Quality check (missing, duplicates, types, unusual values).
2. Cleaning: codes converted to categories; impossible zeros and invalid codes (ca = 4, thal = 0) treated as missing; duplicates removed; `ca` kept as feature `NumMajorVessels`.
3. Median imputation + scaling + one-hot encoding inside a scikit-learn Pipeline (no data leakage).
4. 80/20 stratified split, 5-fold cross-validation, small grid search for Gradient Boosting.
5. Best model chosen by cross-validation ROC-AUC, then tested once on unseen data.

## 7. Results
(Run the project, then copy YOUR numbers from `outputs/results/test_results.csv` here.)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| ... | ... | ... | ... | ... | ... |

## 8. Key Findings
(Write 3-5 points in your own words using the charts and `eda_summary.txt`.)

## 9. Limitations
- Small dataset (918 rows), so results can change with a different split.
- Category codes are not decoded to text because their meaning differs between Kaggle copies; check your dataset page before interpreting them.
- Check what `target = 1` means on your dataset page and write it here.
- Not a medical device - for learning only.

## 10. Future Improvements
Try XGBoost/LightGBM, use SHAP for explanations, tune the threshold using a validation set, test on a second heart dataset.

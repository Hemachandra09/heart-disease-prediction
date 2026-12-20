"""
model_training.py
Trains and compares 3 models, tunes Gradient Boosting, evaluates on unseen test data.
Models: Logistic Regression (simple baseline), AdaBoost and Gradient Boosting (boosting).
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src import config


def build_preprocessor(df):
    """Fill missing numbers with median + scale them; turn category codes into 0/1 columns."""
    numeric_steps = Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())])
    return ColumnTransformer([
        ("num", numeric_steps, config.model_numeric_columns(df)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), config.categorical_columns(df)),
    ])


def build_models(df):
    rs = config.RANDOM_STATE
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=rs),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=rs),
        "Gradient Boosting": GradientBoostingClassifier(random_state=rs),
    }
    return {name: Pipeline([("prep", build_preprocessor(df)), ("model", est)])
            for name, est in estimators.items()}


def run_modeling(df):
    print("\n" + "=" * 60)
    print("MODEL TRAINING AND EVALUATION")
    print("=" * 60)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]

    # 1) Split: train (80%) to learn, test (20%) kept hidden until the very end
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    print(f"Training rows: {len(X_train)}   Test rows: {len(X_test)}")

    models = build_models(df)
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    # 2) Tune Gradient Boosting with a small grid search (uses training data only)
    print("\nTuning Gradient Boosting (small grid search)...")
    grid = GridSearchCV(
        models["Gradient Boosting"],
        param_grid={"model__n_estimators": [100, 200],
                    "model__learning_rate": [0.05, 0.1],
                    "model__max_depth": [2, 3]},
        scoring="roc_auc", cv=cv, n_jobs=1)
    grid.fit(X_train, y_train)
    print("Best settings:", grid.best_params_)
    models["Gradient Boosting (tuned)"] = clone(grid.best_estimator_)

    # 3) Cross-validation on training data to compare models fairly
    print("\nCross-validation on training data (mean of 5 folds):")
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
               "f1": "f1", "roc_auc": "roc_auc"}
    cv_rows = []
    for name, pipe in models.items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        row = {"Model": name}
        row.update({m.capitalize(): scores[f"test_{m}"].mean() for m in scoring})
        cv_rows.append(row)
    cv_table = pd.DataFrame(cv_rows).set_index("Model").round(3)
    print(cv_table.to_string())
    cv_table.to_csv(config.RESULTS_DIR / "cross_validation_results.csv")

    # Choose the best model using CV ROC-AUC (NOT the test set -> fair choice)
    best_name = cv_table["Roc_auc"].idxmax()
    print(f"\nBest model chosen by cross-validation ROC-AUC: {best_name}")

    # 4) Final evaluation on the hidden test set
    test_rows = []
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        test_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC_AUC": roc_auc_score(y_test, proba)})
    test_table = pd.DataFrame(test_rows).set_index("Model").round(3)
    print("\nTEST SET RESULTS (unseen data):")
    print(test_table.to_string())
    test_table.to_csv(config.RESULTS_DIR / "test_results.csv")

    best_pipe = models[best_name]
    best_pred = best_pipe.predict(X_test)
    best_proba = best_pipe.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, best_pred, target_names=["HeartDisease=0", "HeartDisease=1"])
    print(f"\nClassification report for {best_name}:\n{report}")
    (config.RESULTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    # 5) Charts: confusion matrix, ROC curves, feature importance
    cm = confusion_matrix(y_test, best_pred)
    ConfusionMatrixDisplay(cm, display_labels=["HeartDisease=0", "HeartDisease=1"]).plot(cmap="Blues")
    plt.title(f"Chart 7: Confusion matrix - {best_name}")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "07_confusion_matrix.png", dpi=120); plt.close()

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipe in models.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", label="Random guessing")
    ax.set_title("Chart 8: ROC curves (higher curve = better)")
    ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "08_roc_curves.png", dpi=120); plt.close()

    names = best_pipe.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    est = best_pipe.named_steps["model"]
    values = est.feature_importances_ if hasattr(est, "feature_importances_") else np.abs(est.coef_[0])
    imp = pd.Series(values, index=names).sort_values(ascending=False).head(12)
    imp.to_csv(config.RESULTS_DIR / "feature_importance.csv", header=["importance"])
    plt.figure(figsize=(8, 5))
    imp.sort_values().plot(kind="barh", color="teal")
    plt.title(f"Chart 9: Top features - {best_name}")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "09_feature_importance.png", dpi=120); plt.close()
    print("Top 5 important features:\n" + imp.head(5).round(3).to_string())

    # 6) Extra analysis (our own question): what if we change the decision threshold?
    rows = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        p = (best_proba >= t).astype(int)
        rows.append({"Threshold": t,
                     "Precision": precision_score(y_test, p, zero_division=0),
                     "Recall": recall_score(y_test, p),
                     "Missed_patients": int(((p == 0) & (y_test == 1)).sum())})
    thr = pd.DataFrame(rows).set_index("Threshold").round(3)
    thr.to_csv(config.RESULTS_DIR / "threshold_analysis.csv")
    print("\nThreshold analysis (illustration only, uses test set):\n" + thr.to_string())

    # 7) Plain-English summary written from the real numbers
    tn, fp, fn, tp = cm.ravel()
    summary = (
        f"Best model: {best_name}\n"
        f"Test patients: {len(y_test)} | with HeartDisease = 1: {tp + fn}\n"
        f"Correctly found {tp} of {tp + fn} such patients (recall = {tp / (tp + fn):.2f}).\n"
        f"Missed {fn} of them (false negatives) - the most serious mistake.\n"
        f"Wrongly flagged {fp} patients who have HeartDisease = 0 (false positives).\n"
        f"Overall accuracy = {(tp + tn) / len(y_test):.2f}.")
    print("\n" + "-" * 50 + "\nSIMPLE SUMMARY\n" + summary)
    (config.RESULTS_DIR / "simple_summary.txt").write_text(summary, encoding="utf-8")

    joblib.dump(best_pipe, config.MODELS_DIR / "best_model.joblib")
    print(f"\nModel saved to {config.MODELS_DIR / 'best_model.joblib'}")
    return test_table

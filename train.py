"""Single-source-of-truth training script for the Heart Disease Predictor.

Loads data/raw/heart.csv, aligns categorical feature encodings to match the web
form in app/templates/index.html, evaluates six models via leakage-free
stratified 5-fold cross-validation on the training split only, tunes the top
CV ROC-AUC model with GridSearchCV, evaluates once on the 20% hold-out split,
and saves models/pipeline.joblib and models/metrics.json.
"""

from datetime import datetime, timezone
import json
import os
import platform

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "heart.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PIPELINE_PATH = os.path.join(MODELS_DIR, "pipeline.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
FIGURES_DIR = os.path.join(BASE_DIR, "reports", "figures")
CV_FIG_PATH = os.path.join(FIGURES_DIR, "cv_model_comparison.png")
CM_FIG_PATH = os.path.join(FIGURES_DIR, "holdout_confusion_matrix.png")

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

FORM_ALLOWED_VALUES = {
    "sex": {0, 1},
    "fbs": {0, 1},
    "cp": {0, 1, 2, 3},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {0, 1, 2},
    "ca": {0, 1, 2, 3},
    "thal": {1, 2, 3},
}


def load_and_recode_data(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load raw CSV and recode categorical columns to match the HTML form."""
    df = pd.read_csv(path)

    # Recode UCI Cleveland raw values to match app/templates/index.html form values
    df["cp"] = df["cp"] - 1
    df["slope"] = df["slope"] - 1
    thal_map = {3: 1, 6: 2, 7: 3}
    unmapped_thal = set(df["thal"].dropna().unique()) - set(thal_map.keys())
    assert not unmapped_thal, f"Unexpected thal values before mapping: {unmapped_thal}"
    df["thal"] = df["thal"].map(thal_map)

    for col, allowed in FORM_ALLOWED_VALUES.items():
        observed = set(df[col].dropna().unique())
        assert observed == allowed, (
            f"Column '{col}' values {sorted(observed)} do not match form allowed values {sorted(allowed)}"
        )

    X = df[FEATURE_COLUMNS].copy()
    y = df["target"].astype(int).copy()
    assert set(y.unique()) == {0, 1}, f"Unexpected target values: {set(y.unique())}"
    return X, y


def build_pipeline(estimator) -> Pipeline:
    """Create a leakage-free preprocessing + classification pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def get_candidate_models() -> dict[str, tuple[object, dict]]:
    """Return candidate estimators and their small hyperparameter grids."""
    return {
        "Logistic Regression": (
            LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
            {
                "model__C": [0.01, 0.1, 1.0, 10.0],
                "model__solver": ["lbfgs", "liblinear"],
            },
        ),
        "KNN": (
            KNeighborsClassifier(),
            {
                "model__n_neighbors": [3, 5, 7, 9, 11],
                "model__weights": ["uniform", "distance"],
            },
        ),
        "SVC": (
            SVC(probability=True, random_state=RANDOM_STATE),
            {
                "model__C": [0.1, 1.0, 10.0],
                "model__kernel": ["rbf", "linear"],
                "model__gamma": ["scale", "auto"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [50, 100, 200],
                "model__max_depth": [3, 5, 10, None],
                "model__min_samples_split": [2, 5],
            },
        ),
        "GaussianNB": (
            GaussianNB(),
            {
                "model__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "model__max_depth": [3, 5, 10, None],
                "model__min_samples_split": [2, 5, 10],
            },
        ),
    }


def save_cv_comparison_figure(cv_summary: dict, output_path: str) -> None:
    """Save sorted 5-fold CV ROC-AUC mean +/- std comparison chart."""
    sorted_items = sorted(cv_summary.items(), key=lambda kv: kv[1]["roc_auc_mean"])
    names = [k for k, _ in sorted_items]
    means = [v["roc_auc_mean"] for _, v in sorted_items]
    stds = [v["roc_auc_std"] for _, v in sorted_items]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(
        names,
        means,
        xerr=stds,
        capsize=4,
        color="#6366f1",
        alpha=0.9,
        error_kw={"ecolor": "#1e293b", "elinewidth": 1.2},
    )
    ax.set_xlim(0.5, 1.03)
    ax.set_xlabel("ROC-AUC (5-Fold Stratified CV on Training Split)")
    ax.set_title("Model Comparison — Training 5-Fold CV ROC-AUC (Mean ± Std)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, mean_val, std_val in zip(bars, means, stds):
        ax.text(
            min(mean_val + std_val + 0.008, 1.02),
            bar.get_y() + bar.get_height() / 2,
            f"{mean_val:.4f} ± {std_val:.4f}",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def save_holdout_confusion_matrix(cm: np.ndarray, model_name: str, output_path: str) -> None:
    """Save hold-out confusion matrix plot for the chosen final model."""
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Disease (0)", "Heart Disease (1)"],
    )
    disp.plot(cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Hold-Out Confusion Matrix — {model_name} (n={int(cm.sum())})")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    X, y = load_and_recode_data(RAW_DATA_PATH)
    print(f"Loaded dataset: {X.shape[0]} rows, {X.shape[1]} features")
    print("Categorical recoding assertions passed for:", ", ".join(FORM_ALLOWED_VALUES))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(
        f"Stratified 80/20 split -> train={len(X_train)} (pos={int(y_train.sum())}), "
        f"hold-out={len(X_test)} (pos={int(y_test.sum())})"
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "recall", "f1", "roc_auc"]
    candidates = get_candidate_models()

    cv_summary = {}
    print("\n=== Training-Only Stratified 5-Fold CV Results ===")
    print(f"{'Model':<22} {'Accuracy':<18} {'Recall':<18} {'F1':<18} {'ROC-AUC':<18}")
    print("-" * 94)

    for name, (estimator, _) in candidates.items():
        pipe = build_pipeline(estimator)
        scores = sklearn.model_selection.cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=scoring
        )
        summary = {
            "accuracy_mean": float(scores["test_accuracy"].mean()),
            "accuracy_std": float(scores["test_accuracy"].std()),
            "recall_mean": float(scores["test_recall"].mean()),
            "recall_std": float(scores["test_recall"].std()),
            "f1_mean": float(scores["test_f1"].mean()),
            "f1_std": float(scores["test_f1"].std()),
            "roc_auc_mean": float(scores["test_roc_auc"].mean()),
            "roc_auc_std": float(scores["test_roc_auc"].std()),
        }
        cv_summary[name] = summary
        print(
            f"{name:<22} "
            f"{summary['accuracy_mean']:.4f} +/- {summary['accuracy_std']:.4f}  "
            f"{summary['recall_mean']:.4f} +/- {summary['recall_std']:.4f}  "
            f"{summary['f1_mean']:.4f} +/- {summary['f1_std']:.4f}  "
            f"{summary['roc_auc_mean']:.4f} +/- {summary['roc_auc_std']:.4f}"
        )

    best_name = max(cv_summary, key=lambda k: cv_summary[k]["roc_auc_mean"])
    print(
        f"\nBest model by training CV ROC-AUC: {best_name} "
        f"({cv_summary[best_name]['roc_auc_mean']:.4f})"
    )

    best_estimator, param_grid = candidates[best_name]
    print(f"Running GridSearchCV (scoring='roc_auc', cv={CV_FOLDS}) for {best_name}...")
    grid = GridSearchCV(
        estimator=build_pipeline(best_estimator),
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    )
    grid.fit(X_train, y_train)

    final_pipeline = grid.best_estimator_
    print(f"Best parameters: {grid.best_params_}")
    print(f"Best tuned CV ROC-AUC: {grid.best_score_:.4f}")

    # Single final evaluation on the untouched hold-out set
    y_pred = final_pipeline.predict(X_test)
    y_prob = final_pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    holdout_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": cm.tolist(),
    }

    print("\n=== Final Hold-Out Evaluation (evaluated once) ===")
    print(f"Chosen Model : {best_name}")
    print(f"Accuracy     : {holdout_metrics['accuracy']:.4f}")
    print(f"Precision    : {holdout_metrics['precision']:.4f}")
    print(f"Recall       : {holdout_metrics['recall']:.4f}")
    print(f"F1           : {holdout_metrics['f1']:.4f}")
    print(f"ROC-AUC      : {holdout_metrics['roc_auc']:.4f}")
    print("Confusion Matrix (rows=actual [0,1], cols=pred [0,1]):")
    print(cm)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(final_pipeline, PIPELINE_PATH)
    print(f"\nSaved pipeline to {PIPELINE_PATH}")

    metrics_payload = {
        "chosen_model": best_name,
        "best_params": grid.best_params_,
        "best_cv_roc_auc": float(grid.best_score_),
        "cv_results": cv_summary,
        "holdout_metrics": holdout_metrics,
        "train_size": int(len(X_train)),
        "holdout_size": int(len(X_test)),
        "feature_names": FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "test_size": TEST_SIZE,
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "date": datetime.now(timezone.utc).isoformat(),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved metrics to {METRICS_PATH}")

    os.makedirs(FIGURES_DIR, exist_ok=True)
    save_cv_comparison_figure(cv_summary, CV_FIG_PATH)
    print(f"Saved CV comparison chart to {CV_FIG_PATH}")
    save_holdout_confusion_matrix(cm, best_name, CM_FIG_PATH)
    print(f"Saved hold-out confusion matrix to {CM_FIG_PATH}")


if __name__ == "__main__":
    main()

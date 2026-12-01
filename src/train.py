"""
Step 4: Train and Evaluate the LightGBM Churn Prediction Model.

Loads the stratified train/test splits from `data/`, builds a scikit-learn
Pipeline (OneHotEncoder + LGBMClassifier with balanced class weights), tunes
hyperparameters via 5-fold cross-validation optimizing ROC-AUC, evaluates on the
held-out test set, and saves the trained pipeline, metrics, and evaluation plots.
"""

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TARGET_COL = "Churn"
CONTINUOUS_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]


def build_pipeline(categorical_features: list[str]) -> Pipeline:
    """Create preprocessing + LightGBM classification pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", CONTINUOUS_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )
    preprocessor.set_output(transform="pandas")

    classifier = LGBMClassifier(
        random_state=42,
        class_weight="balanced",
        verbose=-1,
        n_jobs=1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def save_evaluation_plots(y_test: pd.Series, y_pred, y_prob, output_dir: Path) -> None:
    """Save Confusion Matrix and ROC Curve side-by-side."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / ".mplconfig").mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["No Churn", "Churn"],
        cmap="Blues",
        ax=axes[0],
        colorbar=False,
    )
    axes[0].set_title("Confusion Matrix (Test Set)")

    RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[1], name="LightGBM")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Guess")
    axes[1].set_title("ROC Curve (Test Set)")
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_dir / "model_evaluation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]

    categorical_features = [c for c in X_train.columns if c not in CONTINUOUS_FEATURES]
    pipeline = build_pipeline(categorical_features)

    param_distributions = {
        "classifier__n_estimators": [100, 200, 300, 400],
        "classifier__learning_rate": [0.03, 0.05, 0.1],
        "classifier__max_depth": [3, 5, 7, -1],
        "classifier__num_leaves": [15, 31, 63],
        "classifier__min_child_samples": [20, 30, 50],
        "classifier__subsample": [0.8, 1.0],
        "classifier__colsample_bytree": [0.8, 1.0],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=15,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True,
    )

    print("Tuning LightGBM with 5-fold cross-validation (optimizing ROC-AUC)...")
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"Best Parameters: {search.best_params_}")

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "cv_roc_auc": round(float(search.best_score_), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "test_mcc": round(float(matthews_corrcoef(y_test, y_pred)), 4),
        "best_params": search.best_params_,
    }

    print("\n--- Held-Out Test Set Performance ---")
    for k in [
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "test_mcc",
    ]:
        print(f"{k:>15}: {metrics[k]:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "lgbm_churn_pipeline.joblib"
    metrics_path = MODEL_DIR / "metrics.json"
    joblib.dump(best_model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    save_evaluation_plots(y_test, y_pred, y_prob, OUTPUT_DIR)
    print(f"Saved model pipeline to: {model_path}")
    print(f"Saved metrics to:        {metrics_path}")
    print(f"Saved evaluation plot:   {OUTPUT_DIR / 'model_evaluation.png'}")


if __name__ == "__main__":
    main()

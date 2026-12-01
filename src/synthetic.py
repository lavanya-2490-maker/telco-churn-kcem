"""
Phase 2, Step 2: Privacy-Preserving Synthetic Data Generation with CTGAN.

Trains an SDV CTGANSynthesizer on the real training split (`data/train.csv`),
evaluates synthetic data fidelity using SDV's Quality Report (Column Shapes and
Column Pair Trends), generates synthetic train/test sets, and trains an
outsourced LightGBM churn model on synthetic data.
"""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / ".mplconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".mplconfig"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sdv.evaluation import evaluate_quality  # noqa: E402
from sdv.metadata import Metadata  # noqa: E402
from sdv.single_table import CTGANSynthesizer  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold  # noqa: E402

from src.train import CONTINUOUS_FEATURES, TARGET_COL, build_pipeline  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"


def build_telco_metadata(train_df: pd.DataFrame) -> Metadata:
    """Create SDV single-table metadata with explicit categorical target."""
    metadata = Metadata.detect_from_dataframes(data={"telco": train_df})
    for col in train_df.columns:
        if col in CONTINUOUS_FEATURES:
            metadata.update_column(column_name=col, sdtype="numerical")
        else:
            metadata.update_column(column_name=col, sdtype="categorical")
    return metadata


def evaluate_classifier(model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Compute standard churn classification metrics."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_prob)), 4),
        "mcc": round(float(matthews_corrcoef(y, y_pred)), 4),
    }


def save_comparison_plot(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot real vs synthetic distributions across key features."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

    # 1. Churn rate
    churn_comp = pd.DataFrame(
        {
            "Real": real_df[TARGET_COL].value_counts(normalize=True).sort_index() * 100,
            "Synthetic": synth_df[TARGET_COL].value_counts(normalize=True).sort_index() * 100,
        }
    )
    churn_comp.index = ["No Churn (0)", "Churn (1)"]
    churn_comp.plot(kind="bar", ax=axes[0, 0], color=["#2b7bba", "#e68a00"], rot=0)
    axes[0, 0].set_title("Churn Rate: Real vs Synthetic")
    axes[0, 0].set_ylabel("Percentage (%)")

    # 2. Contract type distribution
    contract_comp = pd.DataFrame(
        {
            "Real": real_df["Contract"].value_counts(normalize=True) * 100,
            "Synthetic": synth_df["Contract"].value_counts(normalize=True) * 100,
        }
    ).fillna(0)
    contract_comp.plot(kind="bar", ax=axes[0, 1], color=["#2b7bba", "#e68a00"], rot=15)
    axes[0, 1].set_title("Contract Distribution: Real vs Synthetic")
    axes[0, 1].set_ylabel("Percentage (%)")

    # 3. Tenure histogram
    axes[1, 0].hist(real_df["tenure"], bins=20, alpha=0.55, density=True, label="Real", color="#2b7bba")
    axes[1, 0].hist(synth_df["tenure"], bins=20, alpha=0.55, density=True, label="Synthetic", color="#e68a00")
    axes[1, 0].set_title("Tenure Density: Real vs Synthetic")
    axes[1, 0].set_xlabel("Tenure (Months)")
    axes[1, 0].legend()

    # 4. MonthlyCharges histogram
    axes[1, 1].hist(
        real_df["MonthlyCharges"], bins=20, alpha=0.55, density=True, label="Real", color="#2b7bba"
    )
    axes[1, 1].hist(
        synth_df["MonthlyCharges"], bins=20, alpha=0.55, density=True, label="Synthetic", color="#e68a00"
    )
    axes[1, 1].set_title("Monthly Charges Density: Real vs Synthetic")
    axes[1, 1].set_xlabel("Monthly Charges ($)")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "synthetic_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    np.random.seed(42)
    torch.manual_seed(42)

    real_train = pd.read_csv(DATA_DIR / "train.csv")
    real_test = pd.read_csv(DATA_DIR / "test.csv")

    metadata = build_telco_metadata(real_train)

    print("Training CTGAN synthesizer on real training data (default 300 epochs)...")
    synthesizer = CTGANSynthesizer(metadata, epochs=150, verbose=True)
    synthesizer.fit({"telco": real_train})

    print("Sampling synthetic train and test datasets...")
    synth_train = synthesizer.sample(num_rows=len(real_train))
    if isinstance(synth_train, dict):
        synth_train = list(synth_train.values())[0]
    synth_test = synthesizer.sample(num_rows=len(real_test))
    if isinstance(synth_test, dict):
        synth_test = list(synth_test.values())[0]

    # Ensure integer target & clean numeric bounds
    synth_train[TARGET_COL] = synth_train[TARGET_COL].astype(int)
    synth_test[TARGET_COL] = synth_test[TARGET_COL].astype(int)

    synth_train.to_csv(DATA_DIR / "synthetic_train.csv", index=False)
    synth_test.to_csv(DATA_DIR / "synthetic_test.csv", index=False)

    print("Evaluating SDV synthetic data quality...")
    quality_report = evaluate_quality(
        real_data={"telco": real_train},
        synthetic_data={"telco": synth_train},
        metadata=metadata,
        verbose=False,
    )
    overall_score = round(float(quality_report.get_score()), 4)
    props_df = quality_report.get_properties()
    prop_scores = {
        row["Property"]: round(float(row["Score"]), 4)
        for _, row in props_df.iterrows()
    }

    print(f"\n--- SDV Synthetic Data Quality (CTGAN) ---")
    print(f"Overall Quality Score: {overall_score:.4f}")
    for prop, score in prop_scores.items():
        print(f"  {prop:<20}: {score:.4f}")

    # Train outsourced LightGBM model exclusively on synthetic training data
    X_synth_train = synth_train.drop(columns=[TARGET_COL])
    y_synth_train = synth_train[TARGET_COL]
    X_synth_test = synth_test.drop(columns=[TARGET_COL])
    y_synth_test = synth_test[TARGET_COL]
    X_real_test = real_test.drop(columns=[TARGET_COL])
    y_real_test = real_test[TARGET_COL]

    categorical_features = [c for c in X_synth_train.columns if c not in CONTINUOUS_FEATURES]
    pipeline = build_pipeline(categorical_features)

    param_distributions = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__learning_rate": [0.03, 0.05, 0.1],
        "classifier__max_depth": [3, 5, 7, -1],
        "classifier__num_leaves": [15, 31, 63],
        "classifier__min_child_samples": [20, 30, 50],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True,
    )

    print("\nTraining outsourced LightGBM model on synthetic data...")
    search.fit(X_synth_train, y_synth_train)
    synth_model = search.best_estimator_

    metrics_on_synth = evaluate_classifier(synth_model, X_synth_test, y_synth_test)
    metrics_on_real = evaluate_classifier(synth_model, X_real_test, y_real_test)

    print("\n--- Outsourced LightGBM (Trained on Synthetic Data) ---")
    print("Tested on Synthetic Test:", metrics_on_synth)
    print("Tested on Real Test:     ", metrics_on_real)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(synth_model, MODEL_DIR / "lgbm_synthetic_pipeline.joblib")

    summary = {
        "sdv_overall_quality": overall_score,
        "sdv_properties": prop_scores,
        "synthetic_churn_rate": round(float(synth_train[TARGET_COL].mean()), 4),
        "real_churn_rate": round(float(real_train[TARGET_COL].mean()), 4),
        "model_on_synthetic_test": metrics_on_synth,
        "model_on_real_test": metrics_on_real,
    }
    (MODEL_DIR / "synthetic_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    save_comparison_plot(real_train, synth_train, OUTPUT_DIR)
    print(f"\nSaved synthetic datasets to: {DATA_DIR}")
    print(f"Saved synthetic model to:    {MODEL_DIR / 'lgbm_synthetic_pipeline.joblib'}")
    print(f"Saved comparison plot to:    {OUTPUT_DIR / 'synthetic_comparison.png'}")


if __name__ == "__main__":
    main()

"""
Step 5: Global and Local Churn Explanations using SHAP.

Loads the trained LightGBM pipeline and test set, computes Shapley values with
`shap.TreeExplainer`, aggregates one-hot encoded contributions back to original
feature names, prints global + single-customer insights, and saves SHAP plots
to `outputs/`. Also exposes reusable helpers for the Streamlit dashboard.
"""

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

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


def _clean_encoded_name(col_name: str) -> str:
    """Strip ColumnTransformer prefixes like 'num__' or 'cat__'."""
    if "__" in col_name:
        return col_name.split("__", 1)[1]
    return col_name


def _map_encoded_to_original(col_name: str, original_features: list[str]) -> str:
    """Map an encoded feature name back to its original column name."""
    clean = _clean_encoded_name(col_name)
    if clean in original_features:
        return clean
    # Match longest original feature prefix (e.g., 'InternetService_Fiber optic')
    for feat in sorted(original_features, key=len, reverse=True):
        if clean.startswith(f"{feat}_"):
            return feat
    return clean


def _extract_positive_shap(raw_values: object) -> np.ndarray:
    """Normalize SHAP output across versions to shape (n_samples, n_features)."""
    if isinstance(raw_values, list):
        return np.asarray(raw_values[1])
    arr = np.asarray(raw_values)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def explain_with_shap(pipeline, X: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Compute encoded and aggregated SHAP values for input DataFrame X.

    Returns:
        shap_enc: 2D numpy array of SHAP values for encoded features.
        X_enc_clean: Encoded DataFrame with clean feature names.
        shap_agg_df: DataFrame of SHAP values summed per original feature.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_enc = preprocessor.transform(X)
    clean_cols = [_clean_encoded_name(c) for c in X_enc.columns]
    X_enc_clean = X_enc.copy()
    X_enc_clean.columns = clean_cols

    explainer = shap.TreeExplainer(classifier)
    shap_enc = _extract_positive_shap(explainer.shap_values(X_enc))

    original_features = list(X.columns)
    agg_data: dict[str, np.ndarray] = {feat: np.zeros(len(X)) for feat in original_features}
    for idx, enc_col in enumerate(X_enc.columns):
        orig = _map_encoded_to_original(enc_col, original_features)
        agg_data[orig] = agg_data[orig] + shap_enc[:, idx]

    shap_agg_df = pd.DataFrame(agg_data, index=X.index)
    return shap_enc, X_enc_clean, shap_agg_df


def save_global_plots(
    shap_enc: np.ndarray,
    X_enc_clean: pd.DataFrame,
    shap_agg_df: pd.DataFrame,
    output_dir: Path,
) -> pd.Series:
    """Save global aggregated bar chart and detailed SHAP summary plot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / ".mplconfig").mkdir(parents=True, exist_ok=True)

    mean_abs = shap_agg_df.abs().mean().sort_values(ascending=True)

    # Plot 1: Aggregated Original Feature Importance
    fig, ax = plt.subplots(figsize=(8, 6))
    top_feats = mean_abs.tail(15)
    ax.barh(top_feats.index, top_feats.values, color="#2b7bba")
    ax.set_title("Global Feature Importance (Mean |SHAP Value|)")
    ax.set_xlabel("Average Impact on Churn Prediction (Log-Odds)")
    fig.tight_layout()
    fig.savefig(output_dir / "shap_global_importance.png", dpi=150)
    plt.close(fig)

    # Plot 2: Detailed Beeswarm Plot on Encoded Features
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_enc, X_enc_clean, max_display=15, show=False)
    plt.title("SHAP Summary (Impact Direction on Churn)")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary_detailed.png", dpi=150, bbox_inches="tight")
    plt.close()

    return mean_abs.sort_values(ascending=False)


def save_local_plot(
    customer_row: pd.Series,
    customer_shap: pd.Series,
    churn_prob: float,
    output_dir: Path,
) -> pd.DataFrame:
    """Save a local horizontal bar chart explaining one customer's prediction."""
    top_local = (
        customer_shap.reindex(customer_shap.abs().sort_values(ascending=False).index)
        .head(10)
        .iloc[::-1]
    )

    colors = ["#e05a47" if val > 0 else "#2b7bba" for val in top_local.values]
    labels = [f"{feat} = {customer_row[feat]}" for feat in top_local.index]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(labels, top_local.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"Why This Customer Has {churn_prob * 100:.1f}% Churn Risk (Top 10 Drivers)")
    ax.set_xlabel("SHAP Contribution (Red = Increases Churn, Blue = Reduces Churn)")
    fig.tight_layout()
    fig.savefig(output_dir / "shap_local_example.png", dpi=150)
    plt.close(fig)

    summary_df = pd.DataFrame(
        {
            "feature": top_local.index[::-1],
            "value": [customer_row[f] for f in top_local.index[::-1]],
            "shap_impact": top_local.values[::-1].round(4),
        }
    )
    return summary_df


def main() -> None:
    pipeline = joblib.load(MODEL_DIR / "lgbm_churn_pipeline.joblib")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    X_test = test_df.drop(columns=[TARGET_COL])

    print("Computing SHAP explanations on the test set...")
    shap_enc, X_enc_clean, shap_agg_df = explain_with_shap(pipeline, X_test)
    global_ranking = save_global_plots(shap_enc, X_enc_clean, shap_agg_df, OUTPUT_DIR)

    print("\n--- Top 10 Global Churn Drivers (Mean |SHAP|) ---")
    for feat, score in global_ranking.head(10).items():
        print(f"  {feat:<20} {score:.4f}")

    # Pick a high-risk customer (around 80-90% predicted churn probability) as example.
    probs = pipeline.predict_proba(X_test)[:, 1]
    high_risk_idx = int(np.argmax(probs))
    example_row = X_test.iloc[high_risk_idx]
    example_shap = shap_agg_df.iloc[high_risk_idx]
    example_prob = float(probs[high_risk_idx])

    local_df = save_local_plot(example_row, example_shap, example_prob, OUTPUT_DIR)
    print(f"\n--- Local Example (Test Row #{high_risk_idx}, Churn Prob = {example_prob * 100:.1f}%) ---")
    print(local_df.to_string(index=False))

    print(f"\nSaved SHAP plots to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

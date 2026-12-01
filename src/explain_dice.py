"""
Step 6: Actionable Counterfactual Explanations using DiCE.

Connects `dice-ml` to the trained LightGBM pipeline, locks immutable customer
attributes (e.g., gender, SeniorCitizen, tenure), generates diverse retention
counterfactuals that flip Churn (1) -> No Churn (0), and summarizes only the
recommended feature changes. Exposes reusable helpers for the Streamlit app.
"""

from pathlib import Path

import dice_ml
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TARGET_COL = "Churn"
CONTINUOUS_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

# Features a retention officer cannot realistically alter right now.
IMMUTABLE_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "TotalCharges",
]


def get_actionable_features(all_features: list[str]) -> list[str]:
    """Return features that can be changed in a retention offer."""
    return [f for f in all_features if f not in IMMUTABLE_FEATURES]


class _DicePipelineWrapper:
    """Coerce continuous columns to numeric dtypes for DiCE candidate DataFrames."""

    def __init__(self, pipeline, continuous_features: list[str]):
        self.pipeline = pipeline
        self.continuous_features = continuous_features

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in self.continuous_features:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def predict(self, X: pd.DataFrame):
        return self.pipeline.predict(self._prepare(X))

    def predict_proba(self, X: pd.DataFrame):
        return self.pipeline.predict_proba(self._prepare(X))


def build_dice_explainer(train_df: pd.DataFrame, pipeline, method: str = "random") -> dice_ml.Dice:
    """Initialize a DiCE explainer wrapping the trained scikit-learn pipeline."""
    data_interface = dice_ml.Data(
        dataframe=train_df,
        continuous_features=CONTINUOUS_FEATURES,
        outcome_name=TARGET_COL,
    )
    wrapped_model = _DicePipelineWrapper(pipeline, CONTINUOUS_FEATURES)
    model_interface = dice_ml.Model(
        model=wrapped_model,
        backend="sklearn",
        model_type="classifier",
    )
    return dice_ml.Dice(data_interface, model_interface, method=method)


def generate_retention_counterfactuals(
    explainer: dice_ml.Dice,
    pipeline,
    query_df: pd.DataFrame,
    total_cfs: int = 4,
    features_to_vary: list[str] | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Generate counterfactual retention plans for a single customer DataFrame row.

    Returns:
        cf_df: DataFrame of generated counterfactual profiles + new churn probability.
        changes_summary: List of dicts describing only the changed features per CF.
    """
    if features_to_vary is None:
        features_to_vary = get_actionable_features(list(query_df.columns))

    dice_result = explainer.generate_counterfactuals(
        query_df,
        total_CFs=total_cfs,
        desired_class=0,
        features_to_vary=features_to_vary,
        random_seed=42,
    )

    cf_df = dice_result.cf_examples_list[0].final_cfs_df.copy()
    if TARGET_COL in cf_df.columns:
        cf_features = cf_df.drop(columns=[TARGET_COL])
    else:
        cf_features = cf_df.copy()

    # Align dtypes with query_df before running pipeline prediction.
    for col in query_df.columns:
        cf_features[col] = cf_features[col].astype(query_df[col].dtype)

    new_probs = pipeline.predict_proba(cf_features)[:, 1]
    cf_features["New_Churn_Prob"] = new_probs.round(4)

    orig_row = query_df.iloc[0]
    changes_summary = []
    for idx, row in cf_features.reset_index(drop=True).iterrows():
        diffs = {}
        for col in query_df.columns:
            orig_val = orig_row[col]
            new_val = row[col]
            if isinstance(orig_val, float) or isinstance(new_val, float):
                if round(float(orig_val), 2) != round(float(new_val), 2):
                    diffs[col] = f"{round(float(orig_val), 2)} -> {round(float(new_val), 2)}"
            elif str(orig_val) != str(new_val):
                diffs[col] = f"{orig_val} -> {new_val}"

        changes_summary.append(
            {
                "Plan": f"Option {idx + 1}",
                "Changed_Count": len(diffs),
                "Changes": "; ".join(f"{k}: {v}" for k, v in diffs.items()) or "No change",
                "New_Churn_Prob": f"{row['New_Churn_Prob'] * 100:.1f}%",
            }
        )

    return cf_features, changes_summary


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    pipeline = joblib.load(MODEL_DIR / "lgbm_churn_pipeline.joblib")

    X_test = test_df.drop(columns=[TARGET_COL])
    probs = pipeline.predict_proba(X_test)[:, 1]

    # Reuse the same high-risk example customer from Step 5 (highest predicted risk).
    high_risk_idx = int(probs.argmax())
    query_df = X_test.iloc[[high_risk_idx]].copy()
    orig_prob = float(probs[high_risk_idx])

    print(f"Selected high-risk customer: Test Row #{high_risk_idx} (Churn Prob = {orig_prob * 100:.1f}%)")
    print(f"Immutable features locked: {IMMUTABLE_FEATURES}\n")

    explainer = build_dice_explainer(train_df, pipeline, method="random")
    cf_df, changes_summary = generate_retention_counterfactuals(
        explainer, pipeline, query_df, total_cfs=4
    )

    summary_df = pd.DataFrame(changes_summary)
    print("--- DiCE Actionable Retention Counterfactuals ---")
    print(summary_df.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "dice_example.csv"
    cf_df.to_csv(out_path, index=False)
    print(f"\nSaved full counterfactual profiles to: {out_path}")


if __name__ == "__main__":
    main()

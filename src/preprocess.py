"""
Step 3: Exploratory Data Analysis (EDA) and Data Preprocessing.

Loads the raw Telco Customer Churn CSV, cleans missing/malformed values,
prints key EDA summaries, saves EDA charts to `outputs/`, and creates
stratified 80/20 train/test splits saved in `data/`.
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Use a writable Matplotlib config directory inside outputs/ to avoid cache warnings.
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CONTINUOUS_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COL = "Churn"


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """Load the raw Telco CSV and apply basic cleaning."""
    df = pd.read_csv(csv_path)
    print(f"Raw dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")

    # Drop identifier column so the model cannot memorize customer IDs.
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Convert TotalCharges from string to float; blank strings become NaN.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_total = int(df["TotalCharges"].isna().sum())
    print(f"Missing/blank TotalCharges found: {missing_total}")

    # Customers with blank TotalCharges have tenure == 0, so 0.0 is exact.
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Convert SeniorCitizen (0/1) into readable 'No'/'Yes' categories for uniform handling.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Convert target Churn ('No'/'Yes') into binary 0/1.
    df[TARGET_COL] = df[TARGET_COL].map({"No": 0, "Yes": 1})

    duplicates = int(df.duplicated().sum())
    print(f"Duplicate rows after dropping customerID: {duplicates}")
    print(f"Missing values remaining: {int(df.isna().sum().sum())}")
    return df


def run_eda(df: pd.DataFrame, output_dir: Path) -> None:
    """Print key churn patterns and save clean summary plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / ".mplconfig").mkdir(parents=True, exist_ok=True)

    churn_counts = df[TARGET_COL].value_counts().sort_index()
    churn_rate = df[TARGET_COL].mean() * 100
    print("\n--- Target Distribution ---")
    print(f"No Churn (0): {churn_counts[0]} ({100 - churn_rate:.2f}%)")
    print(f"Churn    (1): {churn_counts[1]} ({churn_rate:.2f}%)")

    print("\n--- Churn Rate by Contract Type ---")
    contract_summary = df.groupby("Contract")[TARGET_COL].agg(["count", "mean"])
    contract_summary["churn_%"] = (contract_summary["mean"] * 100).round(2)
    print(contract_summary[["count", "churn_%"]])

    print("\n--- Churn Rate by Internet Service ---")
    internet_summary = df.groupby("InternetService")[TARGET_COL].agg(["count", "mean"])
    internet_summary["churn_%"] = (internet_summary["mean"] * 100).round(2)
    print(internet_summary[["count", "churn_%"]])

    print("\n--- Numeric Averages by Churn Status ---")
    print(df.groupby(TARGET_COL)[CONTINUOUS_FEATURES].mean().round(2))

    # Plot 1: Overall Churn Distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["No Churn (0)", "Churn (1)"]
    colors = ["#2b7bba", "#e05a47"]
    bars = ax.bar(labels, [churn_counts[0], churn_counts[1]], color=colors, width=0.5)
    ax.set_title("Telco Customer Churn Distribution")
    ax.set_ylabel("Number of Customers")
    for bar, count in zip(bars, [churn_counts[0], churn_counts[1]]):
        pct = count / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 60,
            f"{count} ({pct:.1f}%)",
            ha="center",
            fontsize=10,
        )
    ax.set_ylim(0, max(churn_counts) * 1.15)
    fig.tight_layout()
    fig.savefig(output_dir / "eda_churn_distribution.png", dpi=150)
    plt.close(fig)

    # Plot 2: Churn Rate by Contract & Internet Service
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    (contract_summary["churn_%"]).plot(kind="bar", ax=axes[0], color="#e05a47", rot=15)
    axes[0].set_title("Churn Rate by Contract Type")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, 55)

    (internet_summary["churn_%"]).plot(kind="bar", ax=axes[1], color="#3b8ea5", rot=15)
    axes[1].set_title("Churn Rate by Internet Service")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, 55)

    fig.tight_layout()
    fig.savefig(output_dir / "eda_churn_by_category.png", dpi=150)
    plt.close(fig)

    # Plot 3: Tenure & MonthlyCharges Distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, name, color in [(0, "No Churn", "#2b7bba"), (1, "Churn", "#e05a47")]:
        subset = df[df[TARGET_COL] == label]
        axes[0].hist(subset["tenure"], bins=20, alpha=0.6, label=name, color=color)
        axes[1].hist(subset["MonthlyCharges"], bins=20, alpha=0.6, label=name, color=color)

    axes[0].set_title("Tenure (Months) by Churn")
    axes[0].set_xlabel("Tenure (Months)")
    axes[0].set_ylabel("Customers")
    axes[0].legend()

    axes[1].set_title("Monthly Charges ($) by Churn")
    axes[1].set_xlabel("Monthly Charges ($)")
    axes[1].set_ylabel("Customers")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "eda_numeric_distributions.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved 3 EDA charts to: {output_dir}")


def split_and_save(df: pd.DataFrame, data_dir: Path) -> None:
    """Split into stratified 80% train and 20% test sets and save as CSVs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df[TARGET_COL],
    )
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\nSaved training set: {train_path} ({len(train_df)} rows, churn={train_df[TARGET_COL].mean()*100:.2f}%)")
    print(f"Saved testing set:  {test_path} ({len(test_df)} rows, churn={test_df[TARGET_COL].mean()*100:.2f}%)")


def main() -> None:
    df = load_and_clean(RAW_CSV)
    run_eda(df, OUTPUT_DIR)
    split_and_save(df, DATA_DIR)


if __name__ == "__main__":
    main()

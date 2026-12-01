"""
Interactive Streamlit Dashboard for Telco Customer Churn Prediction & XAI.

Combines Phase 1 & Phase 2:
- In-House (Real) and Outsourced (CTGAN Synthetic) LightGBM prediction modes
- SHAP local & global explanations
- Interactive k-CEM counterfactual ensemble (DiCE-Random, DiCE-Genetic, Growing Spheres)
  with real-time Linear / Hierarchical scoring and weight sliders (Algorithm 1)
- Privacy-preserving CTGAN + KL-divergence alignment & evaluation results
"""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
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
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.explain_dice import CONTINUOUS_FEATURES, IMMUTABLE_FEATURES, TARGET_COL  # noqa: E402
from src.explain_shap import explain_with_shap  # noqa: E402
from src.kcem import KCEMEnsemble, METRIC_COLS  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"


st.set_page_config(
    page_title="Telco Churn Prediction & k-CEM XAI",
    page_icon="📉",
    layout="wide",
)


def _read_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def load_all_data() -> dict[str, pd.DataFrame]:
    data = {
        "real_train": pd.read_csv(DATA_DIR / "train.csv"),
        "real_test": pd.read_csv(DATA_DIR / "test.csv"),
    }
    synth_train_path = DATA_DIR / "synthetic_train.csv"
    synth_test_path = DATA_DIR / "synthetic_test.csv"
    if synth_train_path.exists() and synth_test_path.exists():
        data["synth_train"] = pd.read_csv(synth_train_path)
        data["synth_test"] = pd.read_csv(synth_test_path)
    return data


@st.cache_data
def load_all_metrics() -> dict[str, dict]:
    return {
        "real": _read_json(MODEL_DIR / "metrics.json"),
        "synthetic": _read_json(MODEL_DIR / "synthetic_metrics.json"),
        "kl": _read_json(MODEL_DIR / "kl_alignment_results.json"),
    }


@st.cache_resource
def load_kcem_for_mode(mode_key: str):
    datasets = load_all_data()
    if mode_key == "synthetic" and "synth_train" in datasets:
        pipeline = joblib.load(MODEL_DIR / "lgbm_synthetic_pipeline.joblib")
        kcem = KCEMEnsemble(datasets["synth_train"], datasets["synth_test"], pipeline)
        return pipeline, kcem
    pipeline = joblib.load(MODEL_DIR / "lgbm_churn_pipeline.joblib")
    kcem = KCEMEnsemble(datasets["real_train"], datasets["real_test"], pipeline)
    return pipeline, kcem


def plot_local_shap(customer_row: pd.Series, shap_row: pd.Series, prob: float) -> plt.Figure:
    """Create a local SHAP bar plot for one customer."""
    top_local = (
        shap_row.reindex(shap_row.abs().sort_values(ascending=False).index)
        .head(10)
        .iloc[::-1]
    )
    colors = ["#e05a47" if val > 0 else "#2b7bba" for val in top_local.values]
    labels = [f"{feat} = {customer_row[feat]}" for feat in top_local.index]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.barh(labels, top_local.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"Top Drivers Behind {prob * 100:.1f}% Churn Risk")
    ax.set_xlabel("SHAP Impact (Red = Increases Churn, Blue = Reduces Churn)")
    fig.tight_layout()
    return fig


def render_customer_editor(ref_df: pd.DataFrame, default_row: pd.Series) -> pd.DataFrame:
    """Render sidebar inputs initialized from a chosen customer row."""
    feature_cols = [c for c in ref_df.columns if c != TARGET_COL]
    inputs: dict = {}

    st.sidebar.subheader("Customer Profile")
    for col in feature_cols:
        if col in CONTINUOUS_FEATURES:
            col_min = float(ref_df[col].min())
            col_max = float(ref_df[col].max())
            val = min(max(float(default_row[col]), col_min), col_max)
            if col == "tenure":
                inputs[col] = st.sidebar.slider(
                    "Tenure (months)",
                    min_value=int(col_min),
                    max_value=int(col_max),
                    value=int(round(val)),
                )
            else:
                inputs[col] = st.sidebar.number_input(
                    col,
                    min_value=col_min,
                    max_value=col_max,
                    value=round(val, 2),
                    step=1.0,
                )
        else:
            options = sorted(ref_df[col].dropna().unique().tolist())
            current = default_row[col]
            default_idx = options.index(current) if current in options else 0
            inputs[col] = st.sidebar.selectbox(col, options=options, index=default_idx)

    return pd.DataFrame([inputs])


def main() -> None:
    st.title("📉 Customer Churn Prediction & k-CEM Explainable AI")
    st.caption(
        "Predict churn with **LightGBM**, explain drivers with **SHAP**, "
        "and rank actionable counterfactuals with **k-CEM** across **Real** & **CTGAN Synthetic** settings."
    )

    datasets = load_all_data()
    all_metrics = load_all_metrics()
    has_synthetic = (
        "synth_train" in datasets
        and (MODEL_DIR / "lgbm_synthetic_pipeline.joblib").exists()
    )

    # Sidebar Deployment Mode (First-party Real vs Third-party Synthetic)
    st.sidebar.header("Deployment Mode")
    mode_options = ["In-House (Real Data)"]
    if has_synthetic:
        mode_options.append("Outsourced (CTGAN Synthetic)")
    selected_mode = st.sidebar.radio("Select pipeline:", mode_options)
    mode_key = "synthetic" if "Synthetic" in selected_mode else "real"

    pipeline, kcem = load_kcem_for_mode(mode_key)
    ref_train = datasets["synth_train"] if mode_key == "synthetic" else datasets["real_train"]
    ref_test = datasets["synth_test"] if mode_key == "synthetic" else datasets["real_test"]

    tab_predict, tab_overview, tab_privacy = st.tabs(
        [
            "🔍 Predict & k-CEM Explain",
            "📊 Model & EDA Overview",
            "🔒 Privacy & Synthetic Alignment",
        ]
    )

    with tab_predict:
        X_test = ref_test.drop(columns=[TARGET_COL])
        test_probs = pipeline.predict_proba(X_test)[:, 1]

        st.sidebar.divider()
        st.sidebar.header("Select or Edit Customer")
        preset_mode = st.sidebar.radio(
            "Load starting profile:",
            ["Highest-risk customer", "Pick any test row index"],
        )
        if preset_mode == "Highest-risk customer":
            chosen_idx = int(test_probs.argmax())
        else:
            chosen_idx = int(
                st.sidebar.number_input(
                    "Test row index",
                    min_value=0,
                    max_value=len(X_test) - 1,
                    value=0,
                    step=1,
                )
            )

        customer_df = render_customer_editor(ref_train, X_test.iloc[chosen_idx])
        churn_prob = float(pipeline.predict_proba(customer_df)[0, 1])
        will_churn = churn_prob >= 0.5

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Active Mode", "Synthetic" if mode_key == "synthetic" else "Real (In-House)")
        col2.metric("Predicted Churn Risk", f"{churn_prob * 100:.1f}%")
        col3.metric("Prediction", "Likely to Churn" if will_churn else "Likely to Stay")
        risk_tier = "High" if churn_prob >= 0.7 else ("Medium" if churn_prob >= 0.5 else "Low")
        col4.metric("Risk Tier", risk_tier)

        st.divider()

        left_col, right_col = st.columns([1.0, 1.25])

        with left_col:
            st.subheader("1. Why? (SHAP Local Explanation)")
            _, _, shap_agg_df = explain_with_shap(pipeline, customer_df)
            fig = plot_local_shap(customer_df.iloc[0], shap_agg_df.iloc[0], churn_prob)
            st.pyplot(fig)
            plt.close(fig)

        with right_col:
            st.subheader("2. How to Retain? (k-CEM Ensemble)")
            all_features = list(customer_df.columns)
            locked = st.multiselect(
                "Locked (immutable) features:",
                options=all_features,
                default=IMMUTABLE_FEATURES,
            )
            features_to_vary = [f for f in all_features if f not in locked]

            # Interactive k-CEM scoring controls (Algorithm 1)
            kl_info = all_metrics.get("kl", {})
            preset_choices = ["Equal (0.25 each)", "Sparsity Focus", "Plausibility Focus"]
            if kl_info:
                preset_choices.append("KL-Optimized (Paper)")

            c_mode, c_preset, c_k = st.columns([1.0, 1.2, 0.8])
            score_mode = c_mode.selectbox("Scoring Strategy", ["linear", "hierarchical"])
            weight_preset = c_preset.selectbox("Weight Preset", preset_choices)
            top_k_val = c_k.slider("Top-k Plans", 1, 8, 5)

            if weight_preset == "Sparsity Focus":
                default_w = {"proximity": 0.17, "plausibility": 0.17, "sparsity": 0.50, "diversity": 0.16}
            elif weight_preset == "Plausibility Focus":
                default_w = {"proximity": 0.17, "plausibility": 0.50, "sparsity": 0.17, "diversity": 0.16}
            elif weight_preset == "KL-Optimized (Paper)" and kl_info:
                w_key = "optimal_weights_synth" if mode_key == "synthetic" else "optimal_weights_real"
                default_w = kl_info.get(w_key, {m: 0.25 for m in METRIC_COLS})
            else:
                default_w = {m: 0.25 for m in METRIC_COLS}

            w_cols = st.columns(4)
            weights = {}
            for col_ui, m_name in zip(w_cols, METRIC_COLS):
                weights[m_name] = col_ui.slider(
                    m_name.capitalize(),
                    min_value=0.0,
                    max_value=1.0,
                    value=float(round(default_w.get(m_name, 0.25), 2)),
                    step=0.05,
                    key=f"w_{m_name}_{weight_preset}_{mode_key}",
                )

            # Unique signature so weight sliders re-rank cached pool instantly
            pool_sig = json.dumps(
                {
                    "mode": mode_key,
                    "customer": customer_df.iloc[0].to_dict(),
                    "locked": sorted(locked),
                },
                sort_keys=True,
                default=str,
            )

            if not will_churn:
                st.success(
                    "This customer is already predicted **Likely to Stay** (< 50% churn risk). "
                    "Adjust profile risk factors in the sidebar or select a high-risk customer."
                )
            elif not features_to_vary:
                st.warning("Unlock at least one feature so k-CEM can search for retention options.")
            else:
                if st.button("Generate k-CEM Plans", type="primary"):
                    with st.spinner("Running DiCE-Random, DiCE-Genetic & Growing Spheres..."):
                        pool = kcem.generate_candidate_pool(
                            customer_df,
                            n_per_generator=4,
                            features_to_vary=features_to_vary,
                        )
                        if pool.empty:
                            st.warning("No valid counterfactuals found. Try unlocking more features.")
                        else:
                            scored_pool = kcem.score_candidates(customer_df, pool)
                            st.session_state["kcem_sig"] = pool_sig
                            st.session_state["kcem_scored"] = scored_pool

                if st.session_state.get("kcem_sig") == pool_sig:
                    scored_pool = st.session_state["kcem_scored"]
                    ranked_df = kcem.select_top_k(
                        scored_pool,
                        k=top_k_val,
                        weights=weights,
                        mode=score_mode,
                    )
                    display_df = ranked_df[
                        ["Generator", "Changed_Count", "New_Churn_Prob", "linear_score", "Changes"]
                    ].copy()
                    display_df["New_Churn_Prob"] = (display_df["New_Churn_Prob"] * 100).round(1).astype(str) + "%"
                    display_df["linear_score"] = display_df["linear_score"].round(3)
                    display_df = display_df.rename(
                        columns={
                            "Changed_Count": "Edits",
                            "New_Churn_Prob": "New Risk",
                            "linear_score": "k-CEM Score",
                        }
                    )
                    st.caption(
                        f"Showing top {len(display_df)} of {len(scored_pool)} valid unique candidates "
                        f"({score_mode} mode — move sliders above to re-rank instantly)."
                    )
                    st.dataframe(display_df, width="stretch", hide_index=True)

                    with st.expander("View normalized metric breakdown & full profiles"):
                        st.dataframe(
                            ranked_df[
                                ["Generator", "proximity", "plausibility", "sparsity", "diversity", "Changes"]
                            ],
                            width="stretch",
                            hide_index=True,
                        )

    with tab_overview:
        st.subheader("In-House LightGBM Model Performance (Held-Out Real Test Set)")
        real_m = all_metrics.get("real", {})
        if real_m:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("ROC-AUC", f"{real_m.get('test_roc_auc', 0):.4f}")
            m2.metric("Recall (Churn)", f"{real_m.get('test_recall', 0):.4f}")
            m3.metric("Precision (Churn)", f"{real_m.get('test_precision', 0):.4f}")
            m4.metric("F1-Score", f"{real_m.get('test_f1', 0):.4f}")
            m5.metric("MCC", f"{real_m.get('test_mcc', 0):.4f}")

        st.divider()
        c1, c2 = st.columns(2)
        for col_ui, filename, cap in [
            (c1, "model_evaluation.png", "Confusion Matrix & ROC Curve"),
            (c2, "shap_global_importance.png", "Global SHAP Feature Importance"),
        ]:
            img_path = OUTPUT_DIR / filename
            if img_path.exists():
                col_ui.image(str(img_path), caption=cap)

        c3, c4 = st.columns(2)
        for col_ui, filename, cap in [
            (c3, "eda_churn_by_category.png", "Churn Rate by Contract & Internet Service"),
            (c4, "eda_numeric_distributions.png", "Tenure & Monthly Charges Distribution"),
        ]:
            img_path = OUTPUT_DIR / filename
            if img_path.exists():
                col_ui.image(str(img_path), caption=cap)

    with tab_privacy:
        st.subheader("Privacy-Preserving Outsourced Churn Analysis (CTGAN + KL Alignment)")
        synth_m = all_metrics.get("synthetic", {})
        kl_m = all_metrics.get("kl", {})

        if synth_m or kl_m:
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("CTGAN Quality (SDV)", f"{synth_m.get('sdv_overall_quality', 0):.4f}")
            real_transfer = synth_m.get("model_on_real_test", {})
            k2.metric("Outsourced ROC-AUC (on Real)", f"{real_transfer.get('roc_auc', 0):.4f}")
            k3.metric(
                "KL Divergence (After)",
                f"{kl_m.get('optimized_kl', 0):.4f}",
                delta=f"-{kl_m.get('kl_reduction_pct', 0):.1f}% vs Equal",
                delta_color="inverse",
            )
            k4.metric(
                "SHAP Kendall's Tau (KL-Opt)",
                f"{kl_m.get('kendall_tau_real', {}).get('top_5_kl_opt', 0):.4f}",
            )
            k5.metric(
                "Cluster Coherence (r)",
                f"{kl_m.get('cluster_coherence_corr', 0):.4f}",
            )

        st.divider()
        kl_img = OUTPUT_DIR / "kl_alignment_summary.png"
        if kl_img.exists():
            st.image(
                str(kl_img),
                caption="KL-Divergence Alignment, SHAP Kendall's Tau, and K-Means (K=5) Cluster Coherence",
            )

        p1, p2 = st.columns(2)
        synth_img = OUTPUT_DIR / "synthetic_comparison.png"
        kcem_img = OUTPUT_DIR / "kcem_comparison.png"
        if synth_img.exists():
            p1.image(str(synth_img), caption="Real vs CTGAN Synthetic Data Distributions")
        if kcem_img.exists():
            p2.image(str(kcem_img), caption="k-CEM Generator Mix Across Weight Priorities")


if __name__ == "__main__":
    main()

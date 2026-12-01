"""
Phase 2, Step 4: KL-Divergence Alignment, SHAP Correlation, and Cluster Coherence.

Implements Sections 3.4, 3.5, 4.2, 4.3, and 4.4 of Tonati et al. (2025):
1. Collects k-CEM candidate counterfactual pools on Real and Synthetic churners.
2. Minimizes average KL divergence D_KL(S(w_S) || R(w_R)) via multi-start
   trust-region constrained optimization (`trust-constr`) with Sturges' rule bins.
3. Evaluates Kendall's Tau rank alignment between SHAP feature importance and
   counterfactual feature-change frequencies across Real and Synthetic domains.
4. Evaluates K-Means (K=5) cluster coherence between centroid distance and
   counterfactual delta distance.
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
from scipy.optimize import Bounds, LinearConstraint, minimize  # noqa: E402
from scipy.stats import entropy, kendalltau, pearsonr  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

from src.explain_dice import CONTINUOUS_FEATURES, TARGET_COL  # noqa: E402
from src.explain_shap import explain_with_shap  # noqa: E402
from src.kcem import KCEMEnsemble, METRIC_COLS  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"


def collect_pools_for_domain(
    kcem: KCEMEnsemble,
    X_sample: pd.DataFrame,
    n_per_generator: int = 3,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate and score k-CEM counterfactual pools for a batch of customers."""
    pairs = []
    for idx in range(len(X_sample)):
        q_df = X_sample.iloc[[idx]].copy()
        pool = kcem.generate_candidate_pool(q_df, n_per_generator=n_per_generator)
        if pool.empty:
            continue
        scored = kcem.score_candidates(q_df, pool)
        scored["customer_pos"] = idx
        pairs.append((q_df, scored))
    return pairs


def _soft_feature_weights(scored: pd.DataFrame, w: np.ndarray, tau: float = 0.08) -> np.ndarray:
    """Smooth softmax weights over candidates for differentiable KL optimization."""
    scores = scored[METRIC_COLS].to_numpy(dtype=float) @ w
    logits = -scores / tau
    logits -= np.max(logits)
    probs = np.exp(logits)
    return probs / np.sum(probs)


def compute_average_kl(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    feature_cols: list[str],
    real_weights: np.ndarray | None = None,
    synth_weights: np.ndarray | None = None,
) -> float:
    """
    Compute average KL divergence D_KL(S || R) across all features (Eq. 5).
    Continuous features use Sturges' rule histogram binning.
    """
    eps = 1e-6
    n_samples = max(len(real_df), len(synth_df), 2)
    n_bins = max(4, int(np.ceil(np.log2(n_samples) + 1)))  # Sturges' rule

    kl_values = []
    for col in feature_cols:
        r_vals = real_df[col].to_numpy()
        s_vals = synth_df[col].to_numpy()

        if col in CONTINUOUS_FEATURES:
            r_num = r_vals.astype(float)
            s_num = s_vals.astype(float)
            lo = min(float(r_num.min()), float(s_num.min()))
            hi = max(float(r_num.max()), float(s_num.max()))
            if np.isclose(lo, hi):
                kl_values.append(0.0)
                continue
            bins = np.linspace(lo, hi, n_bins + 1)
            p_hist, _ = np.histogram(r_num, bins=bins, weights=real_weights)
            q_hist, _ = np.histogram(s_num, bins=bins, weights=synth_weights)
        else:
            cats = sorted(set(r_vals.astype(str)) | set(s_vals.astype(str)))
            cat_to_idx = {c: i for i, c in enumerate(cats)}
            p_hist = np.zeros(len(cats), dtype=float)
            q_hist = np.zeros(len(cats), dtype=float)
            rw = np.ones(len(r_vals)) if real_weights is None else real_weights
            sw = np.ones(len(s_vals)) if synth_weights is None else synth_weights
            for val, wt in zip(r_vals.astype(str), rw):
                p_hist[cat_to_idx[val]] += wt
            for val, wt in zip(s_vals.astype(str), sw):
                q_hist[cat_to_idx[val]] += wt

        p_dist = (p_hist + eps) / np.sum(p_hist + eps)
        q_dist = (q_hist + eps) / np.sum(q_hist + eps)
        kl_values.append(float(entropy(q_dist, p_dist)))

    return float(np.mean(kl_values))


def select_hard_topk_from_pairs(
    kcem: KCEMEnsemble,
    pairs: list[tuple[pd.DataFrame, pd.DataFrame]],
    w_vec: np.ndarray,
    k: int = 5,
    mode: str = "linear",
) -> pd.DataFrame:
    """Select top-k counterfactuals per customer using weight vector w_vec."""
    w_dict = {m: float(val) for m, val in zip(METRIC_COLS, w_vec)}
    selected = []
    for _, scored in pairs:
        top_k = kcem.select_top_k(scored, k=k, weights=w_dict, mode=mode)
        selected.append(top_k)
    return pd.concat(selected, ignore_index=True)


def optimize_kl_weights(
    kcem_real: KCEMEnsemble,
    kcem_synth: KCEMEnsemble,
    real_pairs: list[tuple[pd.DataFrame, pd.DataFrame]],
    synth_pairs: list[tuple[pd.DataFrame, pd.DataFrame]],
    feature_cols: list[str],
    n_restarts: int = 25,
    k: int = 5,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Minimize average KL divergence between real and synthetic counterfactuals
    using multi-start trust-region constrained optimization (Section 3.4).
    """
    real_concat = pd.concat([s for _, s in real_pairs], ignore_index=True)
    synth_concat = pd.concat([s for _, s in synth_pairs], ignore_index=True)

    equal_w = np.array([0.25, 0.25, 0.25, 0.25])
    baseline_r = select_hard_topk_from_pairs(kcem_real, real_pairs, equal_w, k=k)
    baseline_s = select_hard_topk_from_pairs(kcem_synth, synth_pairs, equal_w, k=k)
    baseline_kl = compute_average_kl(baseline_r, baseline_s, feature_cols)

    def smooth_objective(x: np.ndarray) -> float:
        w_r = x[:4]
        w_s = x[4:]
        rw_parts = [_soft_feature_weights(s, w_r) for _, s in real_pairs]
        sw_parts = [_soft_feature_weights(s, w_s) for _, s in synth_pairs]
        rw = np.concatenate(rw_parts)
        sw = np.concatenate(sw_parts)
        return compute_average_kl(real_concat, synth_concat, feature_cols, rw, sw)

    # Sum-to-1 constraints for w_R (x[0:4]) and w_S (x[4:8])
    A = np.array(
        [
            [1, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=float,
    )
    constraint = LinearConstraint(A, [1.0, 1.0], [1.0, 1.0])
    bounds = Bounds(np.zeros(8), np.ones(8))

    rng = np.random.default_rng(42)
    best_kl = baseline_kl
    best_wr = equal_w.copy()
    best_ws = equal_w.copy()

    candidates_x = [np.concatenate([equal_w, equal_w])]
    for _ in range(n_restarts):
        r0 = rng.dirichlet(np.ones(4))
        s0 = rng.dirichlet(np.ones(4))
        candidates_x.append(np.concatenate([r0, s0]))

    for x0 in candidates_x:
        res = minimize(
            smooth_objective,
            x0,
            method="trust-constr",
            constraints=[constraint],
            bounds=bounds,
            options={"maxiter": 40, "gtol": 1e-4, "xtol": 1e-4},
        )
        wr = np.clip(res.x[:4], 0.0, 1.0)
        ws = np.clip(res.x[4:], 0.0, 1.0)
        wr /= wr.sum()
        ws /= ws.sum()

        sel_r = select_hard_topk_from_pairs(kcem_real, real_pairs, wr, k=k)
        sel_s = select_hard_topk_from_pairs(kcem_synth, synth_pairs, ws, k=k)
        hard_kl = compute_average_kl(sel_r, sel_s, feature_cols)
        if hard_kl < best_kl:
            best_kl = hard_kl
            best_wr = wr
            best_ws = ws

    return best_wr, best_ws, baseline_kl, best_kl


def compute_shap_change_correlation(
    pipeline,
    pairs: list[tuple[pd.DataFrame, pd.DataFrame]],
    selected_configs: dict[str, pd.DataFrame],
    feature_cols: list[str],
) -> dict[str, float]:
    """Compute Kendall's Tau between SHAP importance and CF feature change frequency."""
    X_orig = pd.concat([q for q, _ in pairs], ignore_index=True)
    _, _, shap_agg = explain_with_shap(pipeline, X_orig)
    shap_importance = shap_agg.abs().mean()[feature_cols].to_numpy()

    # Map each CF row back to its original customer via customer_pos
    taus = {}
    for label, cf_df in selected_configs.items():
        if cf_df.empty:
            taus[label] = 0.0
            continue
        change_counts = np.zeros(len(feature_cols), dtype=float)
        for _, row in cf_df.iterrows():
            orig_row = X_orig.iloc[int(row["customer_pos"])]
            for j, col in enumerate(feature_cols):
                if col in CONTINUOUS_FEATURES:
                    if round(float(orig_row[col]), 2) != round(float(row[col]), 2):
                        change_counts[j] += 1.0
                elif str(orig_row[col]) != str(row[col]):
                    change_counts[j] += 1.0
        tau, _ = kendalltau(shap_importance, change_counts)
        taus[label] = round(float(0.0 if np.isnan(tau) else tau), 4)
    return taus


def compute_cluster_coherence(
    kcem_real: KCEMEnsemble,
    kcem_synth: KCEMEnsemble,
    real_pairs: list[tuple[pd.DataFrame, pd.DataFrame]],
    synth_pairs: list[tuple[pd.DataFrame, pd.DataFrame]],
    best_wr: np.ndarray,
    best_ws: np.ndarray,
    feature_cols: list[str],
    n_clusters: int = 5,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    K-Means (K=5) cluster coherence (Section 3.5 & 4.4):
    Compare Euclidean distance between real/synthetic cluster centroids vs
    Euclidean distance between their mean counterfactual delta vectors (X' - X).
    """
    X_r = pd.concat([q for q, _ in real_pairs], ignore_index=True)
    X_s = pd.concat([q for q, _ in synth_pairs], ignore_index=True)

    r_vecs = kcem_real._encode_for_tree(X_r[feature_cols])
    s_vecs = kcem_real._encode_for_tree(X_s[feature_cols])

    k_r = min(n_clusters, len(X_r))
    k_s = min(n_clusters, len(X_s))
    r_labels = KMeans(n_clusters=k_r, random_state=42, n_init=10).fit_predict(r_vecs)
    s_labels = KMeans(n_clusters=k_s, random_state=42, n_init=10).fit_predict(s_vecs)

    sel_r = select_hard_topk_from_pairs(kcem_real, real_pairs, best_wr, k=5)
    sel_s = select_hard_topk_from_pairs(kcem_synth, synth_pairs, best_ws, k=5)

    r_cf_vecs = kcem_real._encode_for_tree(sel_r[feature_cols])
    s_cf_vecs = kcem_real._encode_for_tree(sel_s[feature_cols])

    r_deltas = r_cf_vecs - r_vecs[sel_r["customer_pos"].astype(int).to_numpy()]
    s_deltas = s_cf_vecs - s_vecs[sel_s["customer_pos"].astype(int).to_numpy()]

    centroid_dists = []
    delta_dists = []
    for c_r in range(k_r):
        r_mask = r_labels == c_r
        r_cf_mask = np.isin(sel_r["customer_pos"].astype(int).to_numpy(), np.where(r_mask)[0])
        if not np.any(r_cf_mask):
            continue
        r_cent = r_vecs[r_mask].mean(axis=0)
        r_dmean = r_deltas[r_cf_mask].mean(axis=0)

        for c_s in range(k_s):
            s_mask = s_labels == c_s
            s_cf_mask = np.isin(sel_s["customer_pos"].astype(int).to_numpy(), np.where(s_mask)[0])
            if not np.any(s_cf_mask):
                continue
            s_cent = s_vecs[s_mask].mean(axis=0)
            s_dmean = s_deltas[s_cf_mask].mean(axis=0)

            centroid_dists.append(float(np.linalg.norm(r_cent - s_cent)))
            delta_dists.append(float(np.linalg.norm(r_dmean - s_dmean)))

    c_arr = np.asarray(centroid_dists)
    d_arr = np.asarray(delta_dists)
    if len(c_arr) >= 3:
        corr, pval = pearsonr(c_arr, d_arr)
    else:
        corr, pval = 0.0, 1.0
    return c_arr, d_arr, round(float(corr), 4), round(float(pval), 4)


def save_kl_summary_plot(
    baseline_kl: float,
    optimized_kl: float,
    best_wr: np.ndarray,
    best_ws: np.ndarray,
    taus_real: dict[str, float],
    taus_synth: dict[str, float],
    c_dists: np.ndarray,
    d_dists: np.ndarray,
    corr: float,
    pval: float,
    output_dir: Path,
) -> None:
    """Save 3-panel summary figure for KL alignment, SHAP Kendall's Tau, and cluster coherence."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Panel 1: KL Divergence Before vs After + Optimized Weights
    x = np.arange(len(METRIC_COLS))
    width = 0.35
    axes[0].bar(x - width / 2, best_wr, width, label="Real Weights (w_R)", color="#2b7bba")
    axes[0].bar(x + width / 2, best_ws, width, label="Synthetic Weights (w_S)", color="#e68a00")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.capitalize() for m in METRIC_COLS], rotation=15)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Optimized Weight")
    axes[0].set_title(f"KL Alignment: {baseline_kl:.4f} → {optimized_kl:.4f}")
    axes[0].legend(fontsize=8)

    # Panel 2: Kendall's Tau SHAP Alignment Heatmap-style grouped bars
    labels = list(taus_real.keys())
    y = np.arange(len(labels))
    axes[1].barh(y - 0.18, [taus_real[k] for k in labels], 0.34, label="Real (R)", color="#2b7bba")
    axes[1].barh(y + 0.18, [taus_synth[k] for k in labels], 0.34, label="Synthetic (S)", color="#e68a00")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels, fontsize=8)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Kendall's Tau vs SHAP Importance")
    axes[1].set_title("SHAP vs Counterfactual Alignment")
    axes[1].legend(fontsize=8)

    # Panel 3: Cluster Centroid Distance vs Counterfactual Delta Distance
    axes[2].scatter(c_dists, d_dists, color="#38a169", alpha=0.75, edgecolor="white")
    if len(c_dists) >= 2:
        m_slope, b_int = np.polyfit(c_dists, d_dists, 1)
        xs = np.linspace(c_dists.min(), c_dists.max(), 50)
        axes[2].plot(xs, m_slope * xs + b_int, color="#e05a47", linewidth=1.8)
    axes[2].set_xlabel("Cluster Centroid Distance (Real vs Synth)")
    axes[2].set_ylabel("CF Delta Distance (Real vs Synth)")
    axes[2].set_title(f"Cluster Coherence (r={corr:.3f}, p={pval:.4f})")

    fig.tight_layout()
    fig.savefig(output_dir / "kl_alignment_summary.png", dpi=150)
    plt.close(fig)


def main() -> None:
    real_train = pd.read_csv(DATA_DIR / "train.csv")
    real_test = pd.read_csv(DATA_DIR / "test.csv")
    synth_train = pd.read_csv(DATA_DIR / "synthetic_train.csv")
    synth_test = pd.read_csv(DATA_DIR / "synthetic_test.csv")

    real_model = joblib.load(MODEL_DIR / "lgbm_churn_pipeline.joblib")
    synth_model = joblib.load(MODEL_DIR / "lgbm_synthetic_pipeline.joblib")

    feature_cols = [c for c in real_test.columns if c != TARGET_COL]

    # Sample 20 predicted high-risk churners from each domain
    X_real_test = real_test[feature_cols]
    X_synth_test = synth_test[feature_cols]
    real_probs = real_model.predict_proba(X_real_test)[:, 1]
    synth_probs = synth_model.predict_proba(X_synth_test)[:, 1]

    real_churn_idx = np.argsort(real_probs)[::-1][:20]
    synth_churn_idx = np.argsort(synth_probs)[::-1][:20]

    X_real_sample = X_real_test.iloc[real_churn_idx].reset_index(drop=True)
    X_synth_sample = X_synth_test.iloc[synth_churn_idx].reset_index(drop=True)

    print("1/4 Generating k-CEM counterfactual pools for 20 Real and 20 Synthetic churners...")
    kcem_real = KCEMEnsemble(real_train, real_test, real_model)
    kcem_synth = KCEMEnsemble(synth_train, synth_test, synth_model)

    real_pairs = collect_pools_for_domain(kcem_real, X_real_sample, n_per_generator=3)
    synth_pairs = collect_pools_for_domain(kcem_synth, X_synth_sample, n_per_generator=3)
    print(f"Collected pools: {len(real_pairs)} real customers, {len(synth_pairs)} synthetic customers")

    print("2/4 Running multi-start trust-region KL-divergence minimization...")
    best_wr, best_ws, baseline_kl, optimized_kl = optimize_kl_weights(
        kcem_real, kcem_synth, real_pairs, synth_pairs, feature_cols, n_restarts=25, k=5
    )

    print(f"\n--- KL Divergence Alignment Result ---")
    print(f"Baseline KL (Equal weights 0.25): {baseline_kl:.4f}")
    print(f"Optimized KL (trust-constr):      {optimized_kl:.4f}")
    print("Optimal Real Weights (w_R):     ", {m: round(float(v), 4) for m, v in zip(METRIC_COLS, best_wr)})
    print("Optimal Synth Weights (w_S):    ", {m: round(float(v), 4) for m, v in zip(METRIC_COLS, best_ws)})

    print("\n3/4 Evaluating SHAP vs Counterfactual Kendall's Tau alignment...")
    real_all = pd.concat([s for _, s in real_pairs], ignore_index=True)
    synth_all = pd.concat([s for _, s in synth_pairs], ignore_index=True)
    equal_w = np.array([0.25, 0.25, 0.25, 0.25])
    sparsity_w = np.array([0.1667, 0.1667, 0.5, 0.1667])

    real_configs = {
        "DiCE-Random": real_all[real_all["Generator"] == "DiCE-Random"],
        "DiCE-Genetic": real_all[real_all["Generator"] == "DiCE-Genetic"],
        "Growing-Spheres": real_all[real_all["Generator"] == "Growing-Spheres"],
        "top_5_equal": select_hard_topk_from_pairs(kcem_real, real_pairs, equal_w, k=5),
        "top_5_sparsity": select_hard_topk_from_pairs(kcem_real, real_pairs, sparsity_w, k=5),
        "top_5_kl_opt": select_hard_topk_from_pairs(kcem_real, real_pairs, best_wr, k=5),
    }
    synth_configs = {
        "DiCE-Random": synth_all[synth_all["Generator"] == "DiCE-Random"],
        "DiCE-Genetic": synth_all[synth_all["Generator"] == "DiCE-Genetic"],
        "Growing-Spheres": synth_all[synth_all["Generator"] == "Growing-Spheres"],
        "top_5_equal": select_hard_topk_from_pairs(kcem_synth, synth_pairs, equal_w, k=5),
        "top_5_sparsity": select_hard_topk_from_pairs(kcem_synth, synth_pairs, sparsity_w, k=5),
        "top_5_kl_opt": select_hard_topk_from_pairs(kcem_synth, synth_pairs, best_ws, k=5),
    }

    taus_real = compute_shap_change_correlation(real_model, real_pairs, real_configs, feature_cols)
    taus_synth = compute_shap_change_correlation(synth_model, synth_pairs, synth_configs, feature_cols)
    print("Kendall's Tau (Real):     ", taus_real)
    print("Kendall's Tau (Synthetic):", taus_synth)

    print("\n4/4 Evaluating K-Means (K=5) cluster coherence...")
    c_dists, d_dists, corr, pval = compute_cluster_coherence(
        kcem_real, kcem_synth, real_pairs, synth_pairs, best_wr, best_ws, feature_cols, n_clusters=5
    )
    print(f"Cluster Coherence: Pearson r = {corr:.4f}, p-value = {pval:.4f} (across {len(c_dists)} cluster pairs)")

    results = {
        "n_real_customers": len(real_pairs),
        "n_synth_customers": len(synth_pairs),
        "baseline_kl": round(baseline_kl, 4),
        "optimized_kl": round(optimized_kl, 4),
        "kl_reduction_pct": round((baseline_kl - optimized_kl) / max(baseline_kl, 1e-9) * 100, 2),
        "optimal_weights_real": {m: round(float(v), 4) for m, v in zip(METRIC_COLS, best_wr)},
        "optimal_weights_synth": {m: round(float(v), 4) for m, v in zip(METRIC_COLS, best_ws)},
        "kendall_tau_real": taus_real,
        "kendall_tau_synth": taus_synth,
        "cluster_coherence_corr": corr,
        "cluster_coherence_pval": pval,
    }
    (MODEL_DIR / "kl_alignment_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    save_kl_summary_plot(
        baseline_kl,
        optimized_kl,
        best_wr,
        best_ws,
        taus_real,
        taus_synth,
        c_dists,
        d_dists,
        corr,
        pval,
        OUTPUT_DIR,
    )
    print(f"\nSaved results to: {MODEL_DIR / 'kl_alignment_results.json'}")
    print(f"Saved plot to:    {OUTPUT_DIR / 'kl_alignment_summary.png'}")


if __name__ == "__main__":
    main()

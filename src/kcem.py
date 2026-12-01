"""
Phase 2, Step 3: k-CEM (k-Counterfactual Ensemble Method).

Implements the counterfactual ensemble framework from Tonati et al. (2025):
- Multi-generator candidate pool: DiCE-Random, DiCE-Genetic, and Growing Spheres (GS)
- Four domain-relevant metrics (lower = better after normalization):
    1. Proximity (geometric mean of normalized L2, L1, L_inf mixed distances)
    2. Plausibility (KDTree nearest-neighbor Euclidean distance to test population)
    3. Sparsity (fraction of modified features)
    4. Diversity (inverted mean pairwise distance within generator group / pool)
- Two interactive selection functions:
    * Linear score: weighted sum sum_i (w_i * m_i)
    * Hierarchical score: top-floor(k * w_i) quota per metric + tie-break refinement
"""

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
from scipy.spatial import KDTree  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder  # noqa: E402

from src.explain_dice import (  # noqa: E402
    CONTINUOUS_FEATURES,
    IMMUTABLE_FEATURES,
    TARGET_COL,
    build_dice_explainer,
    get_actionable_features,
)

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

METRIC_COLS = ["proximity", "plausibility", "sparsity", "diversity"]


def _minmax_norm(values: np.ndarray, floor: float = 0.0) -> np.ndarray:
    """Normalize an array to [floor, 1.0]; returns floor if all values are equal."""
    arr = np.asarray(values, dtype=float)
    vmin, vmax = float(arr.min()), float(arr.max())
    if np.isclose(vmax, vmin):
        return np.full_like(arr, floor, dtype=float)
    scaled = (arr - vmin) / (vmax - vmin)
    if floor > 0:
        return floor + (1.0 - floor) * scaled
    return scaled


def format_changes(orig_row: pd.Series, cf_row: pd.Series, feature_cols: list[str]) -> tuple[int, str]:
    """Return (changed_count, human-readable diff string) for one counterfactual."""
    diffs = []
    for col in feature_cols:
        orig_val = orig_row[col]
        new_val = cf_row[col]
        if col in CONTINUOUS_FEATURES:
            if round(float(orig_val), 2) != round(float(new_val), 2):
                diffs.append(f"{col}: {round(float(orig_val), 2)} -> {round(float(new_val), 2)}")
        elif str(orig_val) != str(new_val):
            diffs.append(f"{col}: {orig_val} -> {new_val}")
    return len(diffs), "; ".join(diffs) or "No change"


class KCEMEnsemble:
    """k-Counterfactual Ensemble Method combining multiple CF generators and scoring."""

    def __init__(self, train_df: pd.DataFrame, test_df: pd.DataFrame, pipeline) -> None:
        self.train_df = train_df.copy()
        self.test_df = test_df.copy()
        self.pipeline = pipeline
        self.feature_cols = [c for c in train_df.columns if c != TARGET_COL]
        self.categorical_cols = [c for c in self.feature_cols if c not in CONTINUOUS_FEATURES]

        # Scale continuous features [0, 1] for fair mixed-type distances and KDTree.
        self.scaler = MinMaxScaler()
        self.scaler.fit(self.train_df[CONTINUOUS_FEATURES])

        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.ohe.fit(self.train_df[self.categorical_cols])

        X_test = self.test_df[self.feature_cols]
        self.kdtree = KDTree(self._encode_for_tree(X_test))

        # Precompute category choices for Growing Spheres sampling.
        self.category_choices = {
            col: sorted(self.train_df[col].dropna().unique().tolist())
            for col in self.categorical_cols
        }

        # Initialize DiCE generators lazily/cleanly.
        self.dice_random = build_dice_explainer(self.train_df, self.pipeline, method="random")
        self.dice_genetic = build_dice_explainer(self.train_df, self.pipeline, method="genetic")

    def _encode_for_tree(self, df: pd.DataFrame) -> np.ndarray:
        """Encode features into a scaled numeric matrix for KDTree plausibility."""
        cont_scaled = self.scaler.transform(df[CONTINUOUS_FEATURES])
        cat_enc = self.ohe.transform(df[self.categorical_cols])
        return np.hstack([cont_scaled, cat_enc])

    def _align_dtypes(self, df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
        out = df[self.feature_cols].copy()
        for col in self.feature_cols:
            if col in CONTINUOUS_FEATURES:
                out[col] = pd.to_numeric(out[col], errors="coerce")
                if pd.api.types.is_integer_dtype(ref_df[col].dtype):
                    out[col] = out[col].round().astype(ref_df[col].dtype)
            else:
                out[col] = out[col].astype(ref_df[col].dtype)
        return out

    def _run_dice(
        self,
        explainer,
        generator_name: str,
        query_df: pd.DataFrame,
        n_cfs: int,
        features_to_vary: list[str],
    ) -> pd.DataFrame:
        try:
            try:
                res = explainer.generate_counterfactuals(
                    query_df,
                    total_CFs=n_cfs,
                    desired_class=0,
                    features_to_vary=features_to_vary,
                    random_seed=42,
                )
            except TypeError:
                res = explainer.generate_counterfactuals(
                    query_df,
                    total_CFs=n_cfs,
                    desired_class=0,
                    features_to_vary=features_to_vary,
                )
            cf_df = res.cf_examples_list[0].final_cfs_df
            if cf_df is None or cf_df.empty:
                return pd.DataFrame()
            cf_df = self._align_dtypes(cf_df, query_df)
            cf_df["Generator"] = generator_name
            return cf_df
        except Exception:
            return pd.DataFrame()

    def _run_growing_spheres(
        self,
        query_df: pd.DataFrame,
        n_cfs: int,
        features_to_vary: list[str],
        n_samples_per_layer: int = 120,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Growing Spheres (Laugel et al., 2019) adapted for mixed tabular data:
        expands spherical shells in scaled continuous space + random actionable
        categorical flips, then returns the top-k valid counterfactuals by L2.
        """
        rng = np.random.default_rng(seed)
        orig_row = query_df.iloc[0]
        orig_cont_scaled = self.scaler.transform(query_df[CONTINUOUS_FEATURES])[0]

        var_cont = [c for c in CONTINUOUS_FEATURES if c in features_to_vary]
        var_cat = [c for c in self.categorical_cols if c in features_to_vary]
        cont_idx = [CONTINUOUS_FEATURES.index(c) for c in var_cont]

        valid_frames = []
        radii = [(0.02, 0.15), (0.15, 0.35), (0.35, 0.65), (0.65, 1.0)]

        for r_min, r_max in radii:
            candidates = pd.DataFrame(
                [orig_row[self.feature_cols].to_dict()] * n_samples_per_layer
            )

            # Perturb actionable continuous features inside spherical shell
            if cont_idx:
                d = len(cont_idx)
                dirs = rng.normal(size=(n_samples_per_layer, d))
                norms = np.linalg.norm(dirs, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                dirs = dirs / norms
                radii_draw = rng.uniform(r_min, r_max, size=(n_samples_per_layer, 1))
                perturbed_scaled = np.tile(orig_cont_scaled, (n_samples_per_layer, 1))
                perturbed_scaled[:, cont_idx] = np.clip(
                    perturbed_scaled[:, cont_idx] + dirs * radii_draw, 0.0, 1.0
                )
                perturbed_orig = self.scaler.inverse_transform(perturbed_scaled)
                for idx_c, col_name in enumerate(CONTINUOUS_FEATURES):
                    if col_name in var_cont:
                        candidates[col_name] = perturbed_orig[:, idx_c]

            # Perturb 1 to 3 actionable categorical features
            if var_cat:
                max_flips = min(3, len(var_cat))
                for i in range(n_samples_per_layer):
                    k_flips = int(rng.integers(1, max_flips + 1))
                    chosen_cats = rng.choice(var_cat, size=k_flips, replace=False)
                    for col in chosen_cats:
                        choices = [c for c in self.category_choices[col] if c != orig_row[col]]
                        if choices:
                            candidates.at[i, col] = rng.choice(choices)

            candidates = self._align_dtypes(candidates, query_df)
            probs = self.pipeline.predict_proba(candidates)[:, 1]
            valid = candidates[probs < 0.5].copy()
            if not valid.empty:
                valid_frames.append(valid)
            if sum(len(v) for v in valid_frames) >= n_cfs * 3:
                break

        if not valid_frames:
            return pd.DataFrame()

        all_valid = pd.concat(valid_frames, ignore_index=True).drop_duplicates()
        # Rank valid GS counterfactuals by L2 proximity and keep top n_cfs.
        l2_dists, _, _ = self._compute_proximity_components(orig_row, all_valid)
        all_valid = all_valid.iloc[np.argsort(l2_dists)[:n_cfs]].copy()
        all_valid["Generator"] = "Growing-Spheres"
        return all_valid

    def _compute_proximity_components(
        self,
        orig_row: pd.Series,
        cf_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute mixed-feature L2, L1, and L_inf proximity (Section 3.6.1)."""
        m = len(self.feature_cols)
        h = len(self.categorical_cols)
        cont_w = (m - h) / m
        cat_w = h / m

        orig_cont = self.scaler.transform(pd.DataFrame([orig_row[CONTINUOUS_FEATURES]]))[0]
        cf_cont = self.scaler.transform(cf_df[CONTINUOUS_FEATURES])
        cont_diff = np.abs(cf_cont - orig_cont)

        orig_cat = orig_row[self.categorical_cols].astype(str).to_numpy()
        cf_cat = cf_df[self.categorical_cols].astype(str).to_numpy()
        cat_diff = (cf_cat != orig_cat).astype(float)

        l2 = np.sqrt(cont_w * np.sum(cont_diff ** 2, axis=1) + cat_w * np.sum(cat_diff, axis=1))
        l1 = cont_w * np.sum(cont_diff, axis=1) + cat_w * np.sum(cat_diff, axis=1)
        linf = np.maximum(
            cont_w * np.max(cont_diff, axis=1),
            cat_w * np.max(cat_diff, axis=1),
        )
        return l2, l1, linf

    def generate_candidate_pool(
        self,
        query_df: pd.DataFrame,
        n_per_generator: int = 5,
        features_to_vary: list[str] | None = None,
    ) -> pd.DataFrame:
        """Generate and deduplicate valid counterfactuals across all generators."""
        if features_to_vary is None:
            features_to_vary = get_actionable_features(self.feature_cols)

        parts = [
            self._run_dice(self.dice_random, "DiCE-Random", query_df, n_per_generator, features_to_vary),
            self._run_dice(self.dice_genetic, "DiCE-Genetic", query_df, n_per_generator, features_to_vary),
            self._run_growing_spheres(query_df, n_per_generator, features_to_vary),
        ]
        non_empty = [p for p in parts if not p.empty]
        if not non_empty:
            return pd.DataFrame()

        pool = pd.concat(non_empty, ignore_index=True)
        pool = pool.drop_duplicates(subset=self.feature_cols, keep="first").reset_index(drop=True)

        # Keep only valid counterfactuals (predicted No Churn, prob < 0.5)
        probs = self.pipeline.predict_proba(pool[self.feature_cols])[:, 1]
        pool["New_Churn_Prob"] = probs.round(4)
        pool = pool[pool["New_Churn_Prob"] < 0.5].reset_index(drop=True)
        return pool

    def score_candidates(self, query_df: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
        """Compute raw and [0, 1] normalized k-CEM metrics (lower = better)."""
        if pool.empty:
            return pool

        scored = pool.copy()
        orig_row = query_df.iloc[0]

        # 1. Proximity: geometric mean of normalized L2, L1, L_inf
        l2, l1, linf = self._compute_proximity_components(orig_row, scored)
        n_l2 = _minmax_norm(l2, floor=1e-6)
        n_l1 = _minmax_norm(l1, floor=1e-6)
        n_linf = _minmax_norm(linf, floor=1e-6)
        prox_raw = (n_l2 * n_l1 * n_linf) ** (1.0 / 3.0)

        # 2. Plausibility: nearest neighbor Euclidean distance in test set via KDTree
        cf_tree_vecs = self._encode_for_tree(scored[self.feature_cols])
        plaus_raw, _ = self.kdtree.query(cf_tree_vecs, k=1)

        # 3. Sparsity: fraction of differing features (Eq. 7)
        n_feats = len(self.feature_cols)
        changed_counts = []
        change_texts = []
        for _, row in scored.iterrows():
            cnt, txt = format_changes(orig_row, row, self.feature_cols)
            changed_counts.append(cnt)
            change_texts.append(txt)
        sparsity_raw = np.asarray(changed_counts, dtype=float) / n_feats

        # 4. Diversity (Eq. 8): mean pairwise distance to other CFs (inverted so lower = more diverse)
        n_cands = len(scored)
        if n_cands <= 1:
            div_dist = np.zeros(n_cands)
        else:
            dists_mat = np.linalg.norm(
                cf_tree_vecs[:, None, :] - cf_tree_vecs[None, :, :], axis=2
            )
            div_dist = dists_mat.sum(axis=1) / (n_cands - 1)

        scored["Changed_Count"] = changed_counts
        scored["Changes"] = change_texts
        scored["raw_proximity"] = prox_raw.round(4)
        scored["raw_plausibility"] = np.asarray(plaus_raw).round(4)
        scored["raw_sparsity"] = sparsity_raw.round(4)
        scored["raw_diversity"] = div_dist.round(4)

        scored["proximity"] = _minmax_norm(prox_raw)
        scored["plausibility"] = _minmax_norm(plaus_raw)
        scored["sparsity"] = _minmax_norm(sparsity_raw)
        # Invert diversity distance so 0 = most diverse (lowest score is best)
        scored["diversity"] = 1.0 - _minmax_norm(div_dist) if n_cands > 1 else 0.0

        return scored

    def select_top_k(
        self,
        scored_df: pd.DataFrame,
        k: int = 5,
        weights: dict[str, float] | None = None,
        mode: str = "linear",
    ) -> pd.DataFrame:
        """
        Rank and return top-k counterfactuals using Linear or Hierarchical scoring.
        """
        if scored_df.empty:
            return scored_df

        if weights is None:
            weights = {m: 0.25 for m in METRIC_COLS}

        # Normalize weights to sum to 1.0
        total_w = sum(max(0.0, float(weights.get(m, 0.0))) for m in METRIC_COLS)
        if total_w <= 0:
            norm_w = {m: 0.25 for m in METRIC_COLS}
        else:
            norm_w = {m: max(0.0, float(weights.get(m, 0.0))) / total_w for m in METRIC_COLS}

        df = scored_df.copy()
        df["linear_score"] = sum(norm_w[m] * df[m] for m in METRIC_COLS)

        if mode == "linear":
            return df.sort_values("linear_score", ascending=True).head(k).reset_index(drop=True)

        if mode == "hierarchical":
            # Phase 1: Quota allocation S_i = Top(floor(k * w_i), D, metric_i)
            selected_indices: list[int] = []
            for m in METRIC_COLS:
                quota = int(np.floor(k * norm_w[m]))
                if quota > 0:
                    top_m = df.sort_values(m, ascending=True).head(quota).index.tolist()
                    for idx in top_m:
                        if idx not in selected_indices:
                            selected_indices.append(idx)

            # Priority order of metrics (highest weight first)
            priority_cols = sorted(METRIC_COLS, key=lambda m: norm_w[m], reverse=True)

            # Fill if overlaps/rounding left fewer than k candidates
            if len(selected_indices) < min(k, len(df)):
                remaining = df.drop(index=selected_indices).sort_values(
                    by=priority_cols, ascending=True
                )
                for idx in remaining.index.tolist():
                    selected_indices.append(idx)
                    if len(selected_indices) >= min(k, len(df)):
                        break

            # Phase 2: Refinement by descending weight priority if > k
            subset = df.loc[selected_indices].sort_values(by=priority_cols, ascending=True)
            return subset.head(k).reset_index(drop=True)

        raise ValueError(f"Unknown selection mode: {mode}")


def save_kcem_plot(results_by_config: dict[str, pd.DataFrame], output_dir: Path) -> None:
    """Visualize generator membership share across k-CEM weight configurations."""
    generators = ["DiCE-Random", "DiCE-Genetic", "Growing-Spheres"]
    counts = {}
    for label, top_df in results_by_config.items():
        vc = top_df["Generator"].value_counts()
        counts[label] = [int(vc.get(g, 0)) for g in generators]

    plot_df = pd.DataFrame(counts, index=generators).T
    fig, ax = plt.subplots(figsize=(9, 4.8))
    plot_df.plot(kind="bar", stacked=True, ax=ax, color=["#2b7bba", "#38a169", "#e68a00"], rot=12)
    ax.set_title("k-CEM Top-5 Generator Mix Across Weight Priorities")
    ax.set_ylabel("Number of Selected Counterfactuals")
    ax.legend(title="Generator")
    fig.tight_layout()
    fig.savefig(output_dir / "kcem_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    pipeline = joblib.load(MODEL_DIR / "lgbm_churn_pipeline.joblib")

    X_test = test_df.drop(columns=[TARGET_COL])
    probs = pipeline.predict_proba(X_test)[:, 1]
    high_risk_idx = int(probs.argmax())
    query_df = X_test.iloc[[high_risk_idx]].copy()

    print(f"Building k-CEM ensemble for Test Row #{high_risk_idx} (Churn Prob = {probs[high_risk_idx]*100:.1f}%)...")
    kcem = KCEMEnsemble(train_df, test_df, pipeline)

    pool = kcem.generate_candidate_pool(query_df, n_per_generator=5)
    print(f"Total valid unique counterfactuals collected: {len(pool)}")
    print("By generator:", pool["Generator"].value_counts().to_dict())

    scored = kcem.score_candidates(query_df, pool)

    configs = {
        "Equal (Linear)": ({"proximity": 0.25, "plausibility": 0.25, "sparsity": 0.25, "diversity": 0.25}, "linear"),
        "Sparsity Priority": ({"proximity": 0.1667, "plausibility": 0.1667, "sparsity": 0.5, "diversity": 0.1667}, "linear"),
        "Plausibility Priority": ({"proximity": 0.1667, "plausibility": 0.5, "sparsity": 0.1667, "diversity": 0.1667}, "linear"),
        "Equal (Hierarchical)": ({"proximity": 0.25, "plausibility": 0.25, "sparsity": 0.25, "diversity": 0.25}, "hierarchical"),
    }

    results_for_plot = {}
    display_cols = ["Generator", "Changed_Count", "New_Churn_Prob", "linear_score", "Changes"]
    for name, (w, mode) in configs.items():
        top_k = kcem.select_top_k(scored, k=5, weights=w, mode=mode)
        results_for_plot[name] = top_k
        print(f"\n--- Top-5 ({name}) ---")
        print(top_k[display_cols].to_string(index=False))

    save_kcem_plot(results_for_plot, OUTPUT_DIR)
    scored.to_csv(OUTPUT_DIR / "kcem_pool_example.csv", index=False)
    print(f"\nSaved k-CEM plot to: {OUTPUT_DIR / 'kcem_comparison.png'}")
    print(f"Saved scored pool to: {OUTPUT_DIR / 'kcem_pool_example.csv'}")


if __name__ == "__main__":
    main()

"""Branch 1: Similarity retrieval, tie-aware HNSW Recall@3, selective prediction, and latency."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.neighbors import KDTree, NearestNeighbors
from sklearn.neural_network import MLPRegressor


def _compute_retrieval_scores(
    retrieved_labels: np.ndarray,
    y_query: np.ndarray,
    k_list: Tuple[int, ...],
    prefix: str = "",
) -> Dict[str, float]:
    """Compute Precision@k and MRR for a given subset of query alerts."""
    if len(y_query) == 0:
        out = {f"{prefix}Precision@{k}": float("nan") for k in k_list}
        out[f"{prefix}MRR"] = float("nan")
        return out

    matches = retrieved_labels == y_query[:, None]
    metrics: Dict[str, float] = {}
    for k in k_list:
        metrics[f"{prefix}Precision@{k}"] = float(matches[:, :k].mean())

    rr = np.zeros(len(y_query), dtype=np.float64)
    for i in range(len(y_query)):
        hit_positions = np.where(matches[i])[0]
        if len(hit_positions) > 0:
            rr[i] = 1.0 / (hit_positions[0] + 1.0)
    metrics[f"{prefix}MRR"] = float(rr.mean())
    return metrics


def evaluate_retrieval(
    X_train_emb: np.ndarray,
    y_train: np.ndarray,
    X_test_emb: np.ndarray,
    y_test: np.ndarray,
    k_list: Tuple[int, ...] = (1, 3, 5),
) -> Tuple[Dict[str, float], NearestNeighbors, np.ndarray, np.ndarray]:
    """Compute pooled AND MitM-only Precision@k and MRR over held-out test queries.

    Uses exact FAISS IndexFlatL2 (when installed) or brute-force NearestNeighbors to avoid
    O(N^2) KDTree degeneration on low-dimensional discrete/tied stateful features.
    """
    max_k = max(k_list)
    nn = NearestNeighbors(n_neighbors=max_k, metric="euclidean", algorithm="brute", n_jobs=-1)
    nn.fit(X_train_emb)

    try:
        import faiss  # type: ignore

        X_tr_f32 = np.ascontiguousarray(X_train_emb.astype(np.float32))
        X_te_f32 = np.ascontiguousarray(X_test_emb.astype(np.float32))
        flat = faiss.IndexFlatL2(X_tr_f32.shape[1])
        flat.add(X_tr_f32)
        dists_sq, indices = flat.search(X_te_f32, max_k)
        distances = np.sqrt(np.maximum(dists_sq, 0.0))
    except ImportError:
        distances, indices = nn.kneighbors(X_test_emb)

    retrieved_labels = y_train[indices]
    metrics = _compute_retrieval_scores(retrieved_labels, y_test, k_list, prefix="")

    mitm_mask = y_test == 1
    metrics.update(
        _compute_retrieval_scores(
            retrieved_labels[mitm_mask], y_test[mitm_mask], k_list, prefix="MitM_"
        )
    )

    benign_mask = y_test == 0
    metrics.update(
        _compute_retrieval_scores(
            retrieved_labels[benign_mask], y_test[benign_mask], k_list, prefix="Benign_"
        )
    )
    return metrics, nn, distances, indices


def _exact_knn_faiss_or_brute(
    X_train: np.ndarray, X_test: np.ndarray, k: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean k-NN via FAISS IndexFlatL2 (fast) with brute-force NearestNeighbors fallback."""
    try:
        import faiss  # type: ignore

        X_tr_f32 = np.ascontiguousarray(X_train.astype(np.float32))
        X_te_f32 = np.ascontiguousarray(X_test.astype(np.float32))
        flat = faiss.IndexFlatL2(X_tr_f32.shape[1])
        flat.add(X_tr_f32)
        d_sq, idx = flat.search(X_te_f32, k)
        return np.sqrt(np.maximum(d_sq, 0.0)), idx
    except ImportError:
        nn = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="brute")
        nn.fit(X_train)
        return nn.kneighbors(X_test)


def evaluate_retrieval_diagnostics(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    X_train_pca: np.ndarray,
    X_test_pca: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    k: int = 3,
) -> Dict[str, Any]:
    """Audit PCA neighborhood preservation, distance-tie-aware HNSW Recall@3, and NN distances."""
    dists_raw, idx_raw = _exact_knn_faiss_or_brute(X_train_scaled, X_test_scaled, k)
    dists_pca, idx_pca_exact = _exact_knn_faiss_or_brute(X_train_pca, X_test_pca, k)

    ret_metrics, _, _, _ = evaluate_retrieval(
        X_train_pca, y_train, X_test_pca, y_test, k_list=(1, 3, 5)
    )

    # Mean Jaccard overlap between Raw-space Top-3 and PCA(16) Top-3 neighbor sets
    jaccards = np.empty(len(y_test), dtype=np.float64)
    for i in range(len(y_test)):
        s_raw = set(idx_raw[i].tolist())
        s_pca = set(idx_pca_exact[i].tolist())
        jaccards[i] = len(s_raw & s_pca) / max(len(s_raw | s_pca), 1)

    mitm_mask = y_test == 1

    # FAISS HNSW Recall@3 vs Exact Brute-Force k-NN on actual held-out test set
    X_tr_f32 = np.ascontiguousarray(X_train_pca.astype(np.float32))
    X_te_f32 = np.ascontiguousarray(X_test_pca.astype(np.float32))
    dim = X_tr_f32.shape[1]

    try:
        import faiss  # type: ignore

        hnsw = faiss.IndexHNSWFlat(dim, 32)
        hnsw.hnsw.efSearch = 32
        hnsw.add(X_tr_f32)
        _, idx_ann = hnsw.search(X_te_f32, k)
        ann_backend = "FAISS IndexHNSWFlat (M=32, efSearch=32)"
    except ImportError:
        tree = KDTree(X_tr_f32, leaf_size=40)
        _, idx_ann = tree.query(X_te_f32, k=k)
        ann_backend = "KDTree fallback (leaf_size=40)"

    # Exact float64 Euclidean distances for both exact and HNSW top-k so tie-handling is exact
    X_tr_f64 = X_train_pca.astype(np.float64)
    X_te_f64 = X_test_pca.astype(np.float64)
    d_exact_kth = np.linalg.norm(X_tr_f64[idx_pca_exact[:, k - 1]] - X_te_f64, axis=1)

    recalls_strict = np.empty(len(y_test), dtype=np.float64)
    recalls_dist_tie = np.empty(len(y_test), dtype=np.float64)
    for i in range(len(y_test)):
        s_exact = set(idx_pca_exact[i].tolist())
        ann_ids = idx_ann[i].tolist()
        recalls_strict[i] = len(s_exact & set(ann_ids)) / float(k)

        # Distance-based tie handling: valid top-k match if d <= d_exact_3rd + 1e-9
        valid_hits = 0
        seen_ids = set()
        for nid in ann_ids:
            if nid < 0 or nid in seen_ids:
                continue
            seen_ids.add(nid)
            d_ann = float(np.linalg.norm(X_tr_f64[nid] - X_te_f64[i]))
            if (nid in s_exact) or (d_ann <= d_exact_kth[i] + 1e-9):
                valid_hits += 1
        recalls_dist_tie[i] = min(valid_hits, k) / float(k)

    nn1_scaled = dists_raw[:, 0]
    nn1_pca = dists_pca[:, 0]

    return {
        "n_test_total": int(len(y_test)),
        "n_test_mitm": int(mitm_mask.sum()),
        "n_test_benign": int((~mitm_mask).sum()),
        "pooled_retrieval": {
            "Precision@1": round(ret_metrics["Precision@1"], 4),
            "Precision@3": round(ret_metrics["Precision@3"], 4),
            "Precision@5": round(ret_metrics["Precision@5"], 4),
            "MRR": round(ret_metrics["MRR"], 4),
        },
        "mitm_only_retrieval": {
            "MitM_Precision@1": round(ret_metrics["MitM_Precision@1"], 4),
            "MitM_Precision@3": round(ret_metrics["MitM_Precision@3"], 4),
            "MitM_Precision@5": round(ret_metrics["MitM_Precision@5"], 4),
            "MitM_MRR": round(ret_metrics["MitM_MRR"], 4),
        },
        "benign_only_retrieval": {
            "Benign_Precision@1": round(ret_metrics["Benign_Precision@1"], 4),
            "Benign_Precision@3": round(ret_metrics["Benign_Precision@3"], 4),
            "Benign_MRR": round(ret_metrics["Benign_MRR"], 4),
        },
        "raw_vs_pca_top3_jaccard_mean": round(float(jaccards.mean()), 4),
        "raw_vs_pca_top3_jaccard_mitm": round(float(jaccards[mitm_mask].mean()), 4)
        if np.any(mitm_mask)
        else float("nan"),
        "ann_backend": ann_backend,
        "faiss_hnsw_recall_at_3_distance_tie_aware": round(float(recalls_dist_tie.mean()), 4),
        "faiss_hnsw_recall_at_3_distance_tie_aware_mitm": round(
            float(recalls_dist_tie[mitm_mask].mean()), 4
        )
        if np.any(mitm_mask)
        else float("nan"),
        "faiss_hnsw_recall_at_3_strict_index": round(float(recalls_strict.mean()), 4),
        "nearest_train_to_test_dist_scaled": {
            "min": round(float(np.min(nn1_scaled)), 6),
            "p05": round(float(np.percentile(nn1_scaled, 5)), 6),
            "median": round(float(np.median(nn1_scaled)), 6),
            "p95": round(float(np.percentile(nn1_scaled, 95)), 6),
            "pct_within_0_01": round(float((nn1_scaled <= 0.01).mean()), 6),
        },
        "nearest_train_to_test_dist_pca16": {
            "min": round(float(np.min(nn1_pca)), 6),
            "p05": round(float(np.percentile(nn1_pca, 5)), 6),
            "median": round(float(np.median(nn1_pca)), 6),
            "p95": round(float(np.percentile(nn1_pca, 95)), 6),
            "pct_within_0_01": round(float((nn1_pca <= 0.01).mean()), 6),
        },
    }


def evaluate_selective_prediction(
    system_name: str,
    rf_probs: np.ndarray,
    val_threshold: float,
    y_test: np.ndarray,
    X_train_pca: np.ndarray,
    y_train: np.ndarray,
    X_test_pca: np.ndarray,
    coverages: Iterable[float] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00),
    k: int = 3,
) -> pd.DataFrame:
    """Compare selective prediction (coverage vs error & F1) across RF, Retrieval, and Combined."""
    dists, nbrs = _exact_knn_faiss_or_brute(X_train_pca, X_test_pca, k)

    nbr_labels = y_train[nbrs]  # (n_test, k)
    mean_dist = dists.mean(axis=1)
    # Normalize mean distance into [0, 1] using rank percentiles (robust to outliers)
    dist_rank_norm = pd.Series(mean_dist).rank(pct=True).values

    # RF predictions using validation-tuned threshold
    rf_preds = (rf_probs >= val_threshold).astype(int)
    rf_margin = np.abs(rf_probs - 0.5)

    # Retrieval-only predictions & confidence score:
    # Majority vote of top-k neighbors; higher agreement + smaller distance = higher confidence
    nbr_mitm_frac = nbr_labels.mean(axis=1)
    ret_preds = (nbr_mitm_frac >= 0.5).astype(int)
    nbr_self_agree = np.maximum(nbr_mitm_frac, 1.0 - nbr_mitm_frac)  # 1.0 if 3/3 agree, 0.667 if 2/3
    ret_score = nbr_self_agree - 0.5 * dist_rank_norm

    # Combined score: RF confidence margin + fraction of top-k neighbors agreeing with RF prediction
    nbr_agree_with_rf = (nbr_labels == rf_preds[:, None]).mean(axis=1)
    combined_score = (2.0 * rf_margin) + nbr_agree_with_rf - 0.15 * dist_rank_norm

    strategies = [
        ("RF Confidence Margin |p - 0.5|", rf_margin, rf_preds),
        ("Retrieval-Only (Top-3 Agreement + Distance)", ret_score, ret_preds),
        ("Combined (RF Confidence + Neighbor Agreement)", combined_score, rf_preds),
    ]

    n_total = len(y_test)
    rows: List[Dict[str, Any]] = []
    for strat_name, score_vec, pred_vec in strategies:
        order = np.argsort(-score_vec, kind="mergesort")
        for cov in coverages:
            n_keep = max(1, int(round(cov * n_total)))
            sel = order[:n_keep]
            yt = y_test[sel]
            yp = pred_vec[sel]
            err = float((yt != yp).mean())
            f1_v = float(f1_score(yt, yp, zero_division=0))
            prec_v = float(precision_score(yt, yp, zero_division=0))
            rec_v = float(recall_score(yt, yp, zero_division=0))
            rows.append(
                {
                    "System": system_name,
                    "Strategy": strat_name,
                    "Target_Coverage": round(float(cov), 2),
                    "Actual_Coverage": round(float(n_keep / n_total), 4),
                    "N_Accepted": int(n_keep),
                    "MitM_Count_Accepted": int((yt == 1).sum()),
                    "Error_Rate": round(err, 4),
                    "F1_Accepted": round(f1_v, 4),
                    "Precision_Accepted": round(prec_v, 4),
                    "Recall_Accepted": round(rec_v, 4),
                }
            )

    return pd.DataFrame(rows)


def plot_selective_prediction(df_sel: pd.DataFrame, out_path: Path) -> None:
    """Save 300-DPI figure showing Coverage vs Error Rate and Coverage vs F1 across evaluated systems."""
    systems = list(dict.fromkeys(df_sel["System"].tolist()))
    if not systems:
        return
    style_map = {
        "RF Confidence Margin |p - 0.5|": ("#1f5a99", "o", "-"),
        "Retrieval-Only (Top-3 Agreement + Distance)": ("#c05621", "s", "--"),
        "Combined (RF Confidence + Neighbor Agreement)": ("#059669", "^", "-"),
    }

    n_sys = len(systems)
    fig, axes = plt.subplots(2, n_sys, figsize=(5.6 * n_sys, 7.6), sharex=True, squeeze=False)
    for col_i, sys_name in enumerate(systems):
        sub = df_sel[df_sel["System"] == sys_name]
        ax_err = axes[0, col_i]
        ax_f1 = axes[1, col_i]

        for strat, (color, marker, ls) in style_map.items():
            s = sub[sub["Strategy"] == strat]
            ax_err.plot(
                s["Target_Coverage"] * 100.0,
                s["Error_Rate"],
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.0,
                markersize=4.5,
                label=strat,
            )
            ax_f1.plot(
                s["Target_Coverage"] * 100.0,
                s["F1_Accepted"],
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.0,
                markersize=4.5,
                label=strat,
            )

        ax_err.set_title(f"{sys_name} — Risk-Coverage (Error Rate)", fontsize=10.5, fontweight="bold")
        ax_err.set_ylabel("Error Rate (Lower is Better)", fontsize=9.5)
        ax_err.grid(True, linestyle="--", alpha=0.35)
        ax_err.spines["top"].set_visible(False)
        ax_err.spines["right"].set_visible(False)

        ax_f1.set_title(f"{sys_name} — Selective F1 vs. Coverage", fontsize=10.5, fontweight="bold")
        ax_f1.set_xlabel("Coverage (% Alerts Automated)", fontsize=9.5)
        ax_f1.set_ylabel("Accepted F1 (Higher is Better)", fontsize=9.5)
        ax_f1.grid(True, linestyle="--", alpha=0.35)
        ax_f1.spines["top"].set_visible(False)
        ax_f1.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


class SklearnAutoencoder:
    """Lightweight bottleneck autoencoder using scikit-learn MLPRegressor (no PyTorch/TF needed)."""

    def __init__(self, latent_dim: int = 16, hidden_dim: int = 48, random_state: int = 42):
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.random_state = random_state
        self.model = MLPRegressor(
            hidden_layer_sizes=(hidden_dim, latent_dim, hidden_dim),
            activation="relu",
            max_iter=80,
            early_stopping=True,
            random_state=random_state,
        )

    def fit(self, X: np.ndarray) -> "SklearnAutoencoder":
        self.model.fit(X, X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        h1 = np.maximum(0.0, X @ self.model.coefs_[0] + self.model.intercepts_[0])
        z = np.maximum(0.0, h1 @ self.model.coefs_[1] + self.model.intercepts_[1])
        return z.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)


def benchmark_latency(
    X_base: np.ndarray,
    index_sizes: Iterable[int] = (1000, 5000, 10000, 25000, 50000, 75000, 100000),
    k: int = 3,
    n_queries: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    """Benchmark per-query latency (ms) for Brute-Force k-NN vs. FAISS HNSW (or KDTree fallback)."""
    rng = np.random.default_rng(random_state)
    X_base = np.ascontiguousarray(X_base.astype(np.float32))
    dim = X_base.shape[1]

    try:
        import faiss  # type: ignore

        has_faiss = True
    except ImportError:
        has_faiss = False

    q_idx = rng.choice(len(X_base), size=min(n_queries, len(X_base)), replace=False)
    queries = np.ascontiguousarray(X_base[q_idx])

    construction_note = (
        f"Stress-test corpus resampled from {dim}-D training embeddings with Gaussian jitter (sigma=1e-3)"
    )

    rows = []
    for size in index_sizes:
        sample_idx = rng.choice(len(X_base), size=size, replace=True)
        corpus = np.ascontiguousarray(
            X_base[sample_idx] + rng.normal(0.0, 1e-3, size=(size, dim)).astype(np.float32)
        )

        nn_brute = NearestNeighbors(n_neighbors=k, algorithm="brute", metric="euclidean")
        nn_brute.fit(corpus)
        t0 = time.perf_counter()
        nn_brute.kneighbors(queries)
        brute_ms = ((time.perf_counter() - t0) * 1000.0) / len(queries)

        if has_faiss:
            index = faiss.IndexHNSWFlat(dim, 32)
            index.hnsw.efSearch = 32
            index.add(corpus)
            t0 = time.perf_counter()
            index.search(queries, k)
            ann_ms = ((time.perf_counter() - t0) * 1000.0) / len(queries)
            ann_label = "FAISS HNSW"
        else:
            tree = KDTree(corpus, leaf_size=40)
            t0 = time.perf_counter()
            tree.query(queries, k=k)
            ann_ms = ((time.perf_counter() - t0) * 1000.0) / len(queries)
            ann_label = "KDTree"

        rows.append(
            {
                "Index Size": int(size),
                "Brute-Force k-NN (ms/query)": round(brute_ms, 4),
                f"{ann_label} (ms/query)": round(ann_ms, 4),
                "ANN_Backend": ann_label,
                "Index_Construction_Note": construction_note,
            }
        )

    return pd.DataFrame(rows)


def measure_end_to_end_latency(
    scaler: Any,
    pca: Any,
    X_train_pca: np.ndarray,
    rf_model: Any,
    X_test_raw: np.ndarray,
    k: int = 3,
    n_single_trials: int = 40,
    batch_size: int = 500,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Measure honest single-alert (batch=1) and batch (batch=500) latency by component (ms)."""
    import shap

    rng = np.random.default_rng(random_state)
    X_tr_f32 = np.ascontiguousarray(X_train_pca.astype(np.float32))
    dim = X_tr_f32.shape[1]

    try:
        import faiss  # type: ignore

        ann_index = faiss.IndexHNSWFlat(dim, 32)
        ann_index.hnsw.efSearch = 32
        ann_index.add(X_tr_f32)
        ann_backend = "FAISS IndexHNSWFlat (M=32, efSearch=32)"

        def _query_ann(q: np.ndarray) -> None:
            ann_index.search(np.ascontiguousarray(q.astype(np.float32)), k)

    except ImportError:
        tree = KDTree(X_tr_f32, leaf_size=40)
        ann_backend = "KDTree fallback (leaf_size=40)"

        def _query_ann(q: np.ndarray) -> None:
            tree.query(np.ascontiguousarray(q.astype(np.float32)), k=k)

    explainer = shap.TreeExplainer(rf_model)

    warm = X_test_raw[:1]
    warm_pca = pca.transform(scaler.transform(warm))
    _query_ann(warm_pca)
    rf_model.predict_proba(warm)
    explainer.shap_values(warm, check_additivity=False)

    n_trials = min(n_single_trials, len(X_test_raw))
    single_idx = rng.choice(len(X_test_raw), size=n_trials, replace=False)

    t_pca, t_ann, t_rf, t_shap = [], [], [], []
    for idx in single_idx:
        x1 = X_test_raw[idx : idx + 1]

        t0 = time.perf_counter()
        x1_pca = pca.transform(scaler.transform(x1))
        t_pca.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _query_ann(x1_pca)
        t_ann.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rf_model.predict_proba(x1)
        t_rf.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        explainer.shap_values(x1, check_additivity=False)
        t_shap.append((time.perf_counter() - t0) * 1000.0)

    t_e2e = [a + b + c + d for a, b, c, d in zip(t_pca, t_ann, t_rf, t_shap)]

    eff_batch = min(batch_size, len(X_test_raw))
    batch_idx = rng.choice(len(X_test_raw), size=eff_batch, replace=False)
    xb = X_test_raw[batch_idx]

    t0 = time.perf_counter()
    xb_pca = pca.transform(scaler.transform(xb))
    b_pca_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _query_ann(xb_pca)
    b_ann_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    rf_model.predict_proba(xb)
    b_rf_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    explainer.shap_values(xb, check_additivity=False)
    b_shap_ms = (time.perf_counter() - t0) * 1000.0

    b_total_ms = b_pca_ms + b_ann_ms + b_rf_ms + b_shap_ms

    return {
        "ann_backend": ann_backend,
        "indexed_training_alerts": int(len(X_tr_f32)),
        "single_alert_batch_1": {
            "n_trials": int(n_trials),
            "pca_transform_ms_mean": round(float(np.mean(t_pca)), 4),
            "faiss_hnsw_query_ms_mean": round(float(np.mean(t_ann)), 4),
            "rf_predict_ms_mean": round(float(np.mean(t_rf)), 4),
            "treeshap_explain_ms_mean": round(float(np.mean(t_shap)), 4),
            "total_end_to_end_ms_mean": round(float(np.mean(t_e2e)), 4),
            "total_end_to_end_ms_p95": round(float(np.percentile(t_e2e, 95)), 4),
        },
        "batch_evaluation": {
            "batch_size": int(eff_batch),
            "pca_transform_ms_total": round(b_pca_ms, 4),
            "faiss_hnsw_query_ms_total": round(b_ann_ms, 4),
            "rf_predict_ms_total": round(b_rf_ms, 4),
            "treeshap_explain_ms_total": round(b_shap_ms, 4),
            "total_end_to_end_ms_total": round(b_total_ms, 4),
            "pca_transform_ms_per_alert": round(b_pca_ms / eff_batch, 4),
            "faiss_hnsw_query_ms_per_alert": round(b_ann_ms / eff_batch, 4),
            "rf_predict_ms_per_alert": round(b_rf_ms / eff_batch, 4),
            "treeshap_explain_ms_per_alert": round(b_shap_ms / eff_batch, 4),
            "total_end_to_end_ms_per_alert": round(b_total_ms / eff_batch, 4),
        },
    }

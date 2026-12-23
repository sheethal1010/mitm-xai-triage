"""Branch 1: Similarity retrieval (pooled & MitM-only), index fidelity, and FAISS latency."""

from __future__ import annotations

import time
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import pandas as pd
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
    """Compute pooled AND MitM-only Precision@k and MRR over held-out test queries."""
    max_k = max(k_list)
    nn = NearestNeighbors(n_neighbors=max_k, metric="euclidean", algorithm="auto")
    nn.fit(X_train_emb)
    distances, indices = nn.kneighbors(X_test_emb)

    retrieved_labels = y_train[indices]  # shape: (n_test, max_k)
    metrics = _compute_retrieval_scores(retrieved_labels, y_test, k_list, prefix="")

    # Per-class MitM-only retrieval metrics (avoiding benign-majority inflation)
    mitm_mask = y_test == 1
    mitm_metrics = _compute_retrieval_scores(
        retrieved_labels[mitm_mask], y_test[mitm_mask], k_list, prefix="MitM_"
    )
    metrics.update(mitm_metrics)

    # Also compute Benign-only metrics for completeness
    benign_mask = y_test == 0
    benign_metrics = _compute_retrieval_scores(
        retrieved_labels[benign_mask], y_test[benign_mask], k_list, prefix="Benign_"
    )
    metrics.update(benign_metrics)

    return metrics, nn, distances, indices


def evaluate_retrieval_diagnostics(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    X_train_pca: np.ndarray,
    X_test_pca: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    k: int = 3,
) -> Dict[str, Any]:
    """Audit PCA neighborhood preservation, FAISS HNSW Recall@3, and train-to-test NN distances."""
    # 1. Exact k-NN in standardized raw space vs. PCA(16) space
    nn_raw = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="auto")
    nn_raw.fit(X_train_scaled)
    dists_raw, idx_raw = nn_raw.kneighbors(X_test_scaled)

    nn_pca_exact = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="brute")
    nn_pca_exact.fit(X_train_pca)
    dists_pca, idx_pca_exact = nn_pca_exact.kneighbors(X_test_pca)

    # Pooled & MitM-only retrieval metrics in PCA(16) space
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

    # 2. FAISS HNSW Recall@3 vs Exact Brute-Force k-NN on actual held-out test set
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

    recalls = np.empty(len(y_test), dtype=np.float64)
    for i in range(len(y_test)):
        s_exact = set(idx_pca_exact[i].tolist())
        s_ann = set(idx_ann[i].tolist())
        recalls[i] = len(s_exact & s_ann) / float(k)

    # 3. Nearest train-to-test Euclidean distance distribution (1-NN)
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
        "faiss_hnsw_recall_at_3_vs_exact": round(float(recalls.mean()), 4),
        "faiss_hnsw_recall_at_3_mitm": round(float(recalls[mitm_mask].mean()), 4)
        if np.any(mitm_mask)
        else float("nan"),
        "nearest_train_to_test_dist_scaled": {
            "min": round(float(np.min(nn1_scaled)), 6),
            "p05": round(float(np.percentile(nn1_scaled, 5)), 6),
            "median": round(float(np.median(nn1_scaled)), 6),
            "p95": round(float(np.percentile(nn1_scaled, 95)), 6),
        },
        "nearest_train_to_test_dist_pca16": {
            "min": round(float(np.min(nn1_pca)), 6),
            "p05": round(float(np.percentile(nn1_pca, 5)), 6),
            "median": round(float(np.median(nn1_pca)), 6),
            "p95": round(float(np.percentile(nn1_pca, 95)), 6),
        },
    }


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
    """Benchmark per-query latency (ms) for Brute-Force k-NN vs. FAISS HNSW (or KDTree fallback).

    Note: The stress-test index up to 100,000 alerts is constructed by bootstrap-resampling
    16-D training embeddings with small Gaussian jitter (sigma = 1e-3).
    """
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

        # 1. Brute-force exact L2 k-NN (O(N))
        nn_brute = NearestNeighbors(n_neighbors=k, algorithm="brute", metric="euclidean")
        nn_brute.fit(corpus)
        t0 = time.perf_counter()
        nn_brute.kneighbors(queries)
        brute_ms = ((time.perf_counter() - t0) * 1000.0) / len(queries)

        # 2. Sub-linear ANN: FAISS HNSW (or KDTree fallback)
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

    # Warmup call so caches/thread pools are initialized before timing
    warm = X_test_raw[:1]
    warm_pca = pca.transform(scaler.transform(warm))
    _query_ann(warm_pca)
    rf_model.predict_proba(warm)
    explainer.shap_values(warm, check_additivity=False)

    # 1. Single-alert (batch=1) sequential timing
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

    # 2. Batch (batch=500) timing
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

"""Branch 1: Similarity retrieval (PCA & Autoencoder embeddings), P@k, MRR, and FAISS latency."""

from __future__ import annotations

import time
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree, NearestNeighbors
from sklearn.neural_network import MLPRegressor


def evaluate_retrieval(
    X_train_emb: np.ndarray,
    y_train: np.ndarray,
    X_test_emb: np.ndarray,
    y_test: np.ndarray,
    k_list: Tuple[int, ...] = (1, 3, 5),
) -> Tuple[Dict[str, float], NearestNeighbors, np.ndarray, np.ndarray]:
    """Compute true Precision@k and Mean Reciprocal Rank (MRR) over held-out test queries."""
    max_k = max(k_list)
    nn = NearestNeighbors(n_neighbors=max_k, metric="euclidean", algorithm="auto")
    nn.fit(X_train_emb)
    distances, indices = nn.kneighbors(X_test_emb)

    retrieved_labels = y_train[indices]  # shape: (n_test, max_k)
    matches = retrieved_labels == y_test[:, None]

    metrics: Dict[str, float] = {}
    for k in k_list:
        metrics[f"Precision@{k}"] = float(matches[:, :k].mean())

    # Mean Reciprocal Rank (MRR) across top-max_k
    rr = np.zeros(len(y_test), dtype=np.float64)
    for i in range(len(y_test)):
        hit_positions = np.where(matches[i])[0]
        if len(hit_positions) > 0:
            rr[i] = 1.0 / (hit_positions[0] + 1.0)
    metrics["MRR"] = float(rr.mean())

    return metrics, nn, distances, indices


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

    rows = []
    for size in index_sizes:
        # Bootstrap with tiny jitter to evaluate index scaling up to 100k historical alerts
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
            }
        )

    return pd.DataFrame(rows)

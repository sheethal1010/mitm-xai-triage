"""Leak-free preprocessing: numeric coercion, OHE, exact & epsilon-cluster group splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class PreparedData:
    X_train_raw: np.ndarray
    X_test_raw: np.ndarray
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    X_train_pca: np.ndarray
    X_test_pca: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    groups_train: np.ndarray
    groups_test: np.ndarray
    train_idx: np.ndarray
    test_idx: np.ndarray
    feature_names: List[str]
    pca_explained_variance: float
    n_unique_groups: int
    n_zero_var_dropped: int
    zero_overlap_warnings: List[str]
    scaler: StandardScaler
    pca: PCA
    split_mode: str = "exact_group"


def clean_and_coerce_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Coerce numeric-like string columns to float32 to eliminate '0' vs '0.0' encoding artifacts."""
    df_clean = df.copy()
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []

    for col in df_clean.columns:
        series = df_clean[col]
        if pd.api.types.is_numeric_dtype(series):
            coerced = pd.to_numeric(series, errors="coerce")
            coerced = coerced.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            df_clean[col] = coerced.astype(np.float32)
            numeric_cols.append(col)
        else:
            coerced = pd.to_numeric(series, errors="coerce")
            non_null_ratio = coerced.notna().mean()
            if non_null_ratio >= 0.80:
                coerced = coerced.replace([np.inf, -np.inf], np.nan).fillna(0.0)
                df_clean[col] = coerced.astype(np.float32)
                numeric_cols.append(col)
            else:
                norm_str = (
                    series.fillna("missing")
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .replace({"0.0": "0", "nan": "missing", "": "missing"})
                )
                df_clean[col] = norm_str
                categorical_cols.append(col)

    return df_clean, numeric_cols, categorical_cols


def audit_zero_overlap_features(df_clean: pd.DataFrame, y: np.ndarray) -> List[str]:
    """Flag any column whose unique values have zero overlap between Benign (0) and MitM (1)."""
    flagged = []
    mask0 = y == 0
    mask1 = y == 1
    for col in df_clean.columns:
        vals0 = set(df_clean.loc[mask0, col].unique())
        vals1 = set(df_clean.loc[mask1, col].unique())
        if len(vals0.intersection(vals1)) == 0:
            flagged.append(col)
    return flagged


def _fit_transform_on_indices(
    df_clean: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray,
    n_pca: int = 16,
    random_state: int = 42,
    zero_overlap_warnings: Optional[List[str]] = None,
    split_mode: str = "exact_group",
) -> PreparedData:
    """Fit OHE, zero-variance filter, StandardScaler, and PCA STRICTLY on train_idx."""
    df_train = df_clean.iloc[train_idx].reset_index(drop=True)
    df_test = df_clean.iloc[test_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_test = y[test_idx]
    groups_train = groups[train_idx]
    groups_test = groups[test_idx]

    transformers = []
    if numeric_cols:
        transformers.append(("num", "passthrough", numeric_cols))
    if categorical_cols:
        ohe = OneHotEncoder(
            handle_unknown="ignore",
            max_categories=15,
            sparse_output=False,
            dtype=np.float32,
        )
        transformers.append(("cat", ohe, categorical_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    X_train_raw = ct.fit_transform(df_train).astype(np.float32)
    X_test_raw = ct.transform(df_test).astype(np.float32)

    raw_names = [name.split("__", 1)[-1] for name in ct.get_feature_names_out()]

    # Drop zero-variance columns computed strictly on train
    stds = X_train_raw.std(axis=0)
    keep_mask = stds > 1e-6
    n_zero_var_dropped = int((~keep_mask).sum())
    X_train_raw = X_train_raw[:, keep_mask]
    X_test_raw = X_test_raw[:, keep_mask]
    feature_names = [f for f, keep in zip(raw_names, keep_mask) if keep]

    # Standardize strictly on train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    # PCA for compact retrieval embedding (Branch 1)
    effective_pca = min(n_pca, X_train_scaled.shape[1])
    pca = PCA(n_components=effective_pca, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train_scaled).astype(np.float32)
    X_test_pca = pca.transform(X_test_scaled).astype(np.float32)
    pca_var = float(pca.explained_variance_ratio_.sum())

    return PreparedData(
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        X_train_pca=X_train_pca,
        X_test_pca=X_test_pca,
        y_train=y_train,
        y_test=y_test,
        groups_train=groups_train,
        groups_test=groups_test,
        train_idx=np.asarray(train_idx, dtype=int),
        test_idx=np.asarray(test_idx, dtype=int),
        feature_names=feature_names,
        pca_explained_variance=pca_var,
        n_unique_groups=int(len(np.unique(groups))),
        n_zero_var_dropped=n_zero_var_dropped,
        zero_overlap_warnings=zero_overlap_warnings or [],
        scaler=scaler,
        pca=pca,
        split_mode=split_mode,
    )


def compute_epsilon_near_duplicate_groups(
    df_clean: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    eps: float = 0.01,
    round_decimals: int = 2,
) -> np.ndarray:
    """Cluster exact and near-duplicate rows (Euclidean distance <= eps in standardized space).

    Combines:
      1) Exact-row deduplication.
      2) Quantized 2-decimal grid bucket grouping (merges arbitrarily dense clusters in O(N)).
      3) Bounded-k exact L2 neighbor search (dist <= eps) + connected components to catch
         boundary-straddling near-duplicates (e.g., d = 0.0002).
    Grouping is used strictly to prevent near-duplicate leakage across train/test splits;
    model scalers/encoders are still fit strictly on train_idx afterward.
    """
    row_hashes = pd.util.hash_pandas_object(df_clean, index=False)
    exact_groups, uniques_pos = pd.factorize(row_hashes)
    n_unique = len(uniques_pos)

    # Pick one representative row per exact fingerprint
    first_idx = np.empty(n_unique, dtype=int)
    # Vectorized first occurrence lookup
    seen_order = pd.Series(np.arange(len(df_clean))).groupby(exact_groups).first().values
    first_idx[:] = seen_order
    df_u = df_clean.iloc[first_idx].reset_index(drop=True)

    transformers = []
    if numeric_cols:
        transformers.append(("num", "passthrough", numeric_cols))
    if categorical_cols:
        ohe = OneHotEncoder(
            handle_unknown="ignore",
            max_categories=15,
            sparse_output=False,
            dtype=np.float32,
        )
        transformers.append(("cat", ohe, categorical_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    U_raw = ct.fit_transform(df_u).astype(np.float32)
    stds = U_raw.std(axis=0)
    keep = stds > 1e-6
    if keep.sum() == 0:
        return exact_groups.astype(int)
    U_raw = U_raw[:, keep]
    U_scaled = StandardScaler().fit_transform(U_raw).astype(np.float32)
    U_scaled = np.ascontiguousarray(U_scaled)

    rows_edges: List[np.ndarray] = []
    cols_edges: List[np.ndarray] = []

    # Step A: Rounded-grid bucket edges (connects all points sharing rounded 2-dec coordinates)
    U_round = np.round(U_scaled, decimals=round_decimals)
    round_hashes = pd.util.hash_pandas_object(pd.DataFrame(U_round), index=False).values
    bucket_ids, _ = pd.factorize(round_hashes)
    order = np.argsort(bucket_ids, kind="mergesort")
    sorted_b = bucket_ids[order]
    same_b = sorted_b[:-1] == sorted_b[1:]
    if np.any(same_b):
        rows_edges.append(order[:-1][same_b])
        cols_edges.append(order[1:][same_b])

    # Step B: Exact L2 neighbor search (dist <= eps) to merge boundary-straddling near-dups
    k_search = min(32, n_unique)
    eps_sq = float(eps * eps)
    try:
        import faiss  # type: ignore

        index = faiss.IndexFlatL2(U_scaled.shape[1])
        index.add(U_scaled)
        dists_sq, nbrs = index.search(U_scaled, k_search)
        mask = (dists_sq <= eps_sq) & (nbrs >= 0)
        src_nodes, col_pos = np.where(mask)
        dst_nodes = nbrs[src_nodes, col_pos]
        non_self = src_nodes != dst_nodes
        if np.any(non_self):
            rows_edges.append(src_nodes[non_self])
            cols_edges.append(dst_nodes[non_self])
    except Exception:
        nn = NearestNeighbors(n_neighbors=k_search, metric="euclidean", n_jobs=-1)
        nn.fit(U_scaled)
        dists, nbrs = nn.kneighbors(U_scaled)
        mask = dists <= eps
        src_nodes, col_pos = np.where(mask)
        dst_nodes = nbrs[src_nodes, col_pos]
        non_self = src_nodes != dst_nodes
        if np.any(non_self):
            rows_edges.append(src_nodes[non_self])
            cols_edges.append(dst_nodes[non_self])

    if rows_edges:
        r_all = np.concatenate(rows_edges)
        c_all = np.concatenate(cols_edges)
        data_ones = np.ones(len(r_all), dtype=np.int8)
        adj = csr_matrix((data_ones, (r_all, c_all)), shape=(n_unique, n_unique))
        n_comp, comp_labels = connected_components(adj, directed=False)
        # Safety check against degenerate giant-component collapse
        if n_comp >= 10:
            return comp_labels[exact_groups].astype(int)

    return exact_groups.astype(int)


def group_aware_split_and_transform(
    df: pd.DataFrame,
    y: np.ndarray,
    test_size: float = 0.30,
    n_pca: int = 16,
    random_state: int = 42,
    dedup_mode: str = "exact",
    eps: float = 0.01,
) -> PreparedData:
    """Perform group-aware split ('exact' or 'epsilon' near-duplicate clustered) and train-only transforms."""
    df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(df)
    zero_overlap_warnings = audit_zero_overlap_features(df_clean, y)

    row_hashes = pd.util.hash_pandas_object(df_clean, index=False)
    if dedup_mode == "epsilon":
        groups = compute_epsilon_near_duplicate_groups(
            df_clean, numeric_cols, categorical_cols, eps=eps
        )
        split_mode = f"epsilon_cluster_group(eps={eps})"
    else:
        groups = pd.factorize(row_hashes)[0]
        split_mode = "exact_group"

    # Ensure deterministic group split containing both classes in train and test
    train_idx = test_idx = None
    for offset in range(10):
        gss = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state + offset
        )
        tr_cand, te_cand = next(gss.split(df_clean, y, groups=groups))
        if len(np.unique(y[tr_cand])) == 2 and len(np.unique(y[te_cand])) == 2:
            train_idx, test_idx = tr_cand, te_cand
            break
    if train_idx is None or test_idx is None:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(df_clean, y, groups=groups))

    # Hard assertion: zero exact-row leakage AND zero group leakage across train/test
    train_hash_set = set(row_hashes.iloc[train_idx].values)
    leak_count = int(sum(1 for h in row_hashes.iloc[test_idx].values if h in train_hash_set))
    assert leak_count == 0, f"CRITICAL: {leak_count} duplicate rows leaked into test set!"

    train_group_set = set(groups[train_idx].tolist())
    group_leak = int(sum(1 for g in groups[test_idx].tolist() if g in train_group_set))
    assert group_leak == 0, f"CRITICAL: {group_leak} group rows leaked into test set!"

    return _fit_transform_on_indices(
        df_clean=df_clean,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        groups=groups,
        n_pca=n_pca,
        random_state=random_state,
        zero_overlap_warnings=zero_overlap_warnings,
        split_mode=split_mode,
    )


def random_split_and_transform(
    df: pd.DataFrame,
    y: np.ndarray,
    test_size: float = 0.30,
    coerce_numeric: bool = True,
    n_pca: int = 16,
    random_state: int = 42,
) -> PreparedData:
    """Naive stratified random 70/30 split for Stage 1 & Stage 2 leakage audit comparisons."""
    if coerce_numeric:
        df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(df)
        split_mode = "random_coerced"
    else:
        df_clean = df.copy()
        numeric_cols = []
        categorical_cols = []
        for col in df_clean.columns:
            if pd.api.types.is_numeric_dtype(df_clean[col]):
                s = pd.to_numeric(df_clean[col], errors="coerce")
                df_clean[col] = s.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
                numeric_cols.append(col)
            else:
                df_clean[col] = df_clean[col].fillna("missing").astype(str)
                categorical_cols.append(col)
        split_mode = "naive_random_unstripped"

    idx = np.arange(len(df_clean))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, stratify=y, random_state=random_state
    )
    groups = np.arange(len(df_clean))
    return _fit_transform_on_indices(
        df_clean=df_clean,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        groups=groups,
        n_pca=n_pca,
        random_state=random_state,
        split_mode=split_mode,
    )


def time_ordered_split_and_transform(
    df: pd.DataFrame,
    y: np.ndarray,
    timestamps: np.ndarray,
    test_size: float = 0.30,
    n_pca: int = 16,
    random_state: int = 42,
) -> PreparedData:
    """Chronological 70/30 split using timestamps strictly for sorting, then dropped before training."""
    df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(df)
    order = np.argsort(timestamps, kind="mergesort")
    split_point = int(round(len(order) * (1.0 - test_size)))
    train_idx = order[:split_point]
    test_idx = order[split_point:]
    row_hashes = pd.util.hash_pandas_object(df_clean, index=False)
    groups = pd.factorize(row_hashes)[0]
    return _fit_transform_on_indices(
        df_clean=df_clean,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        groups=groups,
        n_pca=n_pca,
        random_state=random_state,
        split_mode="time_ordered_70_30",
    )


def drop_shortcut_columns_from_prepared(
    df: pd.DataFrame,
    y: np.ndarray,
    base_data: PreparedData,
    raw_drop_cols: set[str],
    ohe_drop_prefixes: Tuple[str, ...] = (),
    n_pca: int = 16,
    random_state: int = 42,
) -> Tuple[PreparedData, List[str]]:
    """Stage 5 ablation: drop shortcut columns while preserving the EXACT train/test indices."""
    dropped_cols: List[str] = []
    keep_cols: List[str] = []
    for c in df.columns:
        c_low = c.strip().lower()
        if c_low in raw_drop_cols:
            dropped_cols.append(c)
        else:
            keep_cols.append(c)

    df_sub = df[keep_cols].copy()
    df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(df_sub)

    full_groups = np.empty(len(df_clean), dtype=int)
    full_groups[base_data.train_idx] = base_data.groups_train
    full_groups[base_data.test_idx] = base_data.groups_test

    prep = _fit_transform_on_indices(
        df_clean=df_clean,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        y=y,
        train_idx=base_data.train_idx,
        test_idx=base_data.test_idx,
        groups=full_groups,
        n_pca=n_pca,
        random_state=random_state,
        split_mode=f"{base_data.split_mode}+shortcut_ablated",
    )

    # Also drop any residual OHE columns matching forbidden zero-flag prefixes (e.g., tcp.flags_0)
    if ohe_drop_prefixes:
        keep_mask = []
        for fname in prep.feature_names:
            fl = fname.lower()
            is_shortcut = any(
                fl == p or fl.startswith(f"{p}_") for p in ohe_drop_prefixes
            )
            if is_shortcut:
                dropped_cols.append(fname)
                keep_mask.append(False)
            else:
                keep_mask.append(True)
        keep_arr = np.asarray(keep_mask, dtype=bool)
        if not np.all(keep_arr) and np.any(keep_arr):
            prep.X_train_raw = prep.X_train_raw[:, keep_arr]
            prep.X_test_raw = prep.X_test_raw[:, keep_arr]
            prep.feature_names = [f for f, k in zip(prep.feature_names, keep_arr) if k]
            prep.scaler = StandardScaler()
            prep.X_train_scaled = prep.scaler.fit_transform(prep.X_train_raw).astype(np.float32)
            prep.X_test_scaled = prep.scaler.transform(prep.X_test_raw).astype(np.float32)
            eff_pca = min(n_pca, prep.X_train_scaled.shape[1])
            prep.pca = PCA(n_components=eff_pca, random_state=random_state)
            prep.X_train_pca = prep.pca.fit_transform(prep.X_train_scaled).astype(np.float32)
            prep.X_test_pca = prep.pca.transform(prep.X_test_scaled).astype(np.float32)
            prep.pca_explained_variance = float(prep.pca.explained_variance_ratio_.sum())

    return prep, sorted(set(dropped_cols))

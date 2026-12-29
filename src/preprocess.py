"""Leak-free preprocessing: numeric coercion, OHE, exact & true-distance epsilon-cluster group splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit, train_test_split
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


def prepare_uncoerced_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Prepare raw uncoerced features (Stage 1 naive baseline: no pd.to_numeric coercion)."""
    df_out = df.copy()
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    for col in df_out.columns:
        if pd.api.types.is_numeric_dtype(df_out[col]):
            s = pd.to_numeric(df_out[col], errors="coerce")
            df_out[col] = s.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
            numeric_cols.append(col)
        else:
            df_out[col] = df_out[col].fillna("missing").astype(str)
            categorical_cols.append(col)
    return df_out, numeric_cols, categorical_cols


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
    y_train = y[train_idx]
    y_test = y[test_idx]
    groups_train = groups[train_idx]
    groups_test = groups[test_idx]

    if not categorical_cols and numeric_cols:
        # Fast contiguous numpy path: avoids pandas BlockManager consolidation & deep copies
        X_all_num = df_clean[numeric_cols].to_numpy(dtype=np.float32, copy=False)
        X_train_raw = np.ascontiguousarray(X_all_num[train_idx], dtype=np.float32)
        X_test_raw = np.ascontiguousarray(X_all_num[test_idx], dtype=np.float32)
        raw_names = list(numeric_cols)
    else:
        df_train = df_clean.iloc[train_idx].reset_index(drop=True)
        df_test = df_clean.iloc[test_idx].reset_index(drop=True)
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
    if np.any(keep_mask):
        X_train_raw = X_train_raw[:, keep_mask]
        X_test_raw = X_test_raw[:, keep_mask]
        feature_names = [f for f, keep in zip(raw_names, keep_mask) if keep]
    else:
        feature_names = raw_names

    # Standardize strictly on train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    # PCA for compact retrieval embedding (Branch 1)
    effective_pca = max(1, min(n_pca, X_train_scaled.shape[1], X_train_scaled.shape[0]))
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


def _standardize_unique_rows(
    df_clean: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Deduplicate exact rows and return (exact_groups, U_scaled float32 matrix)."""
    row_hashes = pd.util.hash_pandas_object(df_clean, index=False)
    exact_groups, uniques_pos = pd.factorize(row_hashes)
    n_unique = len(uniques_pos)

    first_idx = pd.Series(np.arange(len(df_clean))).groupby(exact_groups).first().values
    df_u = df_clean.iloc[first_idx].reset_index(drop=True)

    if not categorical_cols and numeric_cols:
        U_raw = df_u[numeric_cols].to_numpy(dtype=np.float32, copy=True)
    else:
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
    if not np.any(keep):
        return exact_groups.astype(int), np.zeros((n_unique, 1), dtype=np.float32)
    U_raw = U_raw[:, keep]
    U_scaled = StandardScaler().fit_transform(U_raw).astype(np.float32)
    return exact_groups.astype(int), np.ascontiguousarray(U_scaled)


def _true_radius_edges(
    U_scaled: np.ndarray,
    max_radius: float,
    chunk_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Euclidean radius neighbor edges (src, dst, dist) once at max_radius.

    Uses FAISS IndexFlatL2.range_search (exact squared L2) when installed for sub-second speed
    on 30k-50k unique rows, with exact brute-force NearestNeighbors fallback.
    """
    n_unique = U_scaled.shape[0]
    src_list: List[np.ndarray] = []
    dst_list: List[np.ndarray] = []
    dist_list: List[np.ndarray] = []

    try:
        import faiss  # type: ignore

        U_f32 = np.ascontiguousarray(U_scaled.astype(np.float32))
        flat = faiss.IndexFlatL2(U_f32.shape[1])
        flat.add(U_f32)
        rad_sq = float(max_radius * max_radius)

        for start in range(0, n_unique, chunk_size):
            end = min(start + chunk_size, n_unique)
            lims, D, I = flat.range_search(U_f32[start:end], rad_sq)
            if len(I) == 0:
                continue
            counts = np.diff(lims).astype(np.int64)
            row_ids = np.repeat(np.arange(start, end, dtype=np.int32), counts)
            mask = I > row_ids  # Upper triangle only; undirected connected_components symmetrizes
            if np.any(mask):
                src_list.append(row_ids[mask])
                dst_list.append(I[mask].astype(np.int32))
                dist_list.append(np.sqrt(np.maximum(D[mask], 0.0)).astype(np.float32))
    except ImportError:
        nn = NearestNeighbors(radius=max_radius, metric="euclidean", algorithm="brute", n_jobs=-1)
        nn.fit(U_scaled)
        for start in range(0, n_unique, chunk_size):
            end = min(start + chunk_size, n_unique)
            dists_batch, nbrs_batch = nn.radius_neighbors(
                U_scaled[start:end], radius=max_radius, return_distance=True
            )
            for local_i, (d_arr, nb_arr) in enumerate(zip(dists_batch, nbrs_batch)):
                if len(nb_arr) <= 1:
                    continue
                u = start + local_i
                mask = nb_arr > u
                if np.any(mask):
                    nb_keep = nb_arr[mask]
                    src_list.append(np.full(len(nb_keep), u, dtype=np.int32))
                    dst_list.append(nb_keep.astype(np.int32))
                    dist_list.append(d_arr[mask].astype(np.float32))

    if not src_list:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )
    return np.concatenate(src_list), np.concatenate(dst_list), np.concatenate(dist_list)


def compute_multi_epsilon_groups(
    df_clean: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    eps_list: Iterable[float],
) -> Dict[float, np.ndarray]:
    """Compute TRUE Euclidean distance-based connected-component clusters for multiple eps values.

    Uses NearestNeighbors(radius=max_eps) once and filters exact Euclidean distances (dist <= eps)
    into scipy.sparse.csgraph.connected_components — zero grid-rounding approximation.
    """
    eps_vals = sorted(set(float(e) for e in eps_list))
    max_eps = max(eps_vals)
    exact_groups, U_scaled = _standardize_unique_rows(df_clean, numeric_cols, categorical_cols)
    n_unique = U_scaled.shape[0]

    src_all, dst_all, dist_all = _true_radius_edges(U_scaled, max_radius=max_eps)

    out: Dict[float, np.ndarray] = {}
    for eps in eps_vals:
        if len(dist_all) == 0:
            out[eps] = exact_groups.copy()
            continue
        mask = dist_all <= eps
        if not np.any(mask):
            out[eps] = exact_groups.copy()
            continue
        r = src_all[mask]
        c = dst_all[mask]
        ones = np.ones(len(r), dtype=np.int8)
        adj = csr_matrix((ones, (r, c)), shape=(n_unique, n_unique))
        _, comp_labels = connected_components(adj, directed=False)
        out[eps] = comp_labels[exact_groups].astype(int)
    return out


def compute_epsilon_near_duplicate_groups(
    df_clean: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    eps: float = 0.01,
) -> np.ndarray:
    """Compute TRUE Euclidean distance-based connected-component clusters at radius=eps."""
    return compute_multi_epsilon_groups(
        df_clean, numeric_cols, categorical_cols, eps_list=[eps]
    )[float(eps)]


def _stratified_group_train_test_indices(
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.30,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Perform a stratified group 70/30 split using StratifiedGroupKFold(n_splits=10, shuffle=True).

    Assigns 3 stratified folds (~30%) to test and 7 folds (~70%) to train so train & test
    class prevalences stay closely matched while enforcing strict zero group overlap.
    """
    n_unique_g = len(np.unique(groups))
    n_pos_g = len(np.unique(groups[y == 1]))
    n_neg_g = len(np.unique(groups[y == 0]))
    min_cls_g = min(n_pos_g, n_neg_g)

    if n_unique_g >= 10 and min_cls_g >= 4:
        k_folds = min(10, max(3, min_cls_g))
        n_test_folds = max(1, int(round(k_folds * test_size)))
        best_split = None
        best_prev_diff = float("inf")
        global_pi = float((y == 1).mean())
        for offset in range(3):
            sgkf = StratifiedGroupKFold(n_splits=k_folds, shuffle=True, random_state=random_state + offset)
            folds = [te for _, te in sgkf.split(np.zeros(len(y)), y, groups=groups)]
            te_cand = np.sort(np.concatenate(folds[:n_test_folds]))
            tr_cand = np.sort(np.concatenate(folds[n_test_folds:]))
            if len(np.unique(y[tr_cand])) == 2 and len(np.unique(y[te_cand])) == 2:
                diff = abs(float(y[te_cand].mean()) - global_pi) + abs(float(y[tr_cand].mean()) - global_pi)
                if diff < best_prev_diff:
                    best_prev_diff = diff
                    best_split = (tr_cand, te_cand)
        if best_split is not None:
            return best_split

    # Fallback to GroupShuffleSplit if too few groups per class
    for offset in range(15):
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state + offset)
        tr_cand, te_cand = next(gss.split(np.zeros(len(y)), y, groups=groups))
        if len(np.unique(y[tr_cand])) == 2 and len(np.unique(y[te_cand])) == 2:
            return tr_cand, te_cand
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    return next(gss.split(np.zeros(len(y)), y, groups=groups))


def subsample_train_indices_stratified(
    train_idx: np.ndarray,
    y: np.ndarray,
    target_n_train: int,
    random_state: int = 42,
) -> np.ndarray:
    """Stratified-subsample train_idx to exact target_n_train (strictly within train, never touching test)."""
    train_idx = np.asarray(train_idx, dtype=int)
    if target_n_train <= 0 or len(train_idx) <= target_n_train:
        return train_idx
    y_tr = y[train_idx]
    if len(np.unique(y_tr)) == 2 and min(np.bincount(y_tr)) >= 2:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=target_n_train, random_state=random_state)
        sub_local, _ = next(sss.split(train_idx, y_tr))
        return np.sort(train_idx[sub_local])
    rng = np.random.default_rng(random_state)
    return np.sort(rng.choice(train_idx, size=target_n_train, replace=False))


def split_with_precomputed_groups(
    df_clean: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.30,
    n_pca: int = 16,
    random_state: int = 42,
    zero_overlap_warnings: Optional[List[str]] = None,
    split_mode: str = "exact_group",
    stratified: bool = True,
    max_train_rows: Optional[int] = None,
) -> PreparedData:
    """Split using precomputed group labels (stratified group split by default) and train-only transforms."""
    row_hashes = pd.util.hash_pandas_object(df_clean, index=False)

    if stratified:
        train_idx, test_idx = _stratified_group_train_test_indices(
            y=y, groups=groups, test_size=test_size, random_state=random_state
        )
    else:
        train_idx = test_idx = None
        for offset in range(15):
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

    if max_train_rows is not None and len(train_idx) > max_train_rows:
        train_idx = subsample_train_indices_stratified(train_idx, y, max_train_rows, random_state=random_state)

    # Hard assertions: zero exact-row leakage AND zero group leakage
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


def group_aware_split_and_transform(
    df: pd.DataFrame,
    y: np.ndarray,
    test_size: float = 0.30,
    n_pca: int = 16,
    random_state: int = 42,
    dedup_mode: str = "exact",
    eps: float = 0.01,
    coerce_numeric: bool = True,
    precomputed_groups: Optional[np.ndarray] = None,
    stratified: bool = True,
    max_train_rows: Optional[int] = None,
) -> PreparedData:
    """Perform stratified group-aware split ('exact' or true Euclidean 'epsilon') and train-only transforms."""
    if coerce_numeric:
        df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(df)
    else:
        df_clean, numeric_cols, categorical_cols = prepare_uncoerced_features(df)

    zero_overlap_warnings = audit_zero_overlap_features(df_clean, y)

    if precomputed_groups is not None:
        groups = np.asarray(precomputed_groups, dtype=int)
        split_mode = (
            f"true_distance_epsilon_cluster(eps={eps})"
            if dedup_mode == "epsilon"
            else "exact_group"
        )
    elif dedup_mode == "epsilon":
        groups = compute_epsilon_near_duplicate_groups(
            df_clean, numeric_cols, categorical_cols, eps=eps
        )
        split_mode = f"true_distance_epsilon_cluster(eps={eps})"
    else:
        row_hashes = pd.util.hash_pandas_object(df_clean, index=False)
        groups = pd.factorize(row_hashes)[0]
        split_mode = "exact_group"

    return split_with_precomputed_groups(
        df_clean=df_clean,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        y=y,
        groups=groups,
        test_size=test_size,
        n_pca=n_pca,
        random_state=random_state,
        zero_overlap_warnings=zero_overlap_warnings,
        split_mode=split_mode,
        stratified=stratified,
        max_train_rows=max_train_rows,
    )


def random_split_and_transform(
    df: pd.DataFrame,
    y: np.ndarray,
    test_size: float = 0.30,
    coerce_numeric: bool = True,
    n_pca: int = 16,
    random_state: int = 42,
    max_train_rows: Optional[int] = None,
) -> PreparedData:
    """Naive stratified random 70/30 split for Stage 1 & Stage 2 leakage audit comparisons."""
    if coerce_numeric:
        df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(df)
        split_mode = "random_coerced"
    else:
        df_clean, numeric_cols, categorical_cols = prepare_uncoerced_features(df)
        split_mode = "naive_random_unstripped"

    idx = np.arange(len(df_clean))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, stratify=y, random_state=random_state
    )
    if max_train_rows is not None and len(train_idx) > max_train_rows:
        train_idx = subsample_train_indices_stratified(train_idx, y, max_train_rows, random_state=random_state)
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
    coerce_numeric: bool = True,
) -> Tuple[PreparedData, List[str]]:
    """Drop shortcut columns while preserving the EXACT train/test indices."""
    dropped_cols: List[str] = []
    keep_cols: List[str] = []
    for c in df.columns:
        c_low = c.strip().lower()
        if c_low in raw_drop_cols:
            dropped_cols.append(c)
        else:
            keep_cols.append(c)

    df_sub = df[keep_cols].copy()
    if coerce_numeric:
        df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(df_sub)
    else:
        df_clean, numeric_cols, categorical_cols = prepare_uncoerced_features(df_sub)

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
            eff_pca = max(1, min(n_pca, prep.X_train_scaled.shape[1], prep.X_train_scaled.shape[0]))
            prep.pca = PCA(n_components=eff_pca, random_state=random_state)
            prep.X_train_pca = prep.pca.fit_transform(prep.X_train_scaled).astype(np.float32)
            prep.X_test_pca = prep.pca.transform(prep.X_test_scaled).astype(np.float32)
            prep.pca_explained_variance = float(prep.pca.explained_variance_ratio_.sum())

    return prep, sorted(set(dropped_cols))

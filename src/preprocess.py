"""Leak-free preprocessing: numeric coercion, OHE, zero-variance filtering, and group-aware splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit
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
    feature_names: List[str]
    pca_explained_variance: float
    n_unique_groups: int
    n_zero_var_dropped: int
    zero_overlap_warnings: List[str]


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


def group_aware_split_and_transform(
    df: pd.DataFrame,
    y: np.ndarray,
    test_size: float = 0.30,
    n_pca: int = 16,
    random_state: int = 42,
) -> PreparedData:
    """Perform exact-fingerprint GroupShuffleSplit, fit transforms on train only, and build PCA."""
    df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(df)
    zero_overlap_warnings = audit_zero_overlap_features(df_clean, y)

    # Exact-row fingerprint grouping so identical rows NEVER span train and test
    row_hashes = pd.util.hash_pandas_object(df_clean, index=False)
    groups = pd.factorize(row_hashes)[0]
    n_unique_groups = int(len(np.unique(groups)))

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(df_clean, y, groups=groups))

    # Hard assertion: zero exact-row leakage between train and test
    train_hash_set = set(row_hashes.iloc[train_idx].values)
    leak_count = int(sum(1 for h in row_hashes.iloc[test_idx].values if h in train_hash_set))
    assert leak_count == 0, f"CRITICAL: {leak_count} duplicate rows leaked into test set!"

    df_train = df_clean.iloc[train_idx].reset_index(drop=True)
    df_test = df_clean.iloc[test_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_test = y[test_idx]
    groups_train = groups[train_idx]

    # Build raw numeric + OHE matrix (fit STRICTLY on train)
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

    raw_names = [
        name.split("__", 1)[-1] for name in ct.get_feature_names_out()
    ]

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
        feature_names=feature_names,
        pca_explained_variance=pca_var,
        n_unique_groups=n_unique_groups,
        n_zero_var_dropped=n_zero_var_dropped,
        zero_overlap_warnings=zero_overlap_warnings,
    )

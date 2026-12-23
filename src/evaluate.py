"""Baselines, leakage audit, multi-seed splits, group-level paired bootstrap, hardware info, and 300-DPI plots."""

from __future__ import annotations

import ctypes
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.multitest import multipletests

from .data_loader import (
    SYSTEM_A_SHORTCUT_PREFIXES,
    SYSTEM_A_SHORTCUT_RAW_COLS,
    SYSTEM_B_SHORTCUT_RAW_COLS,
)
from .preprocess import (
    PreparedData,
    drop_shortcut_columns_from_prepared,
    group_aware_split_and_transform,
    random_split_and_transform,
    time_ordered_split_and_transform,
)
from .retrieval import SklearnAutoencoder, evaluate_retrieval


def collect_system_hardware() -> Dict[str, Any]:
    """Capture honest CPU, core count, RAM, and thread-pool configuration."""
    cpu_model = platform.processor() or "Unknown CPU"
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if "model name" in line:
                        cpu_model = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass

    logical_cores = os.cpu_count() or 1
    physical_cores: Optional[int] = None
    if platform.system() == "Linux":
        try:
            phys_ids = set()
            core_ids = set()
            cur_phys = None
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("physical id"):
                        cur_phys = line.split(":", 1)[1].strip()
                        phys_ids.add(cur_phys)
                    elif line.startswith("core id"):
                        cid = line.split(":", 1)[1].strip()
                        core_ids.add((cur_phys, cid))
            if core_ids:
                physical_cores = len(core_ids)
        except OSError:
            pass

    ram_gb: Optional[float] = None
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names:
            ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            ram_gb = round(ram_bytes / (1024 ** 3), 2)
        elif platform.system() == "Windows":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = round(stat.ullTotalPhys / (1024 ** 3), 2)
    except Exception:
        pass

    faiss_threads: Optional[int] = None
    try:
        import faiss  # type: ignore

        faiss_threads = int(faiss.omp_get_max_threads())
    except Exception:
        pass

    return {
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_model": cpu_model,
        "physical_cores": physical_cores,
        "logical_cores": int(logical_cores),
        "ram_gb": ram_gb,
        "env_threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "default"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "default"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "default"),
        },
        "faiss_omp_max_threads": faiss_threads,
    }


def group_kfold_ci(
    model,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> Tuple[float, float, float]:
    """Compute leak-free GroupKFold F1 mean and clipped 95% confidence interval."""
    gkf = GroupKFold(n_splits=n_splits)
    scores = []
    for tr, va in gkf.split(X, y, groups=groups):
        m = clone(model)
        m.fit(X[tr], y[tr])
        preds = m.predict(X[va])
        scores.append(f1_score(y[va], preds, zero_division=0))
    arr = np.asarray(scores, dtype=np.float64)
    mean = float(arr.mean())
    if arr.std(ddof=1) == 0:
        return mean, mean, mean
    lo, hi = stats.t.interval(0.95, len(arr) - 1, loc=mean, scale=stats.sem(arr))
    return mean, max(0.0, float(lo)), min(1.0, float(hi))


def _score_predictions(
    y_true: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray | None = None,
) -> Dict[str, float]:
    out = {
        "Accuracy": float(accuracy_score(y_true, preds)),
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
    }
    if probs is not None:
        out["PR_AUC"] = float(average_precision_score(y_true, probs))
    else:
        out["PR_AUC"] = float(average_precision_score(y_true, preds))
    return out


def group_paired_bootstrap_f1(
    preds_rf: np.ndarray,
    preds_comp: np.ndarray,
    y_true: np.ndarray,
    groups_test: np.ndarray,
    n_bootstrap: int = 2000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Vectorized group-level paired bootstrap F1 test over unique test groups."""
    _, inv = np.unique(groups_test, return_inverse=True)
    n_groups = int(inv.max()) + 1

    y_pos = (y_true == 1).astype(np.int64)
    a_pos = (preds_rf == 1).astype(np.int64)
    b_pos = (preds_comp == 1).astype(np.int64)

    # Precompute exact per-group TP, FP, FN counts
    tp_a = np.bincount(inv, weights=(a_pos & y_pos), minlength=n_groups)
    fp_a = np.bincount(inv, weights=(a_pos & (1 - y_pos)), minlength=n_groups)
    fn_a = np.bincount(inv, weights=((1 - a_pos) & y_pos), minlength=n_groups)

    tp_b = np.bincount(inv, weights=(b_pos & y_pos), minlength=n_groups)
    fp_b = np.bincount(inv, weights=(b_pos & (1 - y_pos)), minlength=n_groups)
    fn_b = np.bincount(inv, weights=((1 - b_pos) & y_pos), minlength=n_groups)

    obs_f1_rf = float(f1_score(y_true, preds_rf, zero_division=0))
    obs_f1_comp = float(f1_score(y_true, preds_comp, zero_division=0))
    obs_delta = obs_f1_rf - obs_f1_comp

    rng = np.random.default_rng(random_state)
    deltas = np.empty(n_bootstrap, dtype=np.float64)

    # Chunked multinomial sampling over unique groups (exact & O(B * G) memory-safe)
    probs = np.full(n_groups, 1.0 / n_groups, dtype=np.float64)
    chunk = 200
    for start in range(0, n_bootstrap, chunk):
        end = min(start + chunk, n_bootstrap)
        m = end - start
        counts = rng.multinomial(n_groups, probs, size=m).astype(np.float64)

        TP_a = counts @ tp_a
        FP_a = counts @ fp_a
        FN_a = counts @ fn_a
        den_a = 2.0 * TP_a + FP_a + FN_a
        f1_a = np.where(den_a > 0, (2.0 * TP_a) / den_a, 0.0)

        TP_b = counts @ tp_b
        FP_b = counts @ fp_b
        FN_b = counts @ fn_b
        den_b = 2.0 * TP_b + FP_b + FN_b
        f1_b = np.where(den_b > 0, (2.0 * TP_b) / den_b, 0.0)

        deltas[start:end] = f1_a - f1_b

    ci_lo = float(np.percentile(deltas, 2.5))
    ci_hi = float(np.percentile(deltas, 97.5))
    n_le_zero = int(np.sum(deltas <= 0.0))
    n_ge_zero = int(np.sum(deltas >= 0.0))
    p_raw = min(1.0, (2.0 * min(n_le_zero, n_ge_zero) + 1.0) / (n_bootstrap + 1.0))

    return {
        "n_unique_test_groups": n_groups,
        "n_bootstrap": int(n_bootstrap),
        "f1_dual_branch_rf": round(obs_f1_rf, 4),
        "f1_competitor": round(obs_f1_comp, 4),
        "f1_delta": round(obs_delta, 4),
        "f1_delta_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "p_raw": round(float(p_raw), 6),
    }


def run_progressive_leakage_audit(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    data_stage3: PreparedData,
    data_stage4: PreparedData,
    random_state: int = 42,
) -> pd.DataFrame:
    """5-stage progressive leakage & shortcut audit reporting RF F1 and PR-AUC."""
    sys_name = meta["system"]
    audit_rf_params = dict(
        n_estimators=150,
        max_depth=20,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    def _eval_stage(prep: PreparedData) -> Tuple[float, float]:
        clf = RandomForestClassifier(**audit_rf_params)
        clf.fit(prep.X_train_raw, prep.y_train)
        preds = clf.predict(prep.X_test_raw)
        probs = clf.predict_proba(prep.X_test_raw)[:, 1]
        return (
            float(f1_score(prep.y_test, preds, zero_division=0)),
            float(average_precision_score(prep.y_test, probs)),
        )

    rows: List[Dict[str, Any]] = []

    # Stage 1: Naive random 70/30 split (unstripped identifiers + no numeric coercion + no dedup)
    raw_unstripped = meta.get("raw_unstripped_df", X_df)
    data_s1 = random_split_and_transform(
        raw_unstripped, y, test_size=0.30, coerce_numeric=False, random_state=random_state
    )
    f1_s1, pr_s1 = _eval_stage(data_s1)
    rows.append(
        {
            "System": sys_name,
            "Stage": "Stage 1: Naive Random 70/30 (Unstripped, No Dedup)",
            "Unique_Groups": data_s1.n_unique_groups,
            "Train_Rows": len(data_s1.y_train),
            "Test_Rows": len(data_s1.y_test),
            "Features": len(data_s1.feature_names),
            "RF_F1": round(f1_s1, 4),
            "RF_PR_AUC": round(pr_s1, 4),
            "Delta_F1_vs_Prev": 0.0,
            "Delta_PR_AUC_vs_Prev": 0.0,
            "Notes": "Identifiers kept; string-vs-float artifacts uncoerced; random split",
        }
    )

    # Stage 2: Identifier-stripped + strict pd.to_numeric coercion (random 70/30 split)
    data_s2 = random_split_and_transform(
        X_df, y, test_size=0.30, coerce_numeric=True, random_state=random_state
    )
    f1_s2, pr_s2 = _eval_stage(data_s2)
    rows.append(
        {
            "System": sys_name,
            "Stage": "Stage 2: Identifier-Stripped + Numeric Coercion (Random 70/30)",
            "Unique_Groups": data_s2.n_unique_groups,
            "Train_Rows": len(data_s2.y_train),
            "Test_Rows": len(data_s2.y_test),
            "Features": len(data_s2.feature_names),
            "RF_F1": round(f1_s2, 4),
            "RF_PR_AUC": round(pr_s2, 4),
            "Delta_F1_vs_Prev": round(f1_s2 - f1_s1, 4),
            "Delta_PR_AUC_vs_Prev": round(pr_s2 - pr_s1, 4),
            "Notes": "Direct IDs stripped & strict pd.to_numeric; duplicates still split randomly",
        }
    )

    # Stage 3: Exact-fingerprint GroupShuffleSplit
    f1_s3, pr_s3 = _eval_stage(data_stage3)
    rows.append(
        {
            "System": sys_name,
            "Stage": "Stage 3: Exact-Fingerprint GroupShuffleSplit",
            "Unique_Groups": data_stage3.n_unique_groups,
            "Train_Rows": len(data_stage3.y_train),
            "Test_Rows": len(data_stage3.y_test),
            "Features": len(data_stage3.feature_names),
            "RF_F1": round(f1_s3, 4),
            "RF_PR_AUC": round(pr_s3, 4),
            "Delta_F1_vs_Prev": round(f1_s3 - f1_s2, 4),
            "Delta_PR_AUC_vs_Prev": round(pr_s3 - pr_s2, 4),
            "Notes": "Zero exact-row duplicates crossing train/test",
        }
    )

    # Stage 4: Near-duplicate epsilon-clustered GroupShuffleSplit (eps=0.01)
    f1_s4, pr_s4 = _eval_stage(data_stage4)
    rows.append(
        {
            "System": sys_name,
            "Stage": "Stage 4: Near-Duplicate Epsilon-Clustered Split (eps=0.01)",
            "Unique_Groups": data_stage4.n_unique_groups,
            "Train_Rows": len(data_stage4.y_train),
            "Test_Rows": len(data_stage4.y_test),
            "Features": len(data_stage4.feature_names),
            "RF_F1": round(f1_s4, 4),
            "RF_PR_AUC": round(pr_s4, 4),
            "Delta_F1_vs_Prev": round(f1_s4 - f1_s3, 4),
            "Delta_PR_AUC_vs_Prev": round(pr_s4 - pr_s3, 4),
            "Notes": "Standardized near-duplicates (d<=0.01 / 2-dec grid) grouped before split",
        }
    )

    # Stage 5: Indirect-shortcut ablation on top of Stage 4
    if sys_name == "System A":
        data_s5, dropped = drop_shortcut_columns_from_prepared(
            X_df,
            y,
            data_stage4,
            raw_drop_cols=SYSTEM_A_SHORTCUT_RAW_COLS,
            ohe_drop_prefixes=SYSTEM_A_SHORTCUT_PREFIXES,
            random_state=random_state,
        )
    else:
        data_s5, dropped = drop_shortcut_columns_from_prepared(
            X_df,
            y,
            data_stage4,
            raw_drop_cols=SYSTEM_B_SHORTCUT_RAW_COLS,
            ohe_drop_prefixes=tuple(SYSTEM_B_SHORTCUT_RAW_COLS),
            random_state=random_state,
        )
    f1_s5, pr_s5 = _eval_stage(data_s5)
    rows.append(
        {
            "System": sys_name,
            "Stage": "Stage 5: Indirect-Shortcut Ablation (on Stage 4 Split)",
            "Unique_Groups": data_s5.n_unique_groups,
            "Train_Rows": len(data_s5.y_train),
            "Test_Rows": len(data_s5.y_test),
            "Features": len(data_s5.feature_names),
            "RF_F1": round(f1_s5, 4),
            "RF_PR_AUC": round(pr_s5, 4),
            "Delta_F1_vs_Prev": round(f1_s5 - f1_s4, 4),
            "Delta_PR_AUC_vs_Prev": round(pr_s5 - pr_s4, 4),
            "Notes": f"Dropped shortcuts ({len(dropped)}): {', '.join(dropped) if dropped else 'none present'}",
        }
    )

    return pd.DataFrame(rows)


def run_multiseed_and_temporal_splits(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    best_rf_template: RandomForestClassifier,
    seeds: Tuple[int, ...] = (42, 101, 202, 303, 404),
) -> Dict[str, Any]:
    """Run 5 GroupShuffleSplit seeds and (on System B) a chronological 70/30 split."""
    per_seed = []
    f1s = []
    pr_aucs = []

    for seed in seeds:
        prep = group_aware_split_and_transform(
            X_df, y, test_size=0.30, n_pca=16, random_state=seed, dedup_mode="exact"
        )
        clf = clone(best_rf_template)
        clf.set_params(random_state=seed)
        clf.fit(prep.X_train_raw, prep.y_train)
        preds = clf.predict(prep.X_test_raw)
        probs = clf.predict_proba(prep.X_test_raw)[:, 1]
        f1_v = float(f1_score(prep.y_test, preds, zero_division=0))
        pr_v = float(average_precision_score(prep.y_test, probs))
        f1s.append(f1_v)
        pr_aucs.append(pr_v)
        per_seed.append(
            {
                "seed": int(seed),
                "train_rows": int(len(prep.y_train)),
                "test_rows": int(len(prep.y_test)),
                "test_mitm_rate": round(float(prep.y_test.mean()), 4),
                "rf_f1": round(f1_v, 4),
                "rf_pr_auc": round(pr_v, 4),
            }
        )

    def _mean_ci(vals: List[float]) -> Dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        if std == 0.0:
            lo, hi = mean, mean
        else:
            lo, hi = stats.t.interval(0.95, len(arr) - 1, loc=mean, scale=stats.sem(arr))
            lo, hi = max(0.0, float(lo)), min(1.0, float(hi))
        return {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "ci_95": [round(lo, 4), round(hi, 4)],
        }

    result: Dict[str, Any] = {
        "seeds": list(seeds),
        "per_seed": per_seed,
        "f1_summary": _mean_ci(f1s),
        "pr_auc_summary": _mean_ci(pr_aucs),
    }

    # On System B (or whenever timestamps exist), run a time-ordered 70/30 split
    timestamps = meta.get("timestamps")
    if timestamps is not None:
        prep_time = time_ordered_split_and_transform(
            X_df, y, timestamps=timestamps, test_size=0.30, n_pca=16, random_state=42
        )
        clf_t = clone(best_rf_template)
        clf_t.fit(prep_time.X_train_raw, prep_time.y_train)
        preds_t = clf_t.predict(prep_time.X_test_raw)
        probs_t = clf_t.predict_proba(prep_time.X_test_raw)[:, 1]
        scores_t = _score_predictions(prep_time.y_test, preds_t, probs_t)
        result["time_ordered_70_30_split"] = {
            "timestamp_col_used_for_split_only": meta.get("timestamp_col"),
            "train_rows": int(len(prep_time.y_train)),
            "test_rows": int(len(prep_time.y_test)),
            "train_mitm_rate": round(float(prep_time.y_train.mean()), 4),
            "test_mitm_rate": round(float(prep_time.y_test.mean()), 4),
            "rf_accuracy": round(scores_t["Accuracy"], 4),
            "rf_precision": round(scores_t["Precision"], 4),
            "rf_recall": round(scores_t["Recall"], 4),
            "rf_f1": round(scores_t["F1"], 4),
            "rf_pr_auc": round(scores_t["PR_AUC"], 4),
        }

    return result


def run_baselines_and_ablation(
    data: PreparedData,
    best_rf: RandomForestClassifier,
    system_name: str,
    n_bootstrap: int = 2000,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Run null baselines, supervised ML baselines, ablations, and group-level paired bootstrap."""
    rows: List[Dict[str, Any]] = []

    # 1. Proposed Dual-Branch: Raw-Feature RF
    t0 = time.perf_counter()
    rf_preds = best_rf.predict(data.X_test_raw)
    rf_probs = best_rf.predict_proba(data.X_test_raw)[:, 1]
    rf_inf_ms = ((time.perf_counter() - t0) * 1000.0) / len(data.y_test)
    rows.append(
        {
            "System": system_name,
            "Category": "Proposed",
            "Method": "Dual-Branch RF (Raw Features) [Ours]",
            **_score_predictions(data.y_test, rf_preds, rf_probs),
            "P@1": np.nan,
            "P@3": np.nan,
            "MRR": np.nan,
            "Inf_ms_per_sample": round(rf_inf_ms, 4),
            "Notes": "",
        }
    )

    # 2. Proposed Dual-Branch: PCA(16) + k-NN (k=3) Retrieval
    ret_pca, _, _, _ = evaluate_retrieval(
        data.X_train_pca, data.y_train, data.X_test_pca, data.y_test, k_list=(1, 3)
    )
    knn_pca = KNeighborsClassifier(n_neighbors=3).fit(data.X_train_pca, data.y_train)
    knn_preds = knn_pca.predict(data.X_test_pca)
    knn_probs = knn_pca.predict_proba(data.X_test_pca)[:, 1]
    rows.append(
        {
            "System": system_name,
            "Category": "Proposed",
            "Method": "Dual-Branch PCA(16) + k-NN (k=3) [Ours]",
            **_score_predictions(data.y_test, knn_preds, knn_probs),
            "P@1": ret_pca["Precision@1"],
            "P@3": ret_pca["Precision@3"],
            "MRR": ret_pca["MRR"],
            "Inf_ms_per_sample": np.nan,
            "Notes": f"MitM_P@1={ret_pca['MitM_Precision@1']:.4f}",
        }
    )

    # 3. Ablation: Coupled PCA + RF
    rf_pca = clone(best_rf).fit(data.X_train_pca, data.y_train)
    rf_pca_preds = rf_pca.predict(data.X_test_pca)
    rf_pca_probs = rf_pca.predict_proba(data.X_test_pca)[:, 1]
    rows.append(
        {
            "System": system_name,
            "Category": "Ablation",
            "Method": "Coupled PCA(16) + RF (No Decoupling)",
            **_score_predictions(data.y_test, rf_pca_preds, rf_pca_probs),
            "P@1": np.nan,
            "P@3": np.nan,
            "MRR": np.nan,
            "Inf_ms_per_sample": np.nan,
            "Notes": "",
        }
    )

    # 4. Ablation: Raw Scaled Euclidean k-NN (No PCA)
    ret_raw, _, _, _ = evaluate_retrieval(
        data.X_train_scaled, data.y_train, data.X_test_scaled, data.y_test, k_list=(1, 3)
    )
    knn_raw = KNeighborsClassifier(n_neighbors=3).fit(data.X_train_scaled, data.y_train)
    rows.append(
        {
            "System": system_name,
            "Category": "Ablation",
            "Method": "Raw Scaled Euclidean k-NN (No PCA)",
            **_score_predictions(
                data.y_test,
                knn_raw.predict(data.X_test_scaled),
                knn_raw.predict_proba(data.X_test_scaled)[:, 1],
            ),
            "P@1": ret_raw["Precision@1"],
            "P@3": ret_raw["Precision@3"],
            "MRR": ret_raw["MRR"],
            "Inf_ms_per_sample": np.nan,
            "Notes": f"MitM_P@1={ret_raw['MitM_Precision@1']:.4f}",
        }
    )

    # 5. Ablation: Autoencoder(16) + k-NN
    ae = SklearnAutoencoder(
        latent_dim=min(16, data.X_train_scaled.shape[1]), random_state=random_state
    )
    X_tr_ae = ae.fit_transform(data.X_train_scaled)
    X_te_ae = ae.transform(data.X_test_scaled)
    ret_ae, _, _, _ = evaluate_retrieval(X_tr_ae, data.y_train, X_te_ae, data.y_test, k_list=(1, 3))
    knn_ae = KNeighborsClassifier(n_neighbors=3).fit(X_tr_ae, data.y_train)
    rows.append(
        {
            "System": system_name,
            "Category": "Ablation",
            "Method": "Autoencoder(16) + k-NN (k=3)",
            **_score_predictions(
                data.y_test,
                knn_ae.predict(X_te_ae),
                knn_ae.predict_proba(X_te_ae)[:, 1],
            ),
            "P@1": ret_ae["Precision@1"],
            "P@3": ret_ae["Precision@3"],
            "MRR": ret_ae["MRR"],
            "Inf_ms_per_sample": np.nan,
            "Notes": f"MitM_P@1={ret_ae['MitM_Precision@1']:.4f}",
        }
    )

    # 6. Null Baselines: Majority Class & Depth-1 Decision Stump (fit on raw features for interpretable threshold)
    dummy = DummyClassifier(strategy="most_frequent").fit(data.X_train_raw, data.y_train)
    dummy_preds = dummy.predict(data.X_test_raw)
    dummy_probs = dummy.predict_proba(data.X_test_raw)[:, 1]
    rows.append(
        {
            "System": system_name,
            "Category": "Null Baseline",
            "Method": "Majority Class (Dummy)",
            **_score_predictions(data.y_test, dummy_preds, dummy_probs),
            "P@1": np.nan,
            "P@3": np.nan,
            "MRR": np.nan,
            "Inf_ms_per_sample": np.nan,
            "Notes": "Always predicts most frequent training class",
        }
    )

    stump = DecisionTreeClassifier(
        max_depth=1, class_weight="balanced", random_state=random_state
    ).fit(data.X_train_raw, data.y_train)
    stump_preds = stump.predict(data.X_test_raw)
    stump_probs = stump.predict_proba(data.X_test_raw)[:, 1]
    split_feat_idx = int(stump.tree_.feature[0])
    split_thresh = float(stump.tree_.threshold[0])
    split_feat_name = (
        data.feature_names[split_feat_idx]
        if 0 <= split_feat_idx < len(data.feature_names)
        else "none"
    )
    stump_info = {
        "feature": split_feat_name,
        "threshold": round(split_thresh, 6),
        "rule": f"{split_feat_name} <= {split_thresh:.4f}",
    }
    rows.append(
        {
            "System": system_name,
            "Category": "Null Baseline",
            "Method": "Decision Stump (max_depth=1)",
            **_score_predictions(data.y_test, stump_preds, stump_probs),
            "P@1": np.nan,
            "P@3": np.nan,
            "MRR": np.nan,
            "Inf_ms_per_sample": np.nan,
            "Notes": f"Split: {stump_info['rule']}",
        }
    )

    # 7. Standard Supervised Baselines (on scaled raw features)
    baselines = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", class_weight="balanced", probability=True, random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "MLP (Neural Net)": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=200, random_state=random_state
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, class_weight="balanced", random_state=random_state
        ),
        "Naive Bayes": GaussianNB(),
    }

    baseline_preds: Dict[str, np.ndarray] = {}
    for name, clf in baselines.items():
        clf.fit(data.X_train_scaled, data.y_train)
        preds = clf.predict(data.X_test_scaled)
        probs = clf.predict_proba(data.X_test_scaled)[:, 1] if hasattr(clf, "predict_proba") else None
        baseline_preds[name] = preds
        rows.append(
            {
                "System": system_name,
                "Category": "Baseline",
                "Method": name,
                **_score_predictions(data.y_test, preds, probs),
                "P@1": np.nan,
                "P@3": np.nan,
                "MRR": np.nan,
                "Inf_ms_per_sample": np.nan,
                "Notes": "",
            }
        )

    # 8. Group-Level Paired Bootstrap Statistical Tests (B=2000) with Holm-Bonferroni correction
    comparisons = [
        ("Decision Tree", baseline_preds["Decision Tree"]),
        ("MLP (Neural Net)", baseline_preds["MLP (Neural Net)"]),
        ("Gradient Boosting", baseline_preds["Gradient Boosting"]),
        ("SVM (RBF)", baseline_preds["SVM (RBF)"]),
        ("Logistic Regression", baseline_preds["Logistic Regression"]),
        ("Coupled PCA(16) + RF", rf_pca_preds),
    ]
    boot_results: Dict[str, Dict[str, Any]] = {}
    raw_pvals: List[float] = []
    comp_names: List[str] = []

    for idx, (comp_name, comp_preds) in enumerate(comparisons):
        res = group_paired_bootstrap_f1(
            preds_rf=rf_preds,
            preds_comp=comp_preds,
            y_true=data.y_test,
            groups_test=data.groups_test,
            n_bootstrap=n_bootstrap,
            random_state=random_state + idx,
        )
        boot_results[f"Dual_Branch_RF_vs_{comp_name}"] = res
        raw_pvals.append(res["p_raw"])
        comp_names.append(f"Dual_Branch_RF_vs_{comp_name}")

    reject, p_holm, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")
    for key, adj_p, is_sig in zip(comp_names, p_holm, reject):
        boot_results[key]["p_holm"] = round(float(adj_p), 6)
        boot_results[key]["significant_holm_0.05"] = bool(is_sig)

    return pd.DataFrame(rows), boot_results, stump_info


def plot_shap_comparison(
    shap_a: pd.DataFrame,
    shap_b: pd.DataFrame,
    out_path: Path,
    top_n: int = 10,
) -> None:
    """Save 300-DPI side-by-side raw-feature SHAP importance chart for System A and System B."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    configs = [
        (axes[0], shap_a.head(top_n).iloc[::-1], "System A: Edge-IIoTset (IoT/IIoT)", "#1f5a99"),
        (axes[1], shap_b.head(top_n).iloc[::-1], "System B: CIC MitM (Enterprise LAN)", "#c05621"),
    ]
    for ax, df_top, title, color in configs:
        ax.barh(df_top["Feature"], df_top["Mean_Abs_SHAP"], color=color, edgecolor="none")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean |SHAP Value| (MitM Class)", fontsize=9.5)
        ax.tick_params(axis="both", labelsize=8.5)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_latency_scaling(latency_df: pd.DataFrame, out_path: Path) -> None:
    """Save 300-DPI IEEE-ready query latency scaling chart (Brute-Force vs. FAISS HNSW/KDTree)."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    x = latency_df["Index Size"]
    cols = [c for c in latency_df.columns if c.endswith("(ms/query)")]
    colors = ["#c53030", "#1f5a99"]
    markers = ["o", "s"]

    for col, color, marker in zip(cols, colors, markers):
        ax.plot(
            x,
            latency_df[col],
            marker=marker,
            linewidth=2.0,
            markersize=5.5,
            label=col,
            color=color,
        )

    ax.set_title("Similarity Retrieval Latency vs. Historical Index Size", fontsize=11, fontweight="bold")
    ax.set_xlabel("Indexed Historical Alerts (N)", fontsize=10)
    ax.set_ylabel("Mean Query Latency (ms / alert)", fontsize=10)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

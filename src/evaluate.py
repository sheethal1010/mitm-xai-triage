"""v5 Evaluation: stratified fixed-n_train 5-stage audit, MCC/normalized-lift, 5-seed epsilon sweep, Real Arpwatch bootstrap, & 300-DPI plots."""

from __future__ import annotations

import ctypes
import gc
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.multitest import multipletests

from .data_loader import get_shortcut_spec
from .explain import compute_shap_for_rf
from .preprocess import (
    PreparedData,
    clean_and_coerce_features,
    compute_multi_epsilon_groups,
    drop_shortcut_columns_from_prepared,
    group_aware_split_and_transform,
    random_split_and_transform,
    split_with_precomputed_groups,
    time_ordered_split_and_transform,
)
from .retrieval import SklearnAutoencoder, evaluate_retrieval
from .stateful import (
    RealArpwatchBaseline,
    compute_causal_stateful_features_stream,
    compute_v5_binary_metrics,
    evaluate_rule_variants_for_system,
)


def _fast_1nn_distances(X_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Exact 1-NN Euclidean distances via FAISS IndexFlatL2 (or brute fallback)."""
    try:
        import faiss  # type: ignore

        X_tr_f32 = np.ascontiguousarray(X_train.astype(np.float32))
        X_te_f32 = np.ascontiguousarray(X_test.astype(np.float32))
        flat = faiss.IndexFlatL2(X_tr_f32.shape[1])
        flat.add(X_tr_f32)
        d_sq, _ = flat.search(X_te_f32, 1)
        return np.sqrt(np.maximum(d_sq[:, 0], 0.0))
    except ImportError:
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="brute", n_jobs=-1)
        nn.fit(X_train)
        d1, _ = nn.kneighbors(X_test)
        return d1[:, 0]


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
            core_ids = set()
            cur_phys = None
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("physical id"):
                        cur_phys = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core_ids.add((cur_phys, line.split(":", 1)[1].strip()))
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
    eff_splits = min(n_splits, max(2, len(np.unique(groups))))
    gkf = GroupKFold(n_splits=eff_splits)
    scores = []
    for tr, va in gkf.split(X, y, groups=groups):
        m = clone(model)
        m.fit(X[tr], y[tr])
        preds = m.predict(X[va])
        scores.append(f1_score(y[va], preds, zero_division=0))
    arr = np.asarray(scores, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) < 2 or arr.std(ddof=1) == 0:
        return mean, mean, mean
    lo, hi = stats.t.interval(0.95, len(arr) - 1, loc=mean, scale=stats.sem(arr))
    return mean, max(0.0, float(lo)), min(1.0, float(hi))


def _score_predictions(
    y_true: np.ndarray,
    preds: np.ndarray,
    scores: np.ndarray | None = None,
) -> Dict[str, float]:
    pi = float((y_true == 1).mean()) if len(y_true) > 0 else 0.0
    score_vec = scores if scores is not None else preds
    has_both = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, score_vec)) if has_both else float("nan")
    roc_auc = float(roc_auc_score(y_true, score_vec)) if has_both else float("nan")
    raw_lift = (pr_auc - pi) if has_both else float("nan")
    norm_lift = ((pr_auc - pi) / max(1.0 - pi, 1e-12)) if has_both else float("nan")
    mcc = float(matthews_corrcoef(y_true, preds)) if has_both else 0.0
    f1_triv = (2.0 * pi / (1.0 + pi)) if pi > 0 else 0.0
    return {
        "Accuracy": float(accuracy_score(y_true, preds)),
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
        "MCC": round(mcc, 4),
        "PR_AUC": round(pr_auc, 4) if np.isfinite(pr_auc) else float("nan"),
        "Raw_Lift": round(raw_lift, 4) if np.isfinite(raw_lift) else float("nan"),
        "Normalized_Lift": round(norm_lift, 4) if np.isfinite(norm_lift) else float("nan"),
        "F1_Trivial_AllPos": round(f1_triv, 4),
        "ROC_AUC": round(roc_auc, 4) if np.isfinite(roc_auc) else float("nan"),
    }


def _get_continuous_scores(clf: Any, X: np.ndarray) -> np.ndarray:
    """Return positive-class probability or decision_function score vector."""
    if hasattr(clf, "predict_proba"):
        return np.asarray(clf.predict_proba(X)[:, 1], dtype=np.float64)
    if hasattr(clf, "decision_function"):
        return np.asarray(clf.decision_function(X), dtype=np.float64)
    return np.asarray(clf.predict(X), dtype=np.float64)


def _internal_val_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    is_group_split: bool = True,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build an internal 80/20 group-matched validation fold strictly inside training data."""
    n_unique_g = len(np.unique(groups_train))
    if is_group_split and n_unique_g >= 10:
        for offset in range(10):
            gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state + 100 + offset)
            tr_c, va_c = next(gss.split(X_train, y_train, groups=groups_train))
            if len(np.unique(y_train[tr_c])) == 2 and len(np.unique(y_train[va_c])) == 2:
                return tr_c, va_c
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state + 100)
    return next(sss.split(X_train, y_train))


def _best_f1_threshold(val_scores: np.ndarray, y_val: np.ndarray, default_thr: float = 0.50) -> float:
    """Select F1-maximizing threshold on validation scores (handles both [0,1] probs and margins)."""
    if val_scores.min() >= 0.0 and val_scores.max() <= 1.0:
        grid = np.linspace(0.05, 0.95, 181)
    else:
        grid = np.unique(np.percentile(val_scores, np.linspace(5, 95, 181)))
    best_t = default_thr
    best_f1 = -1.0
    for thr in grid:
        f1_v = float(f1_score(y_val, (val_scores >= thr).astype(int), zero_division=0))
        if f1_v > best_f1 + 1e-12 or (
            abs(f1_v - best_f1) <= 1e-12 and abs(thr - default_thr) < abs(best_t - default_thr)
        ):
            best_f1 = f1_v
            best_t = float(thr)
    return round(best_t, 4)


def select_validation_threshold_leak_free(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    estimator_template: Any,
    is_group_split: bool = True,
    random_state: int = 42,
) -> float:
    """Select F1-maximizing threshold STRICTLY on an internal training validation fold."""
    val_tr, val_va = _internal_val_split(
        X_train, y_train, groups_train, is_group_split=is_group_split, random_state=random_state
    )
    clf_val = clone(estimator_template)
    clf_val.fit(X_train[val_tr], y_train[val_tr])
    val_scores = _get_continuous_scores(clf_val, X_train[val_va])
    default_thr = 0.50 if hasattr(clf_val, "predict_proba") else 0.0
    return _best_f1_threshold(val_scores, y_train[val_va], default_thr=default_thr)


def fit_and_eval_with_val_threshold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    rf_template: Any,
    is_group_split: bool = True,
    random_state: int = 42,
    return_probs: bool = False,
) -> Dict[str, Any]:
    """Fit unified estimator on full training set, tune Val_Threshold inside train, evaluate v5 metrics on test."""
    val_thresh = select_validation_threshold_leak_free(
        X_train, y_train, groups_train, rf_template, is_group_split=is_group_split, random_state=random_state
    )
    clf = clone(rf_template)
    clf.fit(X_train, y_train)
    preds_05 = clf.predict(X_test)
    scores = _get_continuous_scores(clf, X_test)
    preds_vt = (scores >= val_thresh).astype(int)

    f1_05 = float(f1_score(y_test, preds_05, zero_division=0))
    v5_m = compute_v5_binary_metrics(y_test, scores, threshold=val_thresh, preds_override=preds_vt)

    out: Dict[str, Any] = {
        "rf_f1_default05": round(f1_05, 4),
        "rf_f1_val_tuned": v5_m["f1_val_tuned"],
        "f1_val_tuned": v5_m["f1_val_tuned"],
        "f1_trivial_all_pos": v5_m["f1_trivial_all_pos"],
        "val_threshold": v5_m["val_threshold"],
        "pr_auc": v5_m["pr_auc"],
        "roc_auc": v5_m["roc_auc"],
        "raw_lift": v5_m["raw_lift"],
        "normalized_lift": v5_m["normalized_lift"],
        "mcc": v5_m["mcc"],
        "pr_auc_lift_over_chance": v5_m["raw_lift"],
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "pi_train": round(float((y_train == 1).mean()), 4),
        "pi_test": v5_m["pi_test"],
    }
    if return_probs:
        out["_probs"] = scores
        out["_preds_vt"] = preds_vt
        out["_clf"] = clf
    return out


def _make_audit_row(
    sys_name: str,
    stage_label: str,
    prep: PreparedData,
    eval_res: Dict[str, Any],
    n_exact_groups: int,
    n_eps_clusters: int,
    notes: str = "",
) -> Dict[str, Any]:
    pi_train = round(float((prep.y_train == 1).mean()), 4)
    test_mitm_count = int((prep.y_test == 1).sum())
    pi_test = round(float((prep.y_test == 1).mean()), 4)
    u_tr_g = int(len(np.unique(prep.groups_train)))
    u_te_g = int(len(np.unique(prep.groups_test)))
    u_te_mitm_g = int(len(np.unique(prep.groups_test[prep.y_test == 1]))) if test_mitm_count > 0 else 0
    return {
        "System": sys_name,
        "Stage": stage_label,
        "clustering_feature_set": "stateless_standardized_features",
        "n_train": int(len(prep.y_train)),
        "n_test": int(len(prep.y_test)),
        "pi_train": pi_train,
        "pi_test": pi_test,
        "Test_MitM_Count": test_mitm_count,
        "n_exact_groups": int(n_exact_groups),
        "n_eps_clusters": int(n_eps_clusters),
        "Unique_Train_Groups": u_tr_g,
        "Unique_Test_Groups": u_te_g,
        "Unique_Test_MitM_Groups": u_te_mitm_g,
        "RF_F1_Default05": eval_res["rf_f1_default05"],
        "f1_val_tuned": eval_res["f1_val_tuned"],
        "f1_trivial_all_pos": eval_res["f1_trivial_all_pos"],
        "Val_Threshold": eval_res["val_threshold"],
        "pr_auc": eval_res["pr_auc"],
        "raw_lift": eval_res["raw_lift"],
        "normalized_lift": eval_res["normalized_lift"],
        "mcc": eval_res["mcc"],
        "RF_ROC_AUC": eval_res["roc_auc"],
        "Features": int(len(prep.feature_names)),
        "Notes": notes,
    }


def run_progressive_leakage_audit_v5(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    data_stage3: PreparedData,
    data_stage4: PreparedData,
    best_rf_template: RandomForestClassifier,
    random_state: int = 42,
    run_isolated: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """v5 Unified 5-stage progressive audit with stratified group splits, fixed n_train, & Stage 3b size-matched control."""
    sys_name = meta["system"]
    raw_unstripped = meta.get("raw_unstripped_df", X_df)
    raw_drop, ohe_pref = get_shortcut_spec(sys_name)

    n_exact_groups = int(data_stage3.n_unique_groups)
    n_eps_clusters = int(data_stage4.n_unique_groups)

    # Fixed training set size across Stages 1, 2, 3b (size-matched), 4, and 5 so n_train does not confound drops
    fixed_n_train = min(
        int(round(len(y) * 0.70)),
        int(len(data_stage3.train_idx)),
        int(len(data_stage4.train_idx)),
    )

    prog_rows: List[Dict[str, Any]] = []

    # Stage 1: Naive random 70/30 (unstripped, uncoerced, fixed n_train)
    data_s1 = random_split_and_transform(
        raw_unstripped, y, test_size=0.30, coerce_numeric=False,
        random_state=random_state, max_train_rows=fixed_n_train,
    )
    res_s1 = fit_and_eval_with_val_threshold(
        data_s1.X_train_raw, data_s1.y_train, data_s1.groups_train,
        data_s1.X_test_raw, data_s1.y_test,
        rf_template=best_rf_template, is_group_split=False, random_state=random_state,
    )
    prog_rows.append(
        _make_audit_row(
            sys_name,
            "Stage 1: Naive Random 70/30 (Unstripped, Uncoerced)",
            data_s1, res_s1, n_exact_groups, n_eps_clusters,
            notes=f"Direct IDs kept; uncoerced; fixed n_train={fixed_n_train}",
        )
    )

    # Stage 2: ID-stripped + numeric coercion (random 70/30, fixed n_train)
    data_s2 = random_split_and_transform(
        X_df, y, test_size=0.30, coerce_numeric=True,
        random_state=random_state, max_train_rows=fixed_n_train,
    )
    res_s2 = fit_and_eval_with_val_threshold(
        data_s2.X_train_raw, data_s2.y_train, data_s2.groups_train,
        data_s2.X_test_raw, data_s2.y_test,
        rf_template=best_rf_template, is_group_split=False, random_state=random_state,
    )
    prog_rows.append(
        _make_audit_row(
            sys_name,
            "Stage 2: ID-Stripped + Numeric Coercion (Random 70/30)",
            data_s2, res_s2, n_exact_groups, n_eps_clusters,
            notes=f"Direct IDs stripped & coerced; fixed n_train={fixed_n_train}",
        )
    )

    # Stage 3: Exact-fingerprint Stratified GroupSplit (matches Tables 3 & 4 identically!)
    res_s3 = fit_and_eval_with_val_threshold(
        data_stage3.X_train_raw, data_stage3.y_train, data_stage3.groups_train,
        data_stage3.X_test_raw, data_stage3.y_test,
        rf_template=best_rf_template, is_group_split=True, random_state=random_state,
    )
    prog_rows.append(
        _make_audit_row(
            sys_name,
            "Stage 3: Exact-Fingerprint Stratified GroupSplit",
            data_stage3, res_s3, n_exact_groups, n_eps_clusters,
            notes="Zero exact-row duplicates crossing train/test (matches Tables 3 & 4 identically)",
        )
    )

    # Stage 3b: Size-Matched Stage 3 Control (exact same fixed_n_train as Stage 4)
    data_s3b = group_aware_split_and_transform(
        X_df, y, test_size=0.30, n_pca=16, random_state=random_state,
        dedup_mode="exact", stratified=True, max_train_rows=fixed_n_train,
    )
    res_s3b = fit_and_eval_with_val_threshold(
        data_s3b.X_train_raw, data_s3b.y_train, data_s3b.groups_train,
        data_s3b.X_test_raw, data_s3b.y_test,
        rf_template=best_rf_template, is_group_split=True, random_state=random_state,
    )
    prog_rows.append(
        _make_audit_row(
            sys_name,
            "Stage 3b: Exact-Fingerprint Size-Matched Control",
            data_s3b, res_s3b, n_exact_groups, n_eps_clusters,
            notes=f"Exact Stratified GroupSplit capped to fixed n_train={fixed_n_train} (size-matched to S4)",
        )
    )

    # Stage 4: True Euclidean distance epsilon-clustered Stratified GroupSplit (eps=0.01)
    # Use fixed_n_train-capped version if Stage 4 had slightly more train rows than fixed_n_train
    if len(data_stage4.train_idx) > fixed_n_train:
        full_g4 = np.empty(len(y), dtype=int)
        full_g4[data_stage4.train_idx] = data_stage4.groups_train
        full_g4[data_stage4.test_idx] = data_stage4.groups_test
        data_s4_eval = group_aware_split_and_transform(
            X_df, y, test_size=0.30, n_pca=16, random_state=random_state,
            dedup_mode="epsilon", eps=0.01, precomputed_groups=full_g4,
            stratified=True, max_train_rows=fixed_n_train,
        )
    else:
        data_s4_eval = data_stage4

    res_s4 = fit_and_eval_with_val_threshold(
        data_s4_eval.X_train_raw, data_s4_eval.y_train, data_s4_eval.groups_train,
        data_s4_eval.X_test_raw, data_s4_eval.y_test,
        rf_template=best_rf_template, is_group_split=True, random_state=random_state,
    )
    prog_rows.append(
        _make_audit_row(
            sys_name,
            "Stage 4: True-Distance Epsilon-Clustered Split (eps=0.01)",
            data_s4_eval, res_s4, n_exact_groups, n_eps_clusters,
            notes=f"FAISS range_search(eps=0.01) StratifiedGroupKFold; fixed n_train={len(data_s4_eval.y_train)}",
        )
    )

    # Stage 5: Indirect-shortcut ablation on Stage 4 split (exact same train/test indices)
    data_s5, dropped_s5 = drop_shortcut_columns_from_prepared(
        X_df, y, data_s4_eval, raw_drop_cols=raw_drop, ohe_drop_prefixes=ohe_pref, random_state=random_state
    )
    res_s5 = fit_and_eval_with_val_threshold(
        data_s5.X_train_raw, data_s5.y_train, data_s5.groups_train,
        data_s5.X_test_raw, data_s5.y_test,
        rf_template=best_rf_template, is_group_split=True, random_state=random_state,
    )
    prog_rows.append(
        _make_audit_row(
            sys_name,
            "Stage 5: Indirect-Shortcut Ablation (on Stage 4 Split)",
            data_s5, res_s5, n_exact_groups, n_eps_clusters,
            notes=f"Dropped shortcuts ({len(dropped_s5)}): {', '.join(dropped_s5) if dropped_s5 else 'none'}",
        )
    )

    iso_rows: List[Dict[str, Any]] = []
    if run_isolated:
        base_f1 = res_s1["f1_val_tuned"]
        base_nl = res_s1["normalized_lift"]

        def _add_iso(label: str, prep: PreparedData, res: Dict[str, Any], note: str) -> None:
            r = _make_audit_row(sys_name, label, prep, res, n_exact_groups, n_eps_clusters, notes=note)
            r["Delta_F1_ValTuned_vs_Base"] = round(res["f1_val_tuned"] - base_f1, 4)
            r["Delta_NormLift_vs_Base"] = round(res["normalized_lift"] - base_nl, 4)
            iso_rows.append(r)

        _add_iso("Base: Naive Random 70/30 (No Controls)", data_s1, res_s1, "Reference unstripped random split")
        _add_iso("Isolated Control 1: ID Stripping + Coercion Only", data_s2, res_s2, "Applied to Base")

        data_iso_exact = group_aware_split_and_transform(
            raw_unstripped, y, test_size=0.30, dedup_mode="exact", coerce_numeric=False,
            random_state=random_state, stratified=True, max_train_rows=fixed_n_train,
        )
        res_iso_exact = fit_and_eval_with_val_threshold(
            data_iso_exact.X_train_raw, data_iso_exact.y_train, data_iso_exact.groups_train,
            data_iso_exact.X_test_raw, data_iso_exact.y_test,
            rf_template=best_rf_template, is_group_split=True, random_state=random_state,
        )
        _add_iso("Isolated Control 2: Exact-Fingerprint Dedup Only", data_iso_exact, res_iso_exact, "On Base")

        data_iso_eps = group_aware_split_and_transform(
            raw_unstripped, y, test_size=0.30, dedup_mode="epsilon", eps=0.01, coerce_numeric=False,
            random_state=random_state, stratified=True, max_train_rows=fixed_n_train,
        )
        res_iso_eps = fit_and_eval_with_val_threshold(
            data_iso_eps.X_train_raw, data_iso_eps.y_train, data_iso_eps.groups_train,
            data_iso_eps.X_test_raw, data_iso_eps.y_test,
            rf_template=best_rf_template, is_group_split=True, random_state=random_state,
        )
        _add_iso("Isolated Control 3: Distance Clustering (eps=0.01) Only", data_iso_eps, res_iso_eps, "On Base")

        data_iso_short, dropped_iso = drop_shortcut_columns_from_prepared(
            raw_unstripped, y, data_s1, raw_drop_cols=raw_drop, ohe_drop_prefixes=ohe_pref,
            random_state=random_state, coerce_numeric=False,
        )
        res_iso_short = fit_and_eval_with_val_threshold(
            data_iso_short.X_train_raw, data_iso_short.y_train, data_iso_short.groups_train,
            data_iso_short.X_test_raw, data_iso_short.y_test,
            rf_template=best_rf_template, is_group_split=False, random_state=random_state,
        )
        _add_iso(
            "Isolated Control 4: Indirect-Shortcut Removal Only",
            data_iso_short, res_iso_short, f"Dropped shortcuts ({len(dropped_iso)}) on Base",
        )
        _add_iso("All Controls Combined (Stage 5)", data_s5, res_s5, "All v5 leakage controls")

    return pd.DataFrame(prog_rows), pd.DataFrame(iso_rows)


def run_iterative_shap_ablation(
    data_stage4: PreparedData,
    system_name: str,
    best_rf_template: RandomForestClassifier,
    max_steps: int = 20,
    max_shap_samples: int = 250,
    random_state: int = 42,
) -> pd.DataFrame:
    """Iteratively ablate top TreeSHAP features (used on System A Edge-IIoTset and System C CICIoT2023)."""
    cur_names = list(data_stage4.feature_names)
    cur_X_tr = data_stage4.X_train_raw.copy()
    cur_X_te = data_stage4.X_test_raw.copy()
    y_tr = data_stage4.y_train
    y_te = data_stage4.y_test
    g_tr = data_stage4.groups_train
    _, init_prefixes = get_shortcut_spec(system_name)

    rows: List[Dict[str, Any]] = []

    def _record(step: int, dropped_label: str, top_shap: float, X_tr_m: np.ndarray, X_te_m: np.ndarray, names_m: List[str]):
        res = fit_and_eval_with_val_threshold(
            X_tr_m, y_tr, g_tr, X_te_m, y_te,
            rf_template=best_rf_template, is_group_split=True, random_state=random_state, return_probs=True,
        )
        rows.append(
            {
                "System": system_name,
                "Step": step,
                "Dropped_Feature": dropped_label,
                "Top_Mean_Abs_SHAP": round(top_shap, 6),
                "Remaining_Features": len(names_m),
                "n_train": res["n_train"],
                "n_test": res["n_test"],
                "pi_test": res["pi_test"],
                "RF_F1_Default05": res["rf_f1_default05"],
                "f1_val_tuned": res["f1_val_tuned"],
                "f1_trivial_all_pos": res["f1_trivial_all_pos"],
                "Val_Threshold": res["val_threshold"],
                "pr_auc": res["pr_auc"],
                "raw_lift": res["raw_lift"],
                "normalized_lift": res["normalized_lift"],
                "mcc": res["mcc"],
                "RF_ROC_AUC": res["roc_auc"],
            }
        )
        return res["_clf"], res["f1_val_tuned"], res["pr_auc"]

    clf, base_f1, base_pr = _record(0, "None (Stage 4 Baseline)", 0.0, cur_X_tr, cur_X_te, cur_names)

    # For System A drop initial zero-flag shortcuts as Step 1; for System C go purely top-SHAP one-by-one!
    if system_name == "System A":
        keep_mask = [
            not any(f.lower() == p or f.lower().startswith(f"{p}_") for p in init_prefixes)
            for f in cur_names
        ]
        dropped_init = [f for f, k in zip(cur_names, keep_mask) if not k]
        if dropped_init and any(keep_mask):
            idx_keep = np.where(keep_mask)[0]
            cur_X_tr = cur_X_tr[:, idx_keep]
            cur_X_te = cur_X_te[:, idx_keep]
            cur_names = [cur_names[i] for i in idx_keep]
            clf, cur_f1, cur_pr = _record(
                1, f"Initial zero-flag shortcuts ({', '.join(dropped_init)})", 0.0, cur_X_tr, cur_X_te, cur_names
            )
        else:
            cur_f1, cur_pr = base_f1, base_pr
    else:
        cur_f1, cur_pr = base_f1, base_pr

    step = len(rows)
    while len(cur_names) > 2 and step <= max_steps:
        t_st = time.perf_counter()
        # Use a depth-bounded (<=14) TreeSHAP ranking probe so deep trees on 50k rows never hang TreeExplainer,
        # while still evaluating the exact unified best_rf_template at every ablation step.
        shap_probe = clf
        if getattr(clf, "max_depth", None) is None or int(clf.max_depth) > 14:
            shap_probe = clone(best_rf_template)
            shap_probe.set_params(max_depth=14, n_estimators=min(100, int(clf.n_estimators)))
            shap_probe.fit(cur_X_tr, y_tr)
        shap_df, _, _ = compute_shap_for_rf(
            shap_probe, cur_X_te, cur_names, max_shap_samples=max_shap_samples, random_state=random_state, y_test=y_te
        )
        top_feat = str(shap_df.iloc[0]["Feature"])
        top_val = float(shap_df.iloc[0]["Mean_Abs_SHAP"])
        drop_pos = cur_names.index(top_feat)

        keep_idx = [i for i in range(len(cur_names)) if i != drop_pos]
        cur_X_tr = cur_X_tr[:, keep_idx]
        cur_X_te = cur_X_te[:, keep_idx]
        cur_names = [cur_names[i] for i in keep_idx]

        clf, cur_f1, cur_pr = _record(step, top_feat, top_val, cur_X_tr, cur_X_te, cur_names)
        print(
            f"    [SHAP Ablation/{system_name}] Step {step}/{max_steps} dropped '{top_feat}' "
            f"(PR-AUC={cur_pr:.4f}, ValF1={cur_f1:.4f}, {time.perf_counter() - t_st:.1f}s)",
            flush=True,
        )
        step += 1

        if step >= 12 and (base_f1 - cur_f1 >= 0.25) and (base_pr - cur_pr >= 0.25):
            break

    return pd.DataFrame(rows)


def run_epsilon_sweep(
    X_df: pd.DataFrame,
    y: np.ndarray,
    system_name: str,
    best_rf_template: RandomForestClassifier,
    eps_values: Iterable[float] = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1),
    seeds: Tuple[int, ...] = (42, 101, 202, 303, 404),
) -> Tuple[pd.DataFrame, Dict[float, np.ndarray]]:
    """v5 Stratified 5-seed Euclidean distance connected-component epsilon sweep (mean +/- SD)."""
    df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(X_df)
    eps_list = sorted(float(e) for e in eps_values)
    groups_by_eps = compute_multi_epsilon_groups(df_clean, numeric_cols, categorical_cols, eps_list)

    n_exact_groups = int(len(pd.factorize(pd.util.hash_pandas_object(df_clean, index=False))[1]))

    rows: List[Dict[str, Any]] = []
    for eps in eps_list:
        groups = groups_by_eps[eps]
        n_eps_clusters = int(len(np.unique(groups)))

        pr_list, rl_list, nl_list, mcc_list, f1_list, f1t_list, pi_list, med_d_list, p05_d_list = (
            [], [], [], [], [], [], [], [], []
        )
        n_tr_list, n_te_list = [], []

        for seed in seeds:
            prep = split_with_precomputed_groups(
                df_clean=df_clean,
                numeric_cols=numeric_cols,
                categorical_cols=categorical_cols,
                y=y,
                groups=groups,
                test_size=0.30,
                n_pca=16,
                random_state=seed,
                split_mode=f"stratified_eps_{eps}",
                stratified=True,
            )
            res = fit_and_eval_with_val_threshold(
                prep.X_train_raw, prep.y_train, prep.groups_train,
                prep.X_test_raw, prep.y_test,
                rf_template=best_rf_template, is_group_split=True, random_state=seed,
            )
            d1 = _fast_1nn_distances(prep.X_train_scaled, prep.X_test_scaled)

            pr_list.append(res["pr_auc"])
            rl_list.append(res["raw_lift"])
            nl_list.append(res["normalized_lift"])
            mcc_list.append(res["mcc"])
            f1_list.append(res["f1_val_tuned"])
            f1t_list.append(res["f1_trivial_all_pos"])
            pi_list.append(res["pi_test"])
            med_d_list.append(float(np.median(d1)))
            p05_d_list.append(float(np.percentile(d1, 5)))
            n_tr_list.append(int(len(prep.y_train)))
            n_te_list.append(int(len(prep.y_test)))
            del prep, res, d1
        gc.collect()

        def _ms(vals: List[float]) -> Tuple[float, float]:
            a = np.asarray(vals, dtype=np.float64)
            return round(float(a.mean()), 4), round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4)

        pr_m, pr_s = _ms(pr_list)
        rl_m, rl_s = _ms(rl_list)
        nl_m, nl_s = _ms(nl_list)
        mcc_m, mcc_s = _ms(mcc_list)
        f1_m, f1_s = _ms(f1_list)
        f1t_m, _ = _ms(f1t_list)
        pi_m, pi_s = _ms(pi_list)

        rows.append(
            {
                "System": system_name,
                "eps": eps,
                "n_seeds": len(seeds),
                "n_exact_groups": n_exact_groups,
                "n_eps_clusters": n_eps_clusters,
                "n_train_mean": int(round(float(np.mean(n_tr_list)))),
                "n_test_mean": int(round(float(np.mean(n_te_list)))),
                "pi_test_mean": pi_m,
                "pi_test_sd": pi_s,
                "pr_auc_mean": pr_m,
                "pr_auc_sd": pr_s,
                "raw_lift_mean": rl_m,
                "raw_lift_sd": rl_s,
                "normalized_lift_mean": nl_m,
                "normalized_lift_sd": nl_s,
                "mcc_mean": mcc_m,
                "mcc_sd": mcc_s,
                "f1_val_tuned_mean": f1_m,
                "f1_val_tuned_sd": f1_s,
                "f1_trivial_all_pos_mean": f1t_m,
                "median_d_mean": round(float(np.mean(med_d_list)), 6),
                "p05_d_mean": round(float(np.mean(p05_d_list)), 6),
            }
        )

    return pd.DataFrame(rows), groups_by_eps


def plot_epsilon_sweep(df_sweep: pd.DataFrame, out_path: Path) -> None:
    """Save 300-DPI 5-seed stratified epsilon sweep plotting mean +/- SD of Normalized PR-AUC Lift & PR-AUC."""
    systems = list(dict.fromkeys(df_sweep["System"].tolist()))
    n_sys = len(systems)
    if n_sys == 0:
        return
    fig, axes = plt.subplots(1, n_sys, figsize=(5.8 * n_sys, 4.5), sharey=True)
    if n_sys == 1:
        axes = [axes]

    for ax, sys_name in zip(axes, systems):
        sub = df_sweep[df_sweep["System"] == sys_name].sort_values("eps")
        x = sub["eps"].values

        nl_m = sub["normalized_lift_mean"].values
        nl_s = sub["normalized_lift_sd"].values
        pr_m = sub["pr_auc_mean"].values
        pr_s = sub["pr_auc_sd"].values
        pi_m = sub["pi_test_mean"].values

        ax.plot(x, nl_m, marker="o", linewidth=2.3, color="#1f5a99", label="Normalized PR-AUC Lift (mean ± SD)")
        ax.fill_between(x, nl_m - nl_s, nl_m + nl_s, color="#1f5a99", alpha=0.18)

        ax.plot(x, pr_m, marker="s", linewidth=2.1, color="#c05621", label="PR-AUC (mean ± SD)")
        ax.fill_between(x, pr_m - pr_s, pr_m + pr_s, color="#c05621", alpha=0.16)

        ax.plot(x, pi_m, linestyle="--", linewidth=1.4, color="#64748b", label="Test Prevalence $\\pi$ (Chance)")
        ax.axhline(0.0, linestyle=":", linewidth=1.1, color="#94a3b8")

        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in x], fontsize=8.5)
        ax.set_ylim(-0.08, 1.06)
        title_lbl = "System B: CIC MitM (Smart-Home IoT LAN)" if sys_name == "System B" else sys_name
        ax.set_title(title_lbl, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Clustering Radius $\\epsilon$ (Standardized Euclidean)", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score (5-Seed Stratified Mean ± SD)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cross_dataset_audit(
    df_audit_all: pd.DataFrame,
    stateful_all: Dict[str, Any],
    out_path: Path,
) -> None:
    """Save 300-DPI 2-panel v5 headline figure: Normalized PR-AUC Lift across S1-S5 & Causal Stateful Recovery."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Panel A: Normalized PR-AUC Lift across Stages 1-5 (fixed n_train, stratified group splits)
    ax0 = axes[0]
    stage_order = [
        ("Stage 1", "S1\nNaive"),
        ("Stage 2", "S2\nStripped"),
        ("Stage 3b", "S3b\nExact(FixN)"),
        ("Stage 4", "S4\neps=0.01"),
        ("Stage 5", "S5\nAblated"),
    ]
    palette = {
        "System A": ("#1f5a99", "o", "System A (Edge-IIoTset)"),
        "System B": ("#c05621", "s", "System B (Smart-Home IoT)"),
        "System C": ("#6b46c1", "^", "System C (CICIoT2023)"),
        "System D": ("#059669", "D", "System D (ToN-IoT)"),
        "System E": ("#b91c1c", "P", "System E (7-Sess Lab)"),
    }
    systems_present = list(dict.fromkeys(df_audit_all["System"].tolist()))
    for sys_name in systems_present:
        sub = df_audit_all[df_audit_all["System"] == sys_name]
        xs, ys = [], []
        for idx, (prefix, _) in enumerate(stage_order):
            match = sub[sub["Stage"].str.startswith(prefix)]
            if len(match) == 0 and prefix == "Stage 3b":
                match = sub[sub["Stage"].str.startswith("Stage 3:")]
            if len(match) > 0:
                xs.append(idx)
                ys.append(float(match.iloc[0]["normalized_lift"]))
        col, mk, lbl = palette.get(sys_name, ("#334155", "o", sys_name))
        ax0.plot(xs, ys, marker=mk, linewidth=2.2, markersize=6.0, color=col, label=lbl)

    ax0.axhline(0.0, linestyle="--", linewidth=1.2, color="#64748b", label="Chance (Norm. Lift = 0)")
    ax0.set_xticks(range(len(stage_order)))
    ax0.set_xticklabels([lbl for _, lbl in stage_order], fontsize=8.8)
    ax0.set_ylim(-0.10, 1.08)
    ax0.set_ylabel("Normalized PR-AUC Lift  $(AP - \\pi)/(1 - \\pi)$", fontsize=9.8)
    ax0.set_title("A. Stateless Normalized Lift Across Fixed-$N$ Stratified Audit", fontsize=10.3, fontweight="bold")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(frameon=True, fontsize=8.2, loc="best")

    # Panel B: Stage 4 Causal Streaming Stateful Recovery vs. Real Learned Binding-Table Arpwatch
    ax1 = axes[1]
    sys_labels = []
    v_stateless, v_stateful, v_combined, v_rule = [], [], [], []
    for sys_name in systems_present:
        entry = stateful_all.get(sys_name)
        if not entry:
            continue
        blk = entry.get("stage4_eps_0_01", {})
        sl = blk.get("stateless_only", {})
        sf = blk.get("stateful_only", {})
        cb = blk.get("stateless_plus_stateful", {})
        rl = blk.get("primary_rule_baseline", blk.get("real_arpwatch_baseline", {}))
        if sl.get("normalized_lift") is None:
            continue
        sys_labels.append(sys_name)
        v_stateless.append(float(sl["normalized_lift"]))
        v_stateful.append(float(sf["normalized_lift"]) if isinstance(sf, dict) and sf.get("normalized_lift") is not None else np.nan)
        v_combined.append(float(cb["normalized_lift"]) if isinstance(cb, dict) and cb.get("normalized_lift") is not None else np.nan)
        v_rule.append(float(rl["normalized_lift"]) if isinstance(rl, dict) and rl.get("normalized_lift") is not None else np.nan)

    if sys_labels:
        x = np.arange(len(sys_labels))
        w = 0.19
        ax1.bar(x - 1.5 * w, v_stateless, width=w, color="#94a3b8", label="Stateless-Only RF")
        ax1.bar(x - 0.5 * w, np.nan_to_num(v_stateful, nan=0.0), width=w, color="#3b82f6", label="Stateful-Only RF")
        ax1.bar(x + 0.5 * w, np.nan_to_num(v_combined, nan=0.0), width=w, color="#059669", label="Combined RF")
        ax1.bar(x + 1.5 * w, np.nan_to_num(v_rule, nan=0.0), width=w, color="#d97706", label="Rule Baseline (Arpwatch/Fanout)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(sys_labels, fontsize=9.5)
        ax1.set_ylim(-0.10, 1.08)
        ax1.axhline(0.0, linestyle="--", linewidth=1.2, color="#64748b")
        ax1.set_ylabel("Stage 4 Normalized PR-AUC Lift", fontsize=9.8)
        ax1.set_title("B. Stage 4 Recovery: Causal Stateful RF vs. Ablated Rule Baseline", fontsize=10.3, fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(frameon=True, fontsize=8.3, loc="best")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_time_split_reconciliation(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    data_stage4: PreparedData,
    best_rf_template: RandomForestClassifier,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute median_d, % test flows within d<=0.01, and v5 metrics for System B chronological 70/30 split."""
    timestamps = meta.get("timestamps")
    if timestamps is None:
        return {"error": "No timestamp column available for time-ordered split"}

    prep_time = time_ordered_split_and_transform(
        X_df, y, timestamps=timestamps, test_size=0.30, n_pca=16, random_state=random_state
    )
    res_time = fit_and_eval_with_val_threshold(
        prep_time.X_train_raw, prep_time.y_train, prep_time.groups_train,
        prep_time.X_test_raw, prep_time.y_test,
        rf_template=best_rf_template, is_group_split=False, random_state=random_state,
    )
    d_time = _fast_1nn_distances(prep_time.X_train_scaled, prep_time.X_test_scaled)

    res_s4 = fit_and_eval_with_val_threshold(
        data_stage4.X_train_raw, data_stage4.y_train, data_stage4.groups_train,
        data_stage4.X_test_raw, data_stage4.y_test,
        rf_template=best_rf_template, is_group_split=True, random_state=random_state,
    )
    d_s4 = _fast_1nn_distances(data_stage4.X_train_scaled, data_stage4.X_test_scaled)

    return {
        "system": meta["system"],
        "timestamp_col_used_for_split_only": meta.get("timestamp_col"),
        "time_ordered_70_30_split": {
            "median_d": round(float(np.median(d_time)), 6),
            "p05_d": round(float(np.percentile(d_time, 5)), 6),
            "min_d": round(float(np.min(d_time)), 6),
            "p95_d": round(float(np.percentile(d_time, 95)), 6),
            "pct_test_within_0_01": round(float((d_time <= 0.01).mean() * 100.0), 3),
            "frac_test_within_0_01": round(float((d_time <= 0.01).mean()), 6),
            "pct_test_exact_duplicates": round(float((d_time <= 1e-6).mean() * 100.0), 3),
            **res_time,
        },
        "stage4_eps_0_01_comparison": {
            "median_d": round(float(np.median(d_s4)), 6),
            "p05_d": round(float(np.percentile(d_s4, 5)), 6),
            "pct_test_within_0_01": round(float((d_s4 <= 0.01).mean() * 100.0), 3),
            **res_s4,
        },
    }


def run_multiseed_and_temporal_splits(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    best_rf_template: RandomForestClassifier,
    seeds: Tuple[int, ...] = (42, 101, 202, 303, 404),
) -> Dict[str, Any]:
    """Run 5 Stratified GroupSplit seeds and (on System B) chronological 70/30 split with v5 metrics."""
    per_seed = []
    f1s, pr_aucs, norm_lifts, mccs = [], [], [], []

    for seed in seeds:
        prep = group_aware_split_and_transform(
            X_df, y, test_size=0.30, n_pca=16, random_state=seed, dedup_mode="exact", stratified=True
        )
        res = fit_and_eval_with_val_threshold(
            prep.X_train_raw, prep.y_train, prep.groups_train,
            prep.X_test_raw, prep.y_test,
            rf_template=best_rf_template, is_group_split=True, random_state=seed,
        )
        f1s.append(res["f1_val_tuned"])
        pr_aucs.append(res["pr_auc"])
        norm_lifts.append(res["normalized_lift"])
        mccs.append(res["mcc"])
        per_seed.append(
            {
                "seed": int(seed),
                "n_train": res["n_train"],
                "n_test": res["n_test"],
                "pi_train": res["pi_train"],
                "pi_test": res["pi_test"],
                "f1_val_tuned": res["f1_val_tuned"],
                "f1_trivial_all_pos": res["f1_trivial_all_pos"],
                "pr_auc": res["pr_auc"],
                "raw_lift": res["raw_lift"],
                "normalized_lift": res["normalized_lift"],
                "mcc": res["mcc"],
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
            lo, hi = max(-1.0, float(lo)), min(1.0, float(hi))
        return {"mean": round(mean, 4), "std": round(std, 4), "ci_95": [round(lo, 4), round(hi, 4)]}

    result: Dict[str, Any] = {
        "seeds": list(seeds),
        "per_seed": per_seed,
        "f1_val_tuned_summary": _mean_ci(f1s),
        "pr_auc_summary": _mean_ci(pr_aucs),
        "normalized_lift_summary": _mean_ci(norm_lifts),
        "mcc_summary": _mean_ci(mccs),
    }

    timestamps = meta.get("timestamps")
    if timestamps is not None and meta["system"] == "System B":
        prep_time = time_ordered_split_and_transform(
            X_df, y, timestamps=timestamps, test_size=0.30, n_pca=16, random_state=42
        )
        res_t = fit_and_eval_with_val_threshold(
            prep_time.X_train_raw, prep_time.y_train, prep_time.groups_train,
            prep_time.X_test_raw, prep_time.y_test,
            rf_template=best_rf_template, is_group_split=False, random_state=42,
        )
        result["time_ordered_70_30_split"] = {
            "timestamp_col_used_for_split_only": meta.get("timestamp_col"),
            **res_t,
        }

    return result


def run_baselines_and_ablation(
    data: PreparedData,
    best_rf: RandomForestClassifier,
    system_name: str,
    random_state: int = 42,
    fast_mode: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run null baselines, fast supervised baselines (Nystroem+LinearSVC), and ablations with v5 metrics."""
    rows: List[Dict[str, Any]] = []

    train_mitm = int((data.y_train == 1).sum())
    train_benign = int((data.y_train == 0).sum())
    test_mitm = int((data.y_test == 1).sum())
    test_benign = int((data.y_test == 0).sum())
    pi_train = round(float(data.y_train.mean()), 4)
    pi_test = round(float(data.y_test.mean()), 4)
    maj_label = "MitM (1)" if train_mitm > train_benign else "Normal (0)"

    def _base_meta() -> Dict[str, Any]:
        return {
            "n_train": int(len(data.y_train)),
            "n_test": int(len(data.y_test)),
            "pi_train": pi_train,
            "pi_test": pi_test,
            "Train_Class_Counts": f"MitM={train_mitm}, Benign={train_benign}",
            "Test_Class_Counts": f"MitM={test_mitm}, Benign={test_benign}",
        }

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
            "P@1": np.nan, "P@3": np.nan, "MRR": np.nan,
            "Inf_ms_per_sample": round(rf_inf_ms, 4),
            **_base_meta(),
            "Notes": "Unified GroupKFold-tuned RF (matches Stage 3 audit identically)",
        }
    )

    # 2. Proposed Dual-Branch: PCA(16) + k-NN (k=3) — reuse exact FAISS indices directly
    ret_pca, _, _, idx_pca = evaluate_retrieval(
        data.X_train_pca, data.y_train, data.X_test_pca, data.y_test, k_list=(1, 3)
    )
    knn_pca_probs = data.y_train[idx_pca[:, :3]].mean(axis=1)
    knn_pca_preds = (knn_pca_probs >= 0.5).astype(int)
    rows.append(
        {
            "System": system_name,
            "Category": "Proposed",
            "Method": "Dual-Branch PCA(16) + k-NN (k=3) [Ours]",
            **_score_predictions(data.y_test, knn_pca_preds, knn_pca_probs),
            "P@1": ret_pca["Precision@1"], "P@3": ret_pca["Precision@3"], "MRR": ret_pca["MRR"],
            "Inf_ms_per_sample": np.nan,
            **_base_meta(),
            "Notes": f"MitM_P@1={ret_pca['MitM_Precision@1']:.4f}",
        }
    )

    # 3. Ablation: Coupled PCA + RF
    rf_pca = clone(best_rf).fit(data.X_train_pca, data.y_train)
    rows.append(
        {
            "System": system_name,
            "Category": "Ablation",
            "Method": "Coupled PCA(16) + RF (No Decoupling)",
            **_score_predictions(
                data.y_test, rf_pca.predict(data.X_test_pca), rf_pca.predict_proba(data.X_test_pca)[:, 1]
            ),
            "P@1": np.nan, "P@3": np.nan, "MRR": np.nan,
            "Inf_ms_per_sample": np.nan,
            **_base_meta(),
            "Notes": "",
        }
    )

    # 4. Ablation: Raw Scaled Euclidean k-NN — reuse exact FAISS indices directly
    ret_raw, _, _, idx_raw = evaluate_retrieval(
        data.X_train_scaled, data.y_train, data.X_test_scaled, data.y_test, k_list=(1, 3)
    )
    knn_raw_probs = data.y_train[idx_raw[:, :3]].mean(axis=1)
    knn_raw_preds = (knn_raw_probs >= 0.5).astype(int)
    rows.append(
        {
            "System": system_name,
            "Category": "Ablation",
            "Method": "Raw Scaled Euclidean k-NN (No PCA)",
            **_score_predictions(data.y_test, knn_raw_preds, knn_raw_probs),
            "P@1": ret_raw["Precision@1"], "P@3": ret_raw["Precision@3"], "MRR": ret_raw["MRR"],
            "Inf_ms_per_sample": np.nan,
            **_base_meta(),
            "Notes": f"MitM_P@1={ret_raw['MitM_Precision@1']:.4f}",
        }
    )

    # 5. Ablation: Autoencoder(16) + k-NN — reuse exact FAISS indices directly
    ae = SklearnAutoencoder(latent_dim=min(16, data.X_train_scaled.shape[1]), random_state=random_state)
    X_tr_ae = ae.fit_transform(data.X_train_scaled)
    X_te_ae = ae.transform(data.X_test_scaled)
    ret_ae, _, _, idx_ae = evaluate_retrieval(X_tr_ae, data.y_train, X_te_ae, data.y_test, k_list=(1, 3))
    knn_ae_probs = data.y_train[idx_ae[:, :3]].mean(axis=1)
    knn_ae_preds = (knn_ae_probs >= 0.5).astype(int)
    rows.append(
        {
            "System": system_name,
            "Category": "Ablation",
            "Method": "Autoencoder(16) + k-NN (k=3)",
            **_score_predictions(data.y_test, knn_ae_preds, knn_ae_probs),
            "P@1": ret_ae["Precision@1"], "P@3": ret_ae["Precision@3"], "MRR": ret_ae["MRR"],
            "Inf_ms_per_sample": np.nan,
            **_base_meta(),
            "Notes": f"MitM_P@1={ret_ae['MitM_Precision@1']:.4f}",
        }
    )

    # 6. Null Baselines: Majority Class & Depth-1 Decision Stump
    dummy = DummyClassifier(strategy="most_frequent").fit(data.X_train_raw, data.y_train)
    rows.append(
        {
            "System": system_name,
            "Category": "Null Baseline",
            "Method": "Majority Class (Dummy)",
            **_score_predictions(
                data.y_test, dummy.predict(data.X_test_raw), dummy.predict_proba(data.X_test_raw)[:, 1]
            ),
            "P@1": np.nan, "P@3": np.nan, "MRR": np.nan,
            "Inf_ms_per_sample": np.nan,
            **_base_meta(),
            "Notes": f"Predicts {maj_label} (train MitM={train_mitm} vs Benign={train_benign})",
        }
    )

    stump = DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=random_state).fit(
        data.X_train_raw, data.y_train
    )
    split_feat_idx = int(stump.tree_.feature[0])
    split_thresh = float(stump.tree_.threshold[0])
    split_feat_name = data.feature_names[split_feat_idx] if 0 <= split_feat_idx < len(data.feature_names) else "none"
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
            **_score_predictions(
                data.y_test, stump.predict(data.X_test_raw), stump.predict_proba(data.X_test_raw)[:, 1]
            ),
            "P@1": np.nan, "P@3": np.nan, "MRR": np.nan,
            "Inf_ms_per_sample": np.nan,
            **_base_meta(),
            "Notes": f"Split: {stump_info['rule']}",
        }
    )

    # 7. Fast Supervised Baselines
    n_nys = min(200 if fast_mode else 300, data.X_train_scaled.shape[0])
    gb_clf = HistGradientBoostingClassifier(random_state=random_state)
    mlp_clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=150 if fast_mode else 200,
        early_stopping=True,
        n_iter_no_change=5,
        random_state=random_state,
    )
    baselines = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        "SVM (Nystroem-RBF + LinearSVC)": make_pipeline(
            Nystroem(kernel="rbf", n_components=n_nys, random_state=random_state),
            LinearSVC(class_weight="balanced", dual="auto", max_iter=2000, random_state=random_state),
        ),
        "Gradient Boosting": gb_clf,
        "MLP (Neural Net)": mlp_clf,
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=random_state),
        "Naive Bayes": GaussianNB(),
    }

    for name, clf in baselines.items():
        clf.fit(data.X_train_scaled, data.y_train)
        preds = clf.predict(data.X_test_scaled)
        scores = _get_continuous_scores(clf, data.X_test_scaled)
        rows.append(
            {
                "System": system_name,
                "Category": "Baseline",
                "Method": name,
                **_score_predictions(data.y_test, preds, scores),
                "P@1": np.nan, "P@3": np.nan, "MRR": np.nan,
                "Inf_ms_per_sample": np.nan,
                **_base_meta(),
                "Notes": "",
            }
        )

    return pd.DataFrame(rows), stump_info


def _build_cluster_pr_bins(
    scores: np.ndarray,
    y_true: np.ndarray,
    inv_clusters: np.ndarray,
    n_clusters: int,
    max_bins: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute (n_clusters, K) positive & negative counts ordered descending for vectorized AP."""
    uniq = np.unique(scores)
    if len(uniq) <= max_bins:
        idx_asc = np.searchsorted(uniq, scores)
        bin_ids = (len(uniq) - 1) - idx_asc
        k_bins = len(uniq)
    else:
        qs = np.linspace(0.0, 100.0, max_bins + 1)
        thresholds = np.unique(np.percentile(scores, qs))
        bin_asc = np.clip(np.searchsorted(thresholds[1:], scores, side="right"), 0, len(thresholds) - 2)
        k_bins = len(thresholds) - 1
        bin_ids = (k_bins - 1) - bin_asc

    pos_mat = np.zeros((n_clusters, k_bins), dtype=np.float32)
    neg_mat = np.zeros((n_clusters, k_bins), dtype=np.float32)
    y_pos = (y_true == 1)
    np.add.at(pos_mat, (inv_clusters[y_pos], bin_ids[y_pos]), 1.0)
    np.add.at(neg_mat, (inv_clusters[~y_pos], bin_ids[~y_pos]), 1.0)
    return pos_mat, neg_mat


def run_stage4_5seed_cluster_bootstrap_v5(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    eps_groups: np.ndarray,
    best_rf_template: RandomForestClassifier,
    seeds: Tuple[int, ...] = (42, 101, 202, 303, 404),
    n_bootstrap: int = 5000,
    precomputed_sf_full: Optional[Tuple[pd.DataFrame, Dict[str, Any]]] = None,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """v5 5-seed strict Stage 4 Stratified Cluster Bootstrap (B=5000) using CAUSAL streaming features & Real Arpwatch.

    Compares Combined RF, Stateful-Only RF, Stateless-Only RF, Real Arpwatch, and all ML baselines
    on PR-AUC, Normalized Lift, MCC, and Val-Tuned F1 with 95% CIs and Holm-Bonferroni p-values.
    """
    sys_name = meta["system"]
    raw_df = meta.get("raw_unstripped_df")
    timestamps = meta.get("timestamps")
    session_ids = meta.get("session_ids")
    df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(X_df)

    # Precompute CAUSAL streaming stateful features ONCE on the full time-ordered stream BEFORE splitting!
    sf_full_df: Optional[pd.DataFrame] = None
    sf_info: Dict[str, Any] = {}
    has_stateful = False
    if precomputed_sf_full is not None:
        sf_full_df, sf_info = precomputed_sf_full
        has_stateful = len(sf_info.get("features", [])) > 0
    elif raw_df is not None:
        sf_full_df, sf_info = compute_causal_stateful_features_stream(
            raw_df, timestamps, window_sec=60.0, session_ids=session_ids
        )
        has_stateful = len(sf_info.get("features", [])) > 0

    has_mac_ip = bool(sf_info.get("has_mac_ip", False))
    has_ip = bool(sf_info.get("has_ip", False))
    rule_models: List[str] = []
    if has_stateful:
        if has_mac_ip and sys_name in ("System B", "System E"):
            rule_models = ["Arpwatch_BindingOnly", "Arpwatch_Full"]
        elif sys_name == "System D" and has_ip:
            rule_models = ["Host_Fanout_Rule"]
        # System A has no MAC -> NA_No_MAC (no MAC-based Arpwatch rule included)

    best_model_name = "Combined RF" if has_stateful else "Stateless-Only RF"
    competitor_names = [
        "Coupled PCA(16) + RF",
        "Decision Tree",
        "Gradient Boosting",
        "MLP (Neural Net)",
        "Nystroem+LinearSVC",
        "Logistic Regression",
        "Depth-1 Decision Stump",
    ]
    if has_stateful:
        all_models = ["Combined RF", "Stateful-Only RF", "Stateless-Only RF"] + rule_models + competitor_names
    else:
        all_models = ["Stateless-Only RF"] + competitor_names

    seed_records: List[Dict[str, Any]] = []
    per_seed_summary: List[Dict[str, Any]] = []

    for seed in seeds:
        t_s0 = time.perf_counter()
        prep = split_with_precomputed_groups(
            df_clean=df_clean,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            y=y,
            groups=eps_groups,
            test_size=0.30,
            n_pca=16,
            random_state=seed,
            split_mode="stage4_stratified_eps_0.01",
            stratified=True,
        )

        val_tr, val_va = _internal_val_split(
            prep.X_train_raw, prep.y_train, prep.groups_train, is_group_split=True, random_state=seed
        )
        y_val = prep.y_train[val_va]

        def _fit_val_tuned(est: Any, X_tr_m: np.ndarray, X_te_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            m_val = clone(est)
            m_val.fit(X_tr_m[val_tr], prep.y_train[val_tr])
            vs = _get_continuous_scores(m_val, X_tr_m[val_va])
            def_thr = 0.50 if hasattr(m_val, "predict_proba") else 0.0
            thr = _best_f1_threshold(vs, y_val, default_thr=def_thr)

            m_full = clone(est)
            m_full.fit(X_tr_m, prep.y_train)
            ts_scores = _get_continuous_scores(m_full, X_te_m)
            preds_vt = (ts_scores >= thr).astype(int)
            return preds_vt, ts_scores

        model_preds_vt: Dict[str, np.ndarray] = {}
        model_scores: Dict[str, np.ndarray] = {}

        rf_base = clone(best_rf_template)
        rf_base.set_params(random_state=seed)

        p_sl, s_sl = _fit_val_tuned(rf_base, prep.X_train_raw, prep.X_test_raw)
        model_preds_vt["Stateless-Only RF"] = p_sl
        model_scores["Stateless-Only RF"] = s_sl

        if has_stateful and sf_full_df is not None and raw_df is not None:
            sf_tr_df = sf_full_df.iloc[prep.train_idx].reset_index(drop=True)
            sf_te_df = sf_full_df.iloc[prep.test_idx].reset_index(drop=True)
            X_sf_tr = sf_tr_df.values.astype(np.float32)
            X_sf_te = sf_te_df.values.astype(np.float32)
            X_cb_tr = np.hstack([prep.X_train_raw, X_sf_tr])
            X_cb_te = np.hstack([prep.X_test_raw, X_sf_te])

            p_sf, s_sf = _fit_val_tuned(rf_base, X_sf_tr, X_sf_te)
            model_preds_vt["Stateful-Only RF"] = p_sf
            model_scores["Stateful-Only RF"] = s_sf

            p_cb, s_cb = _fit_val_tuned(rf_base, X_cb_tr, X_cb_te)
            model_preds_vt["Combined RF"] = p_cb
            model_scores["Combined RF"] = s_cb

            # Honest system-appropriate rule baseline(s) — bindings from train, threshold from val
            if rule_models:
                raw_tr_sub = raw_df.iloc[prep.train_idx].reset_index(drop=True)
                raw_te_sub = raw_df.iloc[prep.test_idx].reset_index(drop=True)
                for rname in rule_models:
                    var_k = (
                        "binding_only" if rname == "Arpwatch_BindingOnly"
                        else "host_fanout" if rname == "Host_Fanout_Rule"
                        else "full"
                    )
                    arp = RealArpwatchBaseline(window_sec=60.0, variant=var_k)
                    arp.fit_bindings(raw_tr_sub.iloc[val_tr], prep.y_train[val_tr], sf_tr_df.iloc[val_tr])
                    arp.tune_threshold(raw_tr_sub.iloc[val_va], sf_tr_df.iloc[val_va], y_val)
                    arp.fit_bindings(raw_tr_sub, prep.y_train, sf_tr_df)
                    _, s_arp, p_arp = arp.evaluate(raw_te_sub, sf_te_df, prep.y_test)
                    model_preds_vt[rname] = p_arp
                    model_scores[rname] = s_arp

        n_nys = min(200 if fast_mode else 300, prep.X_train_scaled.shape[0])
        gb_est = HistGradientBoostingClassifier(random_state=seed)
        mlp_est = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=150 if fast_mode else 200,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=seed,
        )
        comp_specs = [
            ("Coupled PCA(16) + RF", rf_base, prep.X_train_pca, prep.X_test_pca),
            ("Decision Tree", DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=seed), prep.X_train_scaled, prep.X_test_scaled),
            ("Gradient Boosting", gb_est, prep.X_train_scaled, prep.X_test_scaled),
            ("MLP (Neural Net)", mlp_est, prep.X_train_scaled, prep.X_test_scaled),
            (
                "Nystroem+LinearSVC",
                make_pipeline(
                    Nystroem(kernel="rbf", n_components=n_nys, random_state=seed),
                    LinearSVC(class_weight="balanced", dual="auto", max_iter=2000, random_state=seed),
                ),
                prep.X_train_scaled,
                prep.X_test_scaled,
            ),
            ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed), prep.X_train_scaled, prep.X_test_scaled),
            ("Depth-1 Decision Stump", DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=seed), prep.X_train_raw, prep.X_test_raw),
        ]
        for cname, est, X_tr_c, X_te_c in comp_specs:
            pc, sc = _fit_val_tuned(est, X_tr_c, X_te_c)
            model_preds_vt[cname] = pc
            model_scores[cname] = sc

        _, inv = np.unique(prep.groups_test, return_inverse=True)
        n_clusters = int(inv.max()) + 1
        y_pos = (prep.y_test == 1).astype(np.int64)
        pi_te = float(prep.y_test.mean())

        f1_stats: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        pr_bins: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        obs_f1, obs_pr, obs_nl, obs_mcc = {}, {}, {}, {}

        for mname in all_models:
            p_arr = model_preds_vt[mname]
            s_arr = model_scores[mname]
            p_pos = (p_arr == 1).astype(np.int64)
            tp = np.bincount(inv, weights=(p_pos & y_pos), minlength=n_clusters).astype(np.float64)
            fp = np.bincount(inv, weights=(p_pos & (1 - y_pos)), minlength=n_clusters).astype(np.float64)
            fn = np.bincount(inv, weights=((1 - p_pos) & y_pos), minlength=n_clusters).astype(np.float64)
            tn = np.bincount(inv, weights=((1 - p_pos) & (1 - y_pos)), minlength=n_clusters).astype(np.float64)
            f1_stats[mname] = (tp, fp, fn, tn)
            pr_bins[mname] = _build_cluster_pr_bins(s_arr, prep.y_test, inv, n_clusters, max_bins=256)

            pr_v = float(average_precision_score(prep.y_test, s_arr)) if len(np.unique(prep.y_test)) == 2 else float("nan")
            obs_pr[mname] = pr_v
            obs_nl[mname] = (pr_v - pi_te) / max(1.0 - pi_te, 1e-12) if np.isfinite(pr_v) else float("nan")
            obs_f1[mname] = float(f1_score(prep.y_test, p_arr, zero_division=0))
            obs_mcc[mname] = float(matthews_corrcoef(prep.y_test, p_arr)) if len(np.unique(prep.y_test)) == 2 else 0.0

        seed_records.append(
            {
                "seed": int(seed),
                "n_clusters": n_clusters,
                "f1_stats": f1_stats,
                "pr_bins": pr_bins,
                "obs_f1": obs_f1,
                "obs_pr": obs_pr,
                "obs_nl": obs_nl,
                "obs_mcc": obs_mcc,
            }
        )
        per_seed_summary.append(
            {
                "seed": int(seed),
                "n_train": int(len(prep.y_train)),
                "n_test": int(len(prep.y_test)),
                "pi_train": round(float(prep.y_train.mean()), 4),
                "pi_test": round(pi_te, 4),
                "n_test_eps_clusters": n_clusters,
                "f1_trivial_all_pos": round(2.0 * pi_te / (1.0 + pi_te), 4) if pi_te > 0 else 0.0,
                "val_tuned_f1": {k: round(v, 4) for k, v in obs_f1.items()},
                "pr_auc": {k: round(v, 4) for k, v in obs_pr.items()},
                "normalized_lift": {k: round(v, 4) for k, v in obs_nl.items()},
                "mcc": {k: round(v, 4) for k, v in obs_mcc.items()},
            }
        )
        print(
            f"    [Bootstrap v5/{sys_name}] Seed {seed} done in {time.perf_counter() - t_s0:.1f}s "
            f"({best_model_name}: PR-AUC={obs_pr[best_model_name]:.4f}, NormLift={obs_nl[best_model_name]:.4f}, "
            f"MCC={obs_mcc[best_model_name]:.4f})",
            flush=True,
        )
        del prep, model_preds_vt, model_scores
        gc.collect()

    pairs: List[Tuple[str, str]] = []
    if has_stateful:
        pairs.extend(
            [
                ("Combined RF", "Stateless-Only RF"),
                ("Stateful-Only RF", "Stateless-Only RF"),
                ("Combined RF", "Stateful-Only RF"),
            ]
        )
        for rname in rule_models:
            pairs.extend(
                [
                    ("Combined RF", rname),
                    ("Stateful-Only RF", rname),
                    ("Stateless-Only RF", rname),
                ]
            )
    for cname in competitor_names:
        pairs.append((best_model_name, cname))
    holm_family_members = [f"{a}__vs__{b}" for a, b in pairs]

    t_b0 = time.perf_counter()
    rng = np.random.default_rng(42)
    chunk = 500
    f1_deltas_boot = {pair: np.empty(n_bootstrap, dtype=np.float64) for pair in pairs}
    pr_deltas_boot = {pair: np.empty(n_bootstrap, dtype=np.float64) for pair in pairs}
    mcc_deltas_boot = {pair: np.empty(n_bootstrap, dtype=np.float64) for pair in pairs}

    for start in range(0, n_bootstrap, chunk):
        end = min(start + chunk, n_bootstrap)
        m = end - start
        acc_f1 = {pair: np.zeros(m, dtype=np.float64) for pair in pairs}
        acc_pr = {pair: np.zeros(m, dtype=np.float64) for pair in pairs}
        acc_mcc = {pair: np.zeros(m, dtype=np.float64) for pair in pairs}

        for rec in seed_records:
            G = rec["n_clusters"]
            probs_g = np.full(G, 1.0 / G, dtype=np.float64)
            counts = rng.multinomial(G, probs_g, size=m).astype(np.float64)
            counts_f32 = counts.astype(np.float32)

            f1_m, pr_m, mcc_m = {}, {}, {}
            for mname in all_models:
                tp_v, fp_v, fn_v, tn_v = rec["f1_stats"][mname]
                TP, FP, FN, TN = counts @ tp_v, counts @ fp_v, counts @ fn_v, counts @ tn_v
                den_f1 = 2.0 * TP + FP + FN
                f1_m[mname] = np.divide(2.0 * TP, den_f1, out=np.zeros_like(den_f1), where=den_f1 > 0)

                den_mcc = np.sqrt(np.maximum((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN), 0.0))
                mcc_m[mname] = np.divide(
                    TP * TN - FP * FN, den_mcc, out=np.zeros_like(den_mcc), where=den_mcc > 0
                )

                pos_mat, neg_mat = rec["pr_bins"][mname]
                tp_b = (counts_f32 @ pos_mat).astype(np.float64)
                fp_b = (counts_f32 @ neg_mat).astype(np.float64)
                cum_tp = np.cumsum(tp_b, axis=1)
                cum_fp = np.cumsum(fp_b, axis=1)
                tot_p = cum_tp[:, -1:]
                prec = cum_tp / np.maximum(cum_tp + cum_fp, 1.0)
                rec_curve = cum_tp / np.maximum(tot_p, 1.0)
                pr_m[mname] = np.sum(prec * np.diff(rec_curve, axis=1, prepend=0.0), axis=1)

            for pair in pairs:
                a_name, b_name = pair
                acc_f1[pair] += (f1_m[a_name] - f1_m[b_name])
                acc_pr[pair] += (pr_m[a_name] - pr_m[b_name])
                acc_mcc[pair] += (mcc_m[a_name] - mcc_m[b_name])

        for pair in pairs:
            f1_deltas_boot[pair][start:end] = acc_f1[pair] / len(seed_records)
            pr_deltas_boot[pair][start:end] = acc_pr[pair] / len(seed_records)
            mcc_deltas_boot[pair][start:end] = acc_mcc[pair] / len(seed_records)

    print(
        f"    [Bootstrap v5/{sys_name}] Vectorized B={n_bootstrap} PR-AUC + MCC + Val-F1 bootstrap finished in "
        f"{time.perf_counter() - t_b0:.2f}s.",
        flush=True,
    )

    p_floor = 1.0 / (n_bootstrap + 1.0)

    def _summarize_metric(metric_key: str, boot_dict: Dict[Tuple[str, str], np.ndarray]) -> Dict[str, Any]:
        out_comp: Dict[str, Any] = {}
        raw_pvals: List[float] = []
        keys_ord: List[str] = []

        for pair in pairs:
            a_name, b_name = pair
            key = f"{a_name}__vs__{b_name}"
            keys_ord.append(key)

            seed_vals_a = np.array([r[metric_key][a_name] for r in seed_records], dtype=np.float64)
            seed_vals_b = np.array([r[metric_key][b_name] for r in seed_records], dtype=np.float64)
            seed_deltas = seed_vals_a - seed_vals_b
            obs_mean_a = float(seed_vals_a.mean())
            obs_mean_b = float(seed_vals_b.mean())
            obs_delta = float(seed_deltas.mean())
            sd_delta = float(seed_deltas.std(ddof=1)) if len(seed_deltas) > 1 else 0.0
            cohens_d = float(obs_delta / sd_delta) if sd_delta > 1e-12 else (float("inf") if abs(obs_delta) > 1e-12 else 0.0)

            d_boot = boot_dict[pair]
            ci_lo = float(np.percentile(d_boot, 2.5))
            ci_hi = float(np.percentile(d_boot, 97.5))
            n_le_0 = int(np.sum(d_boot <= 0.0))
            n_ge_0 = int(np.sum(d_boot >= 0.0))
            p_raw = min(1.0, (2.0 * min(n_le_0, n_ge_0) + 1.0) / (n_bootstrap + 1.0))
            at_floor = bool(min(n_le_0, n_ge_0) == 0)
            raw_pvals.append(p_raw)

            out_comp[key] = {
                "model_a": a_name,
                "model_b": b_name,
                "mean_a": round(obs_mean_a, 4),
                "mean_b": round(obs_mean_b, 4),
                "mean_delta": round(obs_delta, 4),
                "delta_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
                "effect_size_cohens_d": round(cohens_d, 4) if np.isfinite(cohens_d) else "inf",
                "p_raw": round(float(p_raw), 6),
                "p_raw_at_resolution_floor": at_floor,
                "p_raw_reporting": (
                    f"p < {p_floor:.4g} (0/{n_bootstrap} sign flips; resolution floor)"
                    if at_floor
                    else f"p = {p_raw:.6f}"
                ),
            }

        reject, p_holm, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")
        for key, adj_p, is_sig in zip(keys_ord, p_holm, reject):
            out_comp[key]["p_holm"] = round(float(adj_p), 6)
            out_comp[key]["significant_holm_0.05"] = bool(is_sig)
            if out_comp[key]["p_raw_at_resolution_floor"]:
                out_comp[key]["p_holm_floor_note"] = (
                    f"Resolution floor p_raw < {p_floor:.4g} (B={n_bootstrap}); Holm upper bound p_holm <= {float(adj_p):.6f}"
                )
        return out_comp

    return {
        "system": sys_name,
        "run_mode": "fast" if fast_mode else "full_deep",
        "clustering_feature_set": "stateless_standardized_features",
        "split_stage": "Stage 4: Stratified True-Distance eps=0.01 connected-component clusters",
        "best_model_label": best_model_name,
        "stateful_features_included": has_stateful,
        "stateful_mode": "causal_full_stream_pre_split_(t-W,t]",
        "rule_models_evaluated": rule_models if rule_models else (["NA_No_MAC"] if sys_name == "System A" else ["NA_Identifier_Free"]),
        "gradient_boosting_implementation": "HistGradientBoostingClassifier",
        "svm_implementation": f"Nystroem(kernel='rbf', n_components={200 if fast_mode else 300}) + LinearSVC",
        "seeds": list(seeds),
        "n_bootstrap": int(n_bootstrap),
        "p_resolution_floor": round(p_floor, 6),
        "holm_family_size": int(len(holm_family_members)),
        "holm_family_members": holm_family_members,
        "per_seed_stage4_summary": per_seed_summary,
        "pr_auc_comparisons": _summarize_metric("obs_pr", pr_deltas_boot),
        "mcc_comparisons": _summarize_metric("obs_mcc", mcc_deltas_boot),
        "val_tuned_f1_comparisons": _summarize_metric("obs_f1", f1_deltas_boot),
    }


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
        (axes[1], shap_b.head(top_n).iloc[::-1], "System B: CIC MitM (Smart-Home IoT LAN)", "#c05621"),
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

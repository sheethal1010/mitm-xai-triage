"""Sprint 2 (v4) evaluation: unified 5-dataset audit, fast FAISS NN, B=5000 PR-AUC & Val-F1 bootstrap, and 300-DPI plots."""

from __future__ import annotations

import ctypes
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
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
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

from .data_loader import SYSTEM_A_SHORTCUT_PREFIXES, get_shortcut_spec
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
from .stateful import compute_stateful_features_within_split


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
    out = {
        "Accuracy": float(accuracy_score(y_true, preds)),
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
    }
    score_vec = scores if scores is not None else preds
    out["PR_AUC"] = float(average_precision_score(y_true, score_vec)) if len(np.unique(y_true)) == 2 else float("nan")
    out["ROC_AUC"] = float(roc_auc_score(y_true, score_vec)) if len(np.unique(y_true)) == 2 else float("nan")
    return out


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
    """Fit unified estimator on full training set, tune Val_Threshold inside train, evaluate on test."""
    val_thresh = select_validation_threshold_leak_free(
        X_train, y_train, groups_train, rf_template, is_group_split=is_group_split, random_state=random_state
    )
    clf = clone(rf_template)
    clf.fit(X_train, y_train)
    preds_05 = clf.predict(X_test)
    scores = _get_continuous_scores(clf, X_test)
    preds_vt = (scores >= val_thresh).astype(int)

    test_prev = float((y_test == 1).mean())
    f1_05 = float(f1_score(y_test, preds_05, zero_division=0))
    f1_vt = float(f1_score(y_test, preds_vt, zero_division=0))
    pr_auc = float(average_precision_score(y_test, scores)) if len(np.unique(y_test)) == 2 else float("nan")
    roc_auc = float(roc_auc_score(y_test, scores)) if len(np.unique(y_test)) == 2 else float("nan")

    out: Dict[str, Any] = {
        "rf_f1_default05": round(f1_05, 4),
        "rf_f1_val_tuned": round(f1_vt, 4),
        "val_threshold": round(val_thresh, 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc_lift_over_chance": round(pr_auc - test_prev, 4),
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
    notes: str = "",
) -> Dict[str, Any]:
    train_mitm_pct = float((prep.y_train == 1).mean())
    test_mitm_count = int((prep.y_test == 1).sum())
    test_mitm_pct = float((prep.y_test == 1).mean())
    u_tr_g = int(len(np.unique(prep.groups_train)))
    u_te_g = int(len(np.unique(prep.groups_test)))
    u_te_mitm_g = int(len(np.unique(prep.groups_test[prep.y_test == 1]))) if test_mitm_count > 0 else 0
    return {
        "System": sys_name,
        "Stage": stage_label,
        "Train_Rows": int(len(prep.y_train)),
        "Test_Rows": int(len(prep.y_test)),
        "Train_MitM_Pct": round(train_mitm_pct, 4),
        "Test_MitM_Count": test_mitm_count,
        "Test_MitM_Pct": round(test_mitm_pct, 4),
        "Unique_Train_Groups": u_tr_g,
        "Unique_Test_Groups": u_te_g,
        "Unique_Test_MitM_Groups": u_te_mitm_g,
        "RF_F1_Default05": eval_res["rf_f1_default05"],
        "RF_F1_ValTuned": eval_res["rf_f1_val_tuned"],
        "Val_Threshold": eval_res["val_threshold"],
        "RF_PR_AUC": eval_res["pr_auc"],
        "RF_ROC_AUC": eval_res["roc_auc"],
        "PR_AUC_Lift_Over_Chance": eval_res["pr_auc_lift_over_chance"],
        "Features": int(len(prep.feature_names)),
        "Notes": notes,
    }


def run_progressive_leakage_audit_v3(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    data_stage3: PreparedData,
    data_stage4: PreparedData,
    best_rf_template: RandomForestClassifier,
    random_state: int = 42,
    run_isolated: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Unified 5-stage progressive audit (S1..S5) + optional isolated single-control ablations."""
    sys_name = meta["system"]
    raw_unstripped = meta.get("raw_unstripped_df", X_df)
    raw_drop, ohe_pref = get_shortcut_spec(sys_name)

    prog_rows: List[Dict[str, Any]] = []

    # Stage 1: Naive random 70/30 (unstripped, uncoerced, no dedup)
    data_s1 = random_split_and_transform(
        raw_unstripped, y, test_size=0.30, coerce_numeric=False, random_state=random_state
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
            data_s1,
            res_s1,
            notes="Direct identifiers kept; string-vs-float uncoerced; random split",
        )
    )

    # Stage 2: Identifier-stripped + strict pd.to_numeric coercion (random 70/30)
    data_s2 = random_split_and_transform(
        X_df, y, test_size=0.30, coerce_numeric=True, random_state=random_state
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
            data_s2,
            res_s2,
            notes="Direct IDs stripped & strict pd.to_numeric; duplicates split randomly",
        )
    )

    # Stage 3: Exact-fingerprint GroupShuffleSplit
    res_s3 = fit_and_eval_with_val_threshold(
        data_stage3.X_train_raw, data_stage3.y_train, data_stage3.groups_train,
        data_stage3.X_test_raw, data_stage3.y_test,
        rf_template=best_rf_template, is_group_split=True, random_state=random_state,
    )
    prog_rows.append(
        _make_audit_row(
            sys_name,
            "Stage 3: Exact-Fingerprint GroupShuffleSplit",
            data_stage3,
            res_s3,
            notes="Zero exact-row duplicates crossing train/test (matches Tables 3 & 4)",
        )
    )

    # Stage 4: True Euclidean distance epsilon-clustered GroupShuffleSplit (eps=0.01)
    res_s4 = fit_and_eval_with_val_threshold(
        data_stage4.X_train_raw, data_stage4.y_train, data_stage4.groups_train,
        data_stage4.X_test_raw, data_stage4.y_test,
        rf_template=best_rf_template, is_group_split=True, random_state=random_state,
    )
    prog_rows.append(
        _make_audit_row(
            sys_name,
            "Stage 4: True-Distance Epsilon-Clustered Split (eps=0.01)",
            data_stage4,
            res_s4,
            notes="FAISS range_search(eps=0.01) + connected_components on standardized features",
        )
    )

    # Stage 5: Indirect-shortcut ablation on Stage 4 split
    data_s5, dropped_s5 = drop_shortcut_columns_from_prepared(
        X_df,
        y,
        data_stage4,
        raw_drop_cols=raw_drop,
        ohe_drop_prefixes=ohe_pref,
        random_state=random_state,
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
            data_s5,
            res_s5,
            notes=f"Dropped shortcuts ({len(dropped_s5)}): {', '.join(dropped_s5) if dropped_s5 else 'none'}",
        )
    )

    iso_rows: List[Dict[str, Any]] = []
    if run_isolated:
        base_f1 = res_s1["rf_f1_val_tuned"]
        base_pr = res_s1["pr_auc"]

        def _add_iso(label: str, prep: PreparedData, res: Dict[str, Any], note: str) -> None:
            r = _make_audit_row(sys_name, label, prep, res, notes=note)
            r["Delta_F1_ValTuned_vs_Base"] = round(res["rf_f1_val_tuned"] - base_f1, 4)
            r["Delta_PR_AUC_vs_Base"] = round(res["pr_auc"] - base_pr, 4)
            iso_rows.append(r)

        _add_iso("Base: Naive Random 70/30 (No Controls)", data_s1, res_s1, "Reference unstripped random split")
        _add_iso(
            "Isolated Control 1: ID Stripping + Numeric Coercion Only",
            data_s2,
            res_s2,
            "Applied to Base without exact/distance dedup or shortcut removal",
        )
        data_iso_exact = group_aware_split_and_transform(
            raw_unstripped, y, test_size=0.30, dedup_mode="exact", coerce_numeric=False, random_state=random_state
        )
        res_iso_exact = fit_and_eval_with_val_threshold(
            data_iso_exact.X_train_raw, data_iso_exact.y_train, data_iso_exact.groups_train,
            data_iso_exact.X_test_raw, data_iso_exact.y_test,
            rf_template=best_rf_template, is_group_split=True, random_state=random_state,
        )
        _add_iso(
            "Isolated Control 2: Exact-Fingerprint Dedup Only",
            data_iso_exact,
            res_iso_exact,
            "Exact GroupShuffleSplit on unstripped/uncoerced Base",
        )
        data_iso_eps = group_aware_split_and_transform(
            raw_unstripped, y, test_size=0.30, dedup_mode="epsilon", eps=0.01, coerce_numeric=False, random_state=random_state
        )
        res_iso_eps = fit_and_eval_with_val_threshold(
            data_iso_eps.X_train_raw, data_iso_eps.y_train, data_iso_eps.groups_train,
            data_iso_eps.X_test_raw, data_iso_eps.y_test,
            rf_template=best_rf_template, is_group_split=True, random_state=random_state,
        )
        _add_iso(
            "Isolated Control 3: Distance Clustering (eps=0.01) Only",
            data_iso_eps,
            res_iso_eps,
            "True Euclidean eps=0.01 clustering on unstripped/uncoerced Base",
        )
        data_iso_short, dropped_iso = drop_shortcut_columns_from_prepared(
            raw_unstripped,
            y,
            data_s1,
            raw_drop_cols=raw_drop,
            ohe_drop_prefixes=ohe_pref,
            random_state=random_state,
            coerce_numeric=False,
        )
        res_iso_short = fit_and_eval_with_val_threshold(
            data_iso_short.X_train_raw, data_iso_short.y_train, data_iso_short.groups_train,
            data_iso_short.X_test_raw, data_iso_short.y_test,
            rf_template=best_rf_template, is_group_split=False, random_state=random_state,
        )
        _add_iso(
            "Isolated Control 4: Indirect-Shortcut Removal Only",
            data_iso_short,
            res_iso_short,
            f"Dropped shortcuts only ({len(dropped_iso)}) on Base random split",
        )
        _add_iso(
            "All Controls Combined (Stage 5)",
            data_s5,
            res_s5,
            "ID stripping + coercion + true eps=0.01 clustering + shortcut removal",
        )

    return pd.DataFrame(prog_rows), pd.DataFrame(iso_rows)


def run_system_a_iterative_shap_ablation(
    data_stage4: PreparedData,
    best_rf_template: RandomForestClassifier,
    max_steps: int = 20,
    max_shap_samples: int = 250,
    random_state: int = 42,
) -> pd.DataFrame:
    """Iteratively ablate top TreeSHAP features on System A past tcp.flags/tcp.checksum until F1/PR-AUC drops."""
    cur_names = list(data_stage4.feature_names)
    cur_X_tr = data_stage4.X_train_raw.copy()
    cur_X_te = data_stage4.X_test_raw.copy()
    y_tr = data_stage4.y_train
    y_te = data_stage4.y_test
    g_tr = data_stage4.groups_train

    rows: List[Dict[str, Any]] = []

    def _record(step: int, dropped_label: str, top_shap: float, X_tr_m: np.ndarray, X_te_m: np.ndarray, names_m: List[str]):
        res = fit_and_eval_with_val_threshold(
            X_tr_m, y_tr, g_tr, X_te_m, y_te,
            rf_template=best_rf_template, is_group_split=True, random_state=random_state, return_probs=True,
        )
        rows.append(
            {
                "Step": step,
                "Dropped_Feature": dropped_label,
                "Top_Mean_Abs_SHAP": round(top_shap, 6),
                "Remaining_Features": len(names_m),
                "RF_F1_Default05": res["rf_f1_default05"],
                "RF_F1_ValTuned": res["rf_f1_val_tuned"],
                "Val_Threshold": res["val_threshold"],
                "RF_PR_AUC": res["pr_auc"],
                "RF_ROC_AUC": res["roc_auc"],
                "PR_AUC_Lift_Over_Chance": res["pr_auc_lift_over_chance"],
            }
        )
        return res["_clf"], res["rf_f1_val_tuned"], res["pr_auc"]

    clf, base_f1, base_pr = _record(0, "None (Stage 4 Baseline)", 0.0, cur_X_tr, cur_X_te, cur_names)

    keep_mask = [
        not any(f.lower() == p or f.lower().startswith(f"{p}_") for p in SYSTEM_A_SHORTCUT_PREFIXES)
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

    step = len(rows)
    while len(cur_names) > 2 and step <= max_steps:
        shap_df, _, _ = compute_shap_for_rf(
            clf, cur_X_te, cur_names, max_shap_samples=max_shap_samples, random_state=random_state, y_test=y_te
        )
        top_feat = str(shap_df.iloc[0]["Feature"])
        top_val = float(shap_df.iloc[0]["Mean_Abs_SHAP"])
        drop_pos = cur_names.index(top_feat)

        keep_idx = [i for i in range(len(cur_names)) if i != drop_pos]
        cur_X_tr = cur_X_tr[:, keep_idx]
        cur_X_te = cur_X_te[:, keep_idx]
        cur_names = [cur_names[i] for i in keep_idx]

        clf, cur_f1, cur_pr = _record(step, top_feat, top_val, cur_X_tr, cur_X_te, cur_names)
        step += 1

        if step >= 10 and (base_f1 - cur_f1 >= 0.20) and (base_pr - cur_pr >= 0.20):
            break

    return pd.DataFrame(rows)


def run_epsilon_sweep(
    X_df: pd.DataFrame,
    y: np.ndarray,
    system_name: str,
    best_rf_template: RandomForestClassifier,
    eps_values: Iterable[float] = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1),
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[float, np.ndarray]]:
    """True Euclidean distance connected-component epsilon sweep via single FAISS range_search."""
    df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(X_df)
    eps_list = sorted(float(e) for e in eps_values)
    groups_by_eps = compute_multi_epsilon_groups(df_clean, numeric_cols, categorical_cols, eps_list)

    rows: List[Dict[str, Any]] = []
    for eps in eps_list:
        groups = groups_by_eps[eps]
        prep = split_with_precomputed_groups(
            df_clean=df_clean,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            y=y,
            groups=groups,
            test_size=0.30,
            n_pca=16,
            random_state=random_state,
            split_mode=f"true_distance_eps_{eps}",
        )
        res = fit_and_eval_with_val_threshold(
            prep.X_train_raw, prep.y_train, prep.groups_train,
            prep.X_test_raw, prep.y_test,
            rf_template=best_rf_template, is_group_split=True, random_state=random_state,
        )
        d1 = _fast_1nn_distances(prep.X_train_scaled, prep.X_test_scaled)

        rows.append(
            {
                "System": system_name,
                "eps": eps,
                "Unique_Clusters": int(prep.n_unique_groups),
                "Train_Rows": int(len(prep.y_train)),
                "Test_Rows": int(len(prep.y_test)),
                "Test_MitM_Pct": round(float((prep.y_test == 1).mean()), 4),
                "RF_F1_Default05": res["rf_f1_default05"],
                "RF_F1_ValTuned": res["rf_f1_val_tuned"],
                "Val_Threshold": res["val_threshold"],
                "RF_PR_AUC": res["pr_auc"],
                "RF_ROC_AUC": res["roc_auc"],
                "PR_AUC_Lift_Over_Chance": res["pr_auc_lift_over_chance"],
                "median_d": round(float(np.median(d1)), 6),
                "p05_d": round(float(np.percentile(d1, 5)), 6),
                "pct_test_within_0_01": round(float((d1 <= 0.01).mean()), 6),
            }
        )

    return pd.DataFrame(rows), groups_by_eps


def plot_epsilon_sweep(df_sweep: pd.DataFrame, out_path: Path) -> None:
    """Save 300-DPI plot of F1 (Val-Tuned) and PR-AUC vs. eps alongside chance baseline."""
    systems = list(dict.fromkeys(df_sweep["System"].tolist()))
    n_sys = len(systems)
    if n_sys == 0:
        return
    fig, axes = plt.subplots(1, n_sys, figsize=(5.6 * n_sys, 4.4), sharey=True)
    if n_sys == 1:
        axes = [axes]

    for ax, sys_name in zip(axes, systems):
        sub = df_sweep[df_sweep["System"] == sys_name].sort_values("eps")
        x = sub["eps"].values
        ax.plot(x, sub["RF_F1_ValTuned"], marker="o", linewidth=2.2, color="#1f5a99", label="RF F1 (Val-Tuned)")
        ax.plot(x, sub["RF_PR_AUC"], marker="s", linewidth=2.2, color="#c05621", label="RF PR-AUC")
        ax.plot(
            x, sub["Test_MitM_Pct"], linestyle="--", linewidth=1.6, color="#64748b",
            label="Chance Baseline (Test Prevalence)",
        )
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in x], fontsize=8.5)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(sys_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Clustering Radius $\\epsilon$ (Standardized Euclidean)", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cross_dataset_audit(
    df_audit_all: pd.DataFrame,
    stateful_all: Dict[str, Any],
    out_path: Path,
) -> None:
    """Save 300-DPI 2-panel Sprint 2 headline figure: PR-AUC Lift across S1-S5 & Stateless vs. Stateful recovery."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel A: PR-AUC Lift Over Chance across Stages 1-5 for all evaluated datasets
    ax0 = axes[0]
    stage_order = [
        ("Stage 1", "S1\nNaive"),
        ("Stage 2", "S2\nStripped"),
        ("Stage 3", "S3\nExactGrp"),
        ("Stage 4", "S4\neps=0.01"),
        ("Stage 5", "S5\nAblated"),
    ]
    palette = {
        "System A": ("#1f5a99", "o"),
        "System B": ("#c05621", "s"),
        "System C": ("#6b46c1", "^"),
        "System D": ("#059669", "D"),
        "System E": ("#b91c1c", "P"),
    }
    systems_present = list(dict.fromkeys(df_audit_all["System"].tolist()))
    for sys_name in systems_present:
        sub = df_audit_all[df_audit_all["System"] == sys_name]
        xs, ys = [], []
        for idx, (prefix, _) in enumerate(stage_order):
            match = sub[sub["Stage"].str.startswith(prefix)]
            if len(match) > 0:
                xs.append(idx)
                ys.append(float(match.iloc[0]["PR_AUC_Lift_Over_Chance"]))
        col, mk = palette.get(sys_name, ("#334155", "o"))
        ax0.plot(xs, ys, marker=mk, linewidth=2.2, markersize=6.0, color=col, label=sys_name)

    ax0.axhline(0.0, linestyle="--", linewidth=1.2, color="#64748b", label="Chance (Lift = 0)")
    ax0.set_xticks(range(len(stage_order)))
    ax0.set_xticklabels([lbl for _, lbl in stage_order], fontsize=9)
    ax0.set_ylabel("PR-AUC Lift Over Chance", fontsize=10)
    ax0.set_title("A. Stateless PR-AUC Lift Across Leakage Audit Stages", fontsize=10.5, fontweight="bold")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(frameon=True, fontsize=8.5, loc="best")

    # Panel B: Stage 4 Stateless vs. Stateful vs. Combined vs. Arpwatch Rule (PR-AUC Lift)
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
        rl = blk.get("arpwatch_rule_baseline", {})
        if "pr_auc_lift_over_chance" not in sl:
            continue
        sys_labels.append(sys_name)
        v_stateless.append(float(sl.get("pr_auc_lift_over_chance", 0.0)))
        v_stateful.append(float(sf.get("pr_auc_lift_over_chance", 0.0)) if isinstance(sf, dict) and "pr_auc_lift_over_chance" in sf else np.nan)
        v_combined.append(float(cb.get("pr_auc_lift_over_chance", 0.0)) if isinstance(cb, dict) and "pr_auc_lift_over_chance" in cb else np.nan)
        v_rule.append(float(rl.get("pr_auc_lift_over_chance", 0.0)) if isinstance(rl, dict) and "pr_auc_lift_over_chance" in rl else np.nan)

    if sys_labels:
        x = np.arange(len(sys_labels))
        w = 0.19
        ax1.bar(x - 1.5 * w, v_stateless, width=w, color="#94a3b8", label="Stateless-Only RF")
        ax1.bar(x - 0.5 * w, np.nan_to_num(v_stateful, nan=0.0), width=w, color="#3b82f6", label="Stateful-Only RF")
        ax1.bar(x + 0.5 * w, np.nan_to_num(v_combined, nan=0.0), width=w, color="#059669", label="Stateless + Stateful RF")
        ax1.bar(x + 1.5 * w, np.nan_to_num(v_rule, nan=0.0), width=w, color="#d97706", label="Arpwatch/DAI Rule")
        ax1.set_xticks(x)
        ax1.set_xticklabels(sys_labels, fontsize=9.5)
        ax1.axhline(0.0, linestyle="--", linewidth=1.2, color="#64748b")
        ax1.set_ylabel("Stage 4 PR-AUC Lift Over Chance", fontsize=10)
        ax1.set_title("B. Stage 4 Recovery via Stateful Layer-2 / Host Features", fontsize=10.5, fontweight="bold")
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
    """Compute median_d, % test flows within d<=0.01, and prevalence for System B time split."""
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
            "train_rows": int(len(prep_time.y_train)),
            "test_rows": int(len(prep_time.y_test)),
            "train_mitm_pct": round(float((prep_time.y_train == 1).mean()), 4),
            "test_mitm_pct": round(float((prep_time.y_test == 1).mean()), 4),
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
            "train_rows": int(len(data_stage4.y_train)),
            "test_rows": int(len(data_stage4.y_test)),
            "train_mitm_pct": round(float((data_stage4.y_train == 1).mean()), 4),
            "test_mitm_pct": round(float((data_stage4.y_test == 1).mean()), 4),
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
    """Run 5 GroupShuffleSplit seeds and (on System B) chronological 70/30 split."""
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
        return {"mean": round(mean, 4), "std": round(std, 4), "ci_95": [round(lo, 4), round(hi, 4)]}

    result: Dict[str, Any] = {
        "seeds": list(seeds),
        "per_seed": per_seed,
        "f1_summary": _mean_ci(f1s),
        "pr_auc_summary": _mean_ci(pr_aucs),
    }

    timestamps = meta.get("timestamps")
    if timestamps is not None and meta["system"] == "System B":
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
            "rf_roc_auc": round(scores_t["ROC_AUC"], 4),
        }

    return result


def run_baselines_and_ablation(
    data: PreparedData,
    best_rf: RandomForestClassifier,
    system_name: str,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run null baselines, fast supervised baselines (Nystroem+LinearSVC), and ablations."""
    rows: List[Dict[str, Any]] = []

    train_mitm = int((data.y_train == 1).sum())
    train_benign = int((data.y_train == 0).sum())
    test_mitm = int((data.y_test == 1).sum())
    test_benign = int((data.y_test == 0).sum())
    train_mitm_pct = round(float(data.y_train.mean()), 4)
    test_mitm_pct = round(float(data.y_test.mean()), 4)
    maj_label = "MitM (1)" if train_mitm > train_benign else "Normal (0)"

    def _base_meta() -> Dict[str, Any]:
        return {
            "Train_MitM_Pct": train_mitm_pct,
            "Test_MitM_Pct": test_mitm_pct,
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
            "P@1": np.nan,
            "P@3": np.nan,
            "MRR": np.nan,
            "Inf_ms_per_sample": round(rf_inf_ms, 4),
            **_base_meta(),
            "Notes": "Unified GroupKFold-tuned RF (matches Stage 3 audit identically)",
        }
    )

    # 2. Proposed Dual-Branch: PCA(16) + k-NN (k=3)
    ret_pca, _, _, _ = evaluate_retrieval(
        data.X_train_pca, data.y_train, data.X_test_pca, data.y_test, k_list=(1, 3)
    )
    knn_pca = KNeighborsClassifier(n_neighbors=3, algorithm="brute", n_jobs=-1).fit(data.X_train_pca, data.y_train)
    rows.append(
        {
            "System": system_name,
            "Category": "Proposed",
            "Method": "Dual-Branch PCA(16) + k-NN (k=3) [Ours]",
            **_score_predictions(
                data.y_test,
                knn_pca.predict(data.X_test_pca),
                knn_pca.predict_proba(data.X_test_pca)[:, 1],
            ),
            "P@1": ret_pca["Precision@1"],
            "P@3": ret_pca["Precision@3"],
            "MRR": ret_pca["MRR"],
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
                data.y_test,
                rf_pca.predict(data.X_test_pca),
                rf_pca.predict_proba(data.X_test_pca)[:, 1],
            ),
            "P@1": np.nan,
            "P@3": np.nan,
            "MRR": np.nan,
            "Inf_ms_per_sample": np.nan,
            **_base_meta(),
            "Notes": "",
        }
    )

    # 4. Ablation: Raw Scaled Euclidean k-NN (No PCA)
    ret_raw, _, _, _ = evaluate_retrieval(
        data.X_train_scaled, data.y_train, data.X_test_scaled, data.y_test, k_list=(1, 3)
    )
    knn_raw = KNeighborsClassifier(n_neighbors=3, algorithm="brute", n_jobs=-1).fit(data.X_train_scaled, data.y_train)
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
            **_base_meta(),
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
    knn_ae = KNeighborsClassifier(n_neighbors=3, algorithm="brute", n_jobs=-1).fit(X_tr_ae, data.y_train)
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
                data.y_test,
                dummy.predict(data.X_test_raw),
                dummy.predict_proba(data.X_test_raw)[:, 1],
            ),
            "P@1": np.nan,
            "P@3": np.nan,
            "MRR": np.nan,
            "Inf_ms_per_sample": np.nan,
            **_base_meta(),
            "Notes": f"Predicts {maj_label} because train MitM={train_mitm} vs Benign={train_benign}",
        }
    )

    stump = DecisionTreeClassifier(
        max_depth=1, class_weight="balanced", random_state=random_state
    ).fit(data.X_train_raw, data.y_train)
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
            **_score_predictions(
                data.y_test,
                stump.predict(data.X_test_raw),
                stump.predict_proba(data.X_test_raw)[:, 1],
            ),
            "P@1": np.nan,
            "P@3": np.nan,
            "MRR": np.nan,
            "Inf_ms_per_sample": np.nan,
            **_base_meta(),
            "Notes": f"Split: {stump_info['rule']}",
        }
    )

    # 7. Fast Supervised Baselines (Nystroem + LinearSVC instead of O(N^2) exact RBF SVC)
    n_nys = min(300, data.X_train_scaled.shape[0])
    baselines = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "SVM (Nystroem-RBF + LinearSVC)": make_pipeline(
            Nystroem(kernel="rbf", n_components=n_nys, random_state=random_state),
            LinearSVC(class_weight="balanced", dual="auto", max_iter=2000, random_state=random_state),
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "MLP (Neural Net)": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=400,
            early_stopping=True,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, class_weight="balanced", random_state=random_state
        ),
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
                "P@1": np.nan,
                "P@3": np.nan,
                "MRR": np.nan,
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
    """Precompute (n_clusters, K) positive & negative counts ordered by descending score for exact vectorized AP."""
    uniq = np.unique(scores)
    if len(uniq) <= max_bins:
        # Exact bin per unique score level (descending)
        edges = uniq[::-1]
        # Map each sample to its exact descending rank bin
        idx_asc = np.searchsorted(uniq, scores)
        bin_ids = (len(uniq) - 1) - idx_asc
        k_bins = len(uniq)
    else:
        # 256 quantile bins ordered descending
        qs = np.linspace(0.0, 100.0, max_bins + 1)
        thresholds = np.unique(np.percentile(scores, qs))
        # Assign ascending bin then reverse so bin 0 = highest scores
        bin_asc = np.clip(np.searchsorted(thresholds[1:], scores, side="right"), 0, len(thresholds) - 2)
        k_bins = len(thresholds) - 1
        bin_ids = (k_bins - 1) - bin_asc

    pos_mat = np.zeros((n_clusters, k_bins), dtype=np.float32)
    neg_mat = np.zeros((n_clusters, k_bins), dtype=np.float32)
    y_pos = (y_true == 1)
    np.add.at(pos_mat, (inv_clusters[y_pos], bin_ids[y_pos]), 1.0)
    np.add.at(neg_mat, (inv_clusters[~y_pos], bin_ids[~y_pos]), 1.0)
    return pos_mat, neg_mat


def _arpwatch_rule_scores(sf_test_df: pd.DataFrame, sf_info: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (binary_preds, continuous_anomaly_score) for the Arpwatch/DAI rule baseline."""
    if sf_info["has_mac_ip"]:
        u_mac = sf_test_df["sf_unique_macs_per_src_ip"].values
        churn = sf_test_df["sf_mac_ip_binding_churn"].values
        u_ip = sf_test_df["sf_unique_ips_per_src_mac"].values
        preds = ((u_mac > 1.0) | (churn > 0.0) | (u_ip > 1.0)).astype(int)
        score = (np.maximum(0.0, u_mac - 1.0) + churn + np.maximum(0.0, u_ip - 1.0)).astype(np.float64)
        return preds, score
    if sf_info["has_arp"]:
        grat = sf_test_df["sf_gratuitous_arp_rate_win"].values
        rep_ratio = sf_test_df["sf_arp_reply_ratio_win"].values
        burst = sf_test_df["sf_arp_packet_burst_win"].values
        preds = ((grat > 0.0) | ((rep_ratio > 0.5) & (burst > 1.0))).astype(int)
        score = (grat + rep_ratio * np.log1p(burst)).astype(np.float64)
        return preds, score
    if sf_info["has_ip"]:
        fanout = sf_test_df["sf_host_unique_dst_fanout_win"].values
        burst = sf_test_df["sf_host_flow_burst_win"].values
        thresh = float(np.percentile(fanout, 80)) if len(fanout) else 1.0
        preds = (fanout > max(thresh, 2.0)).astype(int)
        score = (fanout + 0.01 * burst).astype(np.float64)
        return preds, score
    n = len(sf_test_df)
    return np.zeros(n, dtype=int), np.zeros(n, dtype=np.float64)


def run_stage4_5seed_cluster_bootstrap_v4(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    eps_groups: np.ndarray,
    best_rf_template: RandomForestClassifier,
    seeds: Tuple[int, ...] = (42, 101, 202, 303, 404),
    n_bootstrap: int = 5000,
) -> Dict[str, Any]:
    """Task 4 (v4): 5-seed strict Stage 4 cluster bootstrap (B=5000) for BOTH PR-AUC & Val-Tuned F1.

    Evaluates:
      (a) Stateless + Stateful RF vs. Stateless-Only RF
      (b) Stateless + Stateful RF vs. Arpwatch/DAI Rule Baseline
      (c) Best RF vs. Coupled PCA+RF, Decision Tree, Gradient Boosting, MLP,
          Nystroem+LinearSVC, Logistic Regression, and Depth-1 Stump.
    Reports mean delta, 95% CI, Cohen's d effect size across seeds, and Holm-adjusted p-values.
    """
    sys_name = meta["system"]
    raw_df = meta.get("raw_unstripped_df")
    timestamps = meta.get("timestamps")
    df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(X_df)

    # Probe whether stateful features exist for this dataset
    has_stateful = False
    if raw_df is not None:
        _, probe_info = compute_stateful_features_within_split(
            raw_df.iloc[: min(64, len(raw_df))].reset_index(drop=True),
            timestamps[: min(64, len(raw_df))] if timestamps is not None else None,
        )
        has_stateful = len(probe_info["features"]) > 0

    best_model_name = "Stateless + Stateful RF" if has_stateful else "Stateless-Only RF"
    competitor_names = [
        "Coupled PCA(16) + RF",
        "Decision Tree",
        "Gradient Boosting",
        "MLP (Neural Net)",
        "Nystroem+LinearSVC",
        "Logistic Regression",
        "Depth-1 Decision Stump",
    ]
    all_models = [best_model_name] + competitor_names
    if has_stateful:
        all_models = [best_model_name, "Stateless-Only RF", "Arpwatch/DAI Rule Baseline"] + competitor_names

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
            split_mode="stage4_true_distance_eps_0.01",
        )

        # Compute leak-free stateful features independently on this seed's train & test splits
        X_comb_tr = prep.X_train_raw
        X_comb_te = prep.X_test_raw
        sf_te_df = None
        sf_info_s = None
        if has_stateful and raw_df is not None:
            ts_tr = timestamps[prep.train_idx] if timestamps is not None else None
            ts_te = timestamps[prep.test_idx] if timestamps is not None else None
            sf_tr_df, sf_info_s = compute_stateful_features_within_split(
                raw_df.iloc[prep.train_idx].reset_index(drop=True), ts_tr
            )
            sf_te_df, _ = compute_stateful_features_within_split(
                raw_df.iloc[prep.test_idx].reset_index(drop=True), ts_te
            )
            X_comb_tr = np.hstack([prep.X_train_raw, sf_tr_df.values.astype(np.float32)])
            X_comb_te = np.hstack([prep.X_test_raw, sf_te_df.values.astype(np.float32)])

        # Shared internal group-matched validation split inside train for fair Val-Tuned F1 across ALL models
        val_tr, val_va = _internal_val_split(
            prep.X_train_raw, prep.y_train, prep.groups_train, is_group_split=True, random_state=seed
        )
        y_val = prep.y_train[val_va]

        def _fit_val_tuned(est: Any, X_tr_m: np.ndarray, X_te_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
            m_val = clone(est)
            m_val.fit(X_tr_m[val_tr], prep.y_train[val_tr])
            vs = _get_continuous_scores(m_val, X_tr_m[val_va])
            def_thr = 0.50 if hasattr(m_val, "predict_proba") else 0.0
            thr = _best_f1_threshold(vs, y_val, default_thr=def_thr)

            m_full = clone(est)
            m_full.fit(X_tr_m, prep.y_train)
            ts_scores = _get_continuous_scores(m_full, X_te_m)
            preds_vt = (ts_scores >= thr).astype(int)
            return preds_vt, ts_scores, thr

        model_preds_vt: Dict[str, np.ndarray] = {}
        model_scores: Dict[str, np.ndarray] = {}

        rf_base = clone(best_rf_template)
        rf_base.set_params(random_state=seed)

        # Stateless-Only RF
        p_sl, s_sl, _ = _fit_val_tuned(rf_base, prep.X_train_raw, prep.X_test_raw)
        model_preds_vt["Stateless-Only RF"] = p_sl
        model_scores["Stateless-Only RF"] = s_sl

        # Stateless + Stateful RF & Arpwatch Rule (when stateful columns exist)
        if has_stateful and sf_te_df is not None and sf_info_s is not None:
            p_cb, s_cb, _ = _fit_val_tuned(rf_base, X_comb_tr, X_comb_te)
            model_preds_vt["Stateless + Stateful RF"] = p_cb
            model_scores["Stateless + Stateful RF"] = s_cb

            p_rl, s_rl = _arpwatch_rule_scores(sf_te_df, sf_info_s)
            model_preds_vt["Arpwatch/DAI Rule Baseline"] = p_rl
            model_scores["Arpwatch/DAI Rule Baseline"] = s_rl

        # Supervised competitors (each evaluated with its own leak-free validation-tuned threshold!)
        n_nys = min(300, prep.X_train_scaled.shape[0])
        comp_specs = [
            ("Coupled PCA(16) + RF", rf_base, prep.X_train_pca, prep.X_test_pca),
            ("Decision Tree", DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=seed), prep.X_train_scaled, prep.X_test_scaled),
            ("Gradient Boosting", GradientBoostingClassifier(random_state=seed), prep.X_train_scaled, prep.X_test_scaled),
            ("MLP (Neural Net)", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, early_stopping=True, random_state=seed), prep.X_train_scaled, prep.X_test_scaled),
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
            pc, sc, _ = _fit_val_tuned(est, X_tr_c, X_te_c)
            model_preds_vt[cname] = pc
            model_scores[cname] = sc

        # Precompute per-cluster sufficient statistics for BOTH Val-Tuned F1 and PR-AUC
        _, inv = np.unique(prep.groups_test, return_inverse=True)
        n_clusters = int(inv.max()) + 1
        y_pos = (prep.y_test == 1).astype(np.int64)

        f1_stats: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        pr_bins: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        obs_f1: Dict[str, float] = {}
        obs_pr: Dict[str, float] = {}

        for mname in all_models:
            p_arr = model_preds_vt[mname]
            s_arr = model_scores[mname]
            p_pos = (p_arr == 1).astype(np.int64)
            tp = np.bincount(inv, weights=(p_pos & y_pos), minlength=n_clusters).astype(np.float64)
            fp = np.bincount(inv, weights=(p_pos & (1 - y_pos)), minlength=n_clusters).astype(np.float64)
            fn = np.bincount(inv, weights=((1 - p_pos) & y_pos), minlength=n_clusters).astype(np.float64)
            f1_stats[mname] = (tp, fp, fn)
            pr_bins[mname] = _build_cluster_pr_bins(s_arr, prep.y_test, inv, n_clusters, max_bins=256)
            obs_f1[mname] = float(f1_score(prep.y_test, p_arr, zero_division=0))
            obs_pr[mname] = float(average_precision_score(prep.y_test, s_arr)) if len(np.unique(prep.y_test)) == 2 else float("nan")

        seed_records.append(
            {
                "seed": int(seed),
                "n_clusters": n_clusters,
                "f1_stats": f1_stats,
                "pr_bins": pr_bins,
                "obs_f1": obs_f1,
                "obs_pr": obs_pr,
            }
        )
        per_seed_summary.append(
            {
                "seed": int(seed),
                "n_test_rows": int(len(prep.y_test)),
                "n_test_eps_clusters": n_clusters,
                "test_mitm_pct": round(float(prep.y_test.mean()), 4),
                "val_tuned_f1": {k: round(v, 4) for k, v in obs_f1.items()},
                "pr_auc": {k: round(v, 4) for k, v in obs_pr.items()},
            }
        )
        print(
            f"    [Bootstrap v4/{sys_name}] Seed {seed} done in {time.perf_counter() - t_s0:.1f}s "
            f"({best_model_name}: PR-AUC={obs_pr[best_model_name]:.4f}, ValF1={obs_f1[best_model_name]:.4f})",
            flush=True,
        )

    # Define exact pairwise comparisons requested
    pairs: List[Tuple[str, str]] = []
    if has_stateful:
        pairs.append(("Stateless + Stateful RF", "Stateless-Only RF"))
        pairs.append(("Stateless + Stateful RF", "Arpwatch/DAI Rule Baseline"))
    for cname in competitor_names:
        pairs.append((best_model_name, cname))

    # Vectorized B=5000 paired cluster bootstrap across all 5 seeds for BOTH PR-AUC and Val-Tuned F1
    t_b0 = time.perf_counter()
    rng = np.random.default_rng(42)
    chunk = 500
    f1_deltas_boot = {pair: np.empty(n_bootstrap, dtype=np.float64) for pair in pairs}
    pr_deltas_boot = {pair: np.empty(n_bootstrap, dtype=np.float64) for pair in pairs}

    for start in range(0, n_bootstrap, chunk):
        end = min(start + chunk, n_bootstrap)
        m = end - start
        acc_f1 = {pair: np.zeros(m, dtype=np.float64) for pair in pairs}
        acc_pr = {pair: np.zeros(m, dtype=np.float64) for pair in pairs}

        for rec in seed_records:
            G = rec["n_clusters"]
            probs_g = np.full(G, 1.0 / G, dtype=np.float64)
            counts = rng.multinomial(G, probs_g, size=m).astype(np.float64)
            counts_f32 = counts.astype(np.float32)

            # Compute F1 and PR-AUC once per model for this bootstrap chunk
            f1_m: Dict[str, np.ndarray] = {}
            pr_m: Dict[str, np.ndarray] = {}
            for mname in all_models:
                tp_v, fp_v, fn_v = rec["f1_stats"][mname]
                TP = counts @ tp_v
                FP = counts @ fp_v
                FN = counts @ fn_v
                den = 2.0 * TP + FP + FN
                f1_m[mname] = np.where(den > 0, (2.0 * TP) / den, 0.0)

                pos_mat, neg_mat = rec["pr_bins"][mname]
                tp_b = (counts_f32 @ pos_mat).astype(np.float64)
                fp_b = (counts_f32 @ neg_mat).astype(np.float64)
                cum_tp = np.cumsum(tp_b, axis=1)
                cum_fp = np.cumsum(fp_b, axis=1)
                tot_p = cum_tp[:, -1:]
                prec = cum_tp / np.maximum(cum_tp + cum_fp, 1.0)
                rec_curve = cum_tp / np.maximum(tot_p, 1.0)
                d_rec = np.diff(rec_curve, axis=1, prepend=0.0)
                pr_m[mname] = np.sum(prec * d_rec, axis=1)

            for pair in pairs:
                a_name, b_name = pair
                acc_f1[pair] += (f1_m[a_name] - f1_m[b_name])
                acc_pr[pair] += (pr_m[a_name] - pr_m[b_name])

        for pair in pairs:
            f1_deltas_boot[pair][start:end] = acc_f1[pair] / len(seed_records)
            pr_deltas_boot[pair][start:end] = acc_pr[pair] / len(seed_records)

    print(
        f"    [Bootstrap v4/{sys_name}] Vectorized B={n_bootstrap} PR-AUC + Val-F1 bootstrap finished in "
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
        "split_stage": "Stage 4: True Euclidean distance eps=0.01 connected-component clusters",
        "best_model_label": best_model_name,
        "stateful_features_included": has_stateful,
        "svm_implementation": "Nystroem(kernel='rbf', n_components=300) + LinearSVC",
        "seeds": list(seeds),
        "n_bootstrap": int(n_bootstrap),
        "p_resolution_floor": round(p_floor, 6),
        "per_seed_stage4_summary": per_seed_summary,
        "pr_auc_comparisons": _summarize_metric("obs_pr", pr_deltas_boot),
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

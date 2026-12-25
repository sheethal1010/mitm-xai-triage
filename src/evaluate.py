"""Sprint 1 evaluation: unified RF audits, val-tuned thresholds, epsilon sweep, time-split, and B=5000 cluster bootstrap."""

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
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.multitest import multipletests

from .data_loader import (
    SYSTEM_A_SHORTCUT_PREFIXES,
    SYSTEM_A_SHORTCUT_RAW_COLS,
    SYSTEM_B_SHORTCUT_RAW_COLS,
)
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
    score_vec = probs if probs is not None else preds
    out["PR_AUC"] = float(average_precision_score(y_true, score_vec))
    out["ROC_AUC"] = (
        float(roc_auc_score(y_true, score_vec)) if len(np.unique(y_true)) == 2 else float("nan")
    )
    return out


def select_validation_threshold_leak_free(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    rf_template: RandomForestClassifier,
    is_group_split: bool = True,
    random_state: int = 42,
) -> float:
    """Select F1-maximizing probability threshold STRICTLY on an internal training validation fold."""
    val_tr = val_va = None
    n_unique_g = len(np.unique(groups_train))

    if is_group_split and n_unique_g >= 10:
        for offset in range(10):
            gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state + 100 + offset)
            tr_c, va_c = next(gss.split(X_train, y_train, groups=groups_train))
            if len(np.unique(y_train[tr_c])) == 2 and len(np.unique(y_train[va_c])) == 2:
                val_tr, val_va = tr_c, va_c
                break

    if val_tr is None or val_va is None:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state + 100)
        val_tr, val_va = next(sss.split(X_train, y_train))

    clf_val = clone(rf_template)
    clf_val.fit(X_train[val_tr], y_train[val_tr])
    val_probs = clf_val.predict_proba(X_train[val_va])[:, 1]
    y_val = y_train[val_va]

    grid = np.linspace(0.05, 0.95, 181)
    best_t = 0.50
    best_f1 = -1.0
    for thr in grid:
        f1_v = float(f1_score(y_val, (val_probs >= thr).astype(int), zero_division=0))
        if f1_v > best_f1 + 1e-12 or (abs(f1_v - best_f1) <= 1e-12 and abs(thr - 0.5) < abs(best_t - 0.5)):
            best_f1 = f1_v
            best_t = float(thr)
    return round(best_t, 4)


def fit_and_eval_with_val_threshold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    rf_template: RandomForestClassifier,
    is_group_split: bool = True,
    random_state: int = 42,
    return_probs: bool = False,
) -> Dict[str, Any]:
    """Fit unified RF on full training set, tune Val_Threshold strictly inside train, evaluate on test."""
    val_thresh = select_validation_threshold_leak_free(
        X_train, y_train, groups_train, rf_template, is_group_split=is_group_split, random_state=random_state
    )
    clf = clone(rf_template)
    clf.fit(X_train, y_train)
    preds_05 = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]
    preds_vt = (probs >= val_thresh).astype(int)

    test_prev = float((y_test == 1).mean())
    f1_05 = float(f1_score(y_test, preds_05, zero_division=0))
    f1_vt = float(f1_score(y_test, preds_vt, zero_division=0))
    pr_auc = float(average_precision_score(y_test, probs)) if len(np.unique(y_test)) == 2 else float("nan")
    roc_auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) == 2 else float("nan")

    out: Dict[str, Any] = {
        "rf_f1_default05": round(f1_05, 4),
        "rf_f1_val_tuned": round(f1_vt, 4),
        "val_threshold": round(val_thresh, 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc_lift_over_chance": round(pr_auc - test_prev, 4),
    }
    if return_probs:
        out["_probs"] = probs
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
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Task 2: 5-stage progressive audit (unified RF + Val_Threshold) AND isolated single-control ablations."""
    sys_name = meta["system"]
    raw_unstripped = meta.get("raw_unstripped_df", X_df)

    # --- Progressive Stages S1..S5 ---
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

    # Stage 3: Exact-fingerprint GroupShuffleSplit (matches Tables 3 & 4 identically!)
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
            notes="NearestNeighbors(radius=0.01) + connected_components on standardized features",
        )
    )

    # Stage 5: Indirect-shortcut ablation on Stage 4 split
    if sys_name == "System A":
        raw_drop = SYSTEM_A_SHORTCUT_RAW_COLS
        ohe_pref = SYSTEM_A_SHORTCUT_PREFIXES
    else:
        raw_drop = SYSTEM_B_SHORTCUT_RAW_COLS
        ohe_pref = tuple(SYSTEM_B_SHORTCUT_RAW_COLS)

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

    # --- Isolated Single-Control Ablations (each applied individually against Base S1) ---
    iso_rows: List[Dict[str, Any]] = []
    base_f1 = res_s1["rf_f1_val_tuned"]
    base_pr = res_s1["pr_auc"]

    def _add_iso(label: str, prep: PreparedData, res: Dict[str, Any], note: str) -> None:
        r = _make_audit_row(sys_name, label, prep, res, notes=note)
        r["Delta_F1_ValTuned_vs_Base"] = round(res["rf_f1_val_tuned"] - base_f1, 4)
        r["Delta_PR_AUC_vs_Base"] = round(res["pr_auc"] - base_pr, 4)
        iso_rows.append(r)

    _add_iso("Base: Naive Random 70/30 (No Controls)", data_s1, res_s1, "Reference unstripped random split")

    # Control A only: ID stripping + numeric coercion (random 70/30)
    _add_iso(
        "Isolated Control 1: ID Stripping + Numeric Coercion Only",
        data_s2,
        res_s2,
        "Applied to Base without exact/distance dedup or shortcut removal",
    )

    # Control B only: Exact-fingerprint dedup GroupSplit on unstripped data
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

    # Control C only: True distance eps=0.01 clustering on unstripped data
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

    # Control D only: Shortcut removal only on Base random split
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

    # All controls combined (Stage 5)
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
    """Task 2: Iteratively ablate top TreeSHAP features on System A past tcp.flags/tcp.checksum until F1/PR-AUC drops."""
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

    # Step 0: Full Stage 4 feature set
    clf, base_f1, base_pr = _record(0, "None (Stage 4 Baseline)", 0.0, cur_X_tr, cur_X_te, cur_names)

    # Step 1: Drop tcp.flags & tcp.checksum zero-flag artifacts first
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

    # Iterative top-1 TreeSHAP feature ablation until F1 and PR-AUC meaningfully drop (or max_steps)
    step = len(rows)
    while len(cur_names) > 2 and step <= max_steps:
        shap_df, _, _ = compute_shap_for_rf(
            clf, cur_X_te, cur_names, max_shap_samples=max_shap_samples, random_state=random_state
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

        # Stop once we have clearly observed a substantial drop in both F1 and PR-AUC (after at least 8 steps)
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
    """Task 3: True Euclidean distance connected-component epsilon sweep."""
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

        # Exact 1-NN train-to-test Euclidean distance in standardized space
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="auto", n_jobs=-1)
        nn.fit(prep.X_train_scaled)
        d1, _ = nn.kneighbors(prep.X_test_scaled)
        d1 = d1[:, 0]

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
    """Save 300-DPI 2-panel plot of F1 (Val-Tuned) and PR-AUC vs. eps alongside chance baseline."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    configs = [
        (axes[0], "System A", "System A: Edge-IIoTset (IoT/IIoT)"),
        (axes[1], "System B", "System B: CIC MitM (Enterprise LAN)"),
    ]
    for ax, sys_name, title in configs:
        sub = df_sweep[df_sweep["System"] == sys_name].sort_values("eps")
        x = sub["eps"].values
        ax.plot(x, sub["RF_F1_ValTuned"], marker="o", linewidth=2.2, color="#1f5a99", label="RF F1 (Val-Tuned)")
        ax.plot(x, sub["RF_PR_AUC"], marker="s", linewidth=2.2, color="#c05621", label="RF PR-AUC")
        ax.plot(
            x,
            sub["Test_MitM_Pct"],
            linestyle="--",
            linewidth=1.6,
            color="#64748b",
            label="Chance Baseline (Test Prevalence)",
        )
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in x], fontsize=8.5)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title, fontsize=11, fontweight="bold")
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


def run_time_split_reconciliation(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    data_stage4: PreparedData,
    best_rf_template: RandomForestClassifier,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Task 3: Compute median_d, % test flows within d<=0.01, and prevalence for System B time split."""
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

    nn_time = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="auto", n_jobs=-1)
    nn_time.fit(prep_time.X_train_scaled)
    d_time, _ = nn_time.kneighbors(prep_time.X_test_scaled)
    d_time = d_time[:, 0]

    # Compare directly with Stage 4 true-distance eps=0.01 split
    res_s4 = fit_and_eval_with_val_threshold(
        data_stage4.X_train_raw, data_stage4.y_train, data_stage4.groups_train,
        data_stage4.X_test_raw, data_stage4.y_test,
        rf_template=best_rf_template, is_group_split=True, random_state=random_state,
    )
    nn_s4 = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="auto", n_jobs=-1)
    nn_s4.fit(data_stage4.X_train_scaled)
    d_s4, _ = nn_s4.kneighbors(data_stage4.X_test_scaled)
    d_s4 = d_s4[:, 0]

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
    """Run null baselines, supervised baselines, and ablations using unified best_rf + class counts."""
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

    # 1. Proposed Dual-Branch: Raw-Feature RF (exact unified best_rf)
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
    knn_pca = KNeighborsClassifier(n_neighbors=3).fit(data.X_train_pca, data.y_train)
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

    # 7. Supervised Baselines
    baselines = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", class_weight="balanced", probability=True, random_state=random_state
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
        probs = clf.predict_proba(data.X_test_scaled)[:, 1] if hasattr(clf, "predict_proba") else None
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
                **_base_meta(),
                "Notes": "",
            }
        )

    return pd.DataFrame(rows), stump_info


def run_stage4_5seed_cluster_bootstrap_v3(
    X_df: pd.DataFrame,
    y: np.ndarray,
    eps_groups: np.ndarray,
    best_rf_template: RandomForestClassifier,
    system_name: str,
    seeds: Tuple[int, ...] = (42, 101, 202, 303, 404),
    n_bootstrap: int = 5000,
) -> Dict[str, Any]:
    """Task 7: 5-seed strict Stage 4 evaluation + B=5000 eps-cluster paired bootstrap with Holm-Bonferroni."""
    df_clean, numeric_cols, categorical_cols = clean_and_coerce_features(X_df)

    competitor_names = [
        "Coupled PCA(16) + RF",
        "Decision Tree",
        "MLP (Neural Net)",
        "Gradient Boosting",
        "SVM (RBF)",
        "Logistic Regression",
        "Depth-1 Decision Stump",
    ]

    # Store per-seed sufficient statistics per unique eps-cluster for exact vectorized bootstrap
    seed_stats: List[Dict[str, Any]] = []
    per_seed_summary: List[Dict[str, Any]] = []

    for seed in seeds:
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

        # Best model: Dual-Branch Raw RF (unified config)
        rf = clone(best_rf_template)
        rf.set_params(random_state=seed)
        rf.fit(prep.X_train_raw, prep.y_train)
        rf_preds = rf.predict(prep.X_test_raw)
        rf_probs = rf.predict_proba(prep.X_test_raw)[:, 1]

        # Competitors trained on identical Stage 4 seed split
        comp_preds: Dict[str, np.ndarray] = {}

        rf_pca = clone(best_rf_template)
        rf_pca.set_params(random_state=seed)
        rf_pca.fit(prep.X_train_pca, prep.y_train)
        comp_preds["Coupled PCA(16) + RF"] = rf_pca.predict(prep.X_test_pca)

        dt = DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=seed)
        dt.fit(prep.X_train_scaled, prep.y_train)
        comp_preds["Decision Tree"] = dt.predict(prep.X_test_scaled)

        mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=400,
            early_stopping=True,
            random_state=seed,
        )
        mlp.fit(prep.X_train_scaled, prep.y_train)
        comp_preds["MLP (Neural Net)"] = mlp.predict(prep.X_test_scaled)

        gb = GradientBoostingClassifier(random_state=seed)
        gb.fit(prep.X_train_scaled, prep.y_train)
        comp_preds["Gradient Boosting"] = gb.predict(prep.X_test_scaled)

        # Fast RBF kernel approximation (Nystroem + LinearSVC) instead of O(N^2) exact RBF SVC
        n_nystroem = min(300, prep.X_train_scaled.shape[0])
        svm = make_pipeline(
            Nystroem(kernel="rbf", n_components=n_nystroem, random_state=seed),
            LinearSVC(class_weight="balanced", dual="auto", max_iter=2000, random_state=seed),
        )
        svm.fit(prep.X_train_scaled, prep.y_train)
        comp_preds["SVM (RBF)"] = svm.predict(prep.X_test_scaled)

        lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        lr.fit(prep.X_train_scaled, prep.y_train)
        comp_preds["Logistic Regression"] = lr.predict(prep.X_test_scaled)

        stump = DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=seed)
        stump.fit(prep.X_train_raw, prep.y_train)
        comp_preds["Depth-1 Decision Stump"] = stump.predict(prep.X_test_raw)

        # Precompute per-cluster TP/FP/FN vectors for this seed
        _, inv = np.unique(prep.groups_test, return_inverse=True)
        n_clusters = int(inv.max()) + 1
        y_pos = (prep.y_test == 1).astype(np.int64)

        def _cluster_tpfpfn(p_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            p_pos = (p_arr == 1).astype(np.int64)
            tp = np.bincount(inv, weights=(p_pos & y_pos), minlength=n_clusters).astype(np.float64)
            fp = np.bincount(inv, weights=(p_pos & (1 - y_pos)), minlength=n_clusters).astype(np.float64)
            fn = np.bincount(inv, weights=((1 - p_pos) & y_pos), minlength=n_clusters).astype(np.float64)
            return tp, fp, fn

        seed_entry: Dict[str, Any] = {
            "seed": int(seed),
            "n_test_clusters": n_clusters,
            "rf_tpfpfn": _cluster_tpfpfn(rf_preds),
            "comp_tpfpfn": {cname: _cluster_tpfpfn(comp_preds[cname]) for cname in competitor_names},
            "obs_f1_rf": float(f1_score(prep.y_test, rf_preds, zero_division=0)),
            "obs_f1_comp": {
                cname: float(f1_score(prep.y_test, comp_preds[cname], zero_division=0))
                for cname in competitor_names
            },
        }
        seed_stats.append(seed_entry)

        per_seed_summary.append(
            {
                "seed": int(seed),
                "n_test_rows": int(len(prep.y_test)),
                "n_test_eps_clusters": n_clusters,
                "test_mitm_pct": round(float(prep.y_test.mean()), 4),
                "rf_f1": round(seed_entry["obs_f1_rf"], 4),
                "rf_pr_auc": round(float(average_precision_score(prep.y_test, rf_probs)), 4),
                "competitor_f1": {k: round(v, 4) for k, v in seed_entry["obs_f1_comp"].items()},
            }
        )
        print(
            f"    [Task 7/{system_name}] Seed {seed} done "
            f"(RF F1={seed_entry['obs_f1_rf']:.4f}, clusters={n_clusters}).",
            flush=True,
        )

    # Vectorized B=5000 paired bootstrap resampled at the eps-cluster level across all 5 seeds
    t_b0 = time.perf_counter()
    rng = np.random.default_rng(42)
    chunk = 500
    deltas_by_comp = {cname: np.empty(n_bootstrap, dtype=np.float64) for cname in competitor_names}

    for start in range(0, n_bootstrap, chunk):
        end = min(start + chunk, n_bootstrap)
        m = end - start
        acc_delta = {cname: np.zeros(m, dtype=np.float64) for cname in competitor_names}

        for s_entry in seed_stats:
            G = s_entry["n_test_clusters"]
            probs_g = np.full(G, 1.0 / G, dtype=np.float64)
            counts = rng.multinomial(G, probs_g, size=m).astype(np.float64)

            tp_r, fp_r, fn_r = s_entry["rf_tpfpfn"]
            TP_r = counts @ tp_r
            FP_r = counts @ fp_r
            FN_r = counts @ fn_r
            den_r = 2.0 * TP_r + FP_r + FN_r
            f1_r = np.where(den_r > 0, (2.0 * TP_r) / den_r, 0.0)

            for cname in competitor_names:
                tp_c, fp_c, fn_c = s_entry["comp_tpfpfn"][cname]
                TP_c = counts @ tp_c
                FP_c = counts @ fp_c
                FN_c = counts @ fn_c
                den_c = 2.0 * TP_c + FP_c + FN_c
                f1_c = np.where(den_c > 0, (2.0 * TP_c) / den_c, 0.0)
                acc_delta[cname] += (f1_r - f1_c)

        for cname in competitor_names:
            deltas_by_comp[cname][start:end] = acc_delta[cname] / len(seed_stats)

    p_resolution_floor = 1.0 / (n_bootstrap + 1.0)
    comparisons_out: Dict[str, Any] = {}
    raw_pvals: List[float] = []
    keys_order: List[str] = []

    mean_obs_rf = float(np.mean([s["obs_f1_rf"] for s in seed_stats]))
    for cname in competitor_names:
        mean_obs_comp = float(np.mean([s["obs_f1_comp"][cname] for s in seed_stats]))
        obs_delta = mean_obs_rf - mean_obs_comp
        d_boot = deltas_by_comp[cname]
        ci_lo = float(np.percentile(d_boot, 2.5))
        ci_hi = float(np.percentile(d_boot, 97.5))

        n_le_0 = int(np.sum(d_boot <= 0.0))
        n_ge_0 = int(np.sum(d_boot >= 0.0))
        # Exact two-sided Monte Carlo p-value with +1/(B+1) resolution floor
        p_raw = min(1.0, (2.0 * min(n_le_0, n_ge_0) + 1.0) / (n_bootstrap + 1.0))
        at_floor = bool(min(n_le_0, n_ge_0) == 0)

        key = f"Dual_Branch_RF_vs_{cname}"
        keys_order.append(key)
        raw_pvals.append(p_raw)
        comparisons_out[key] = {
            "mean_f1_dual_branch_rf": round(mean_obs_rf, 4),
            "mean_f1_competitor": round(mean_obs_comp, 4),
            "mean_delta_f1": round(obs_delta, 4),
            "delta_f1_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "p_raw": round(float(p_raw), 6),
            "p_raw_at_resolution_floor": at_floor,
            "p_raw_reporting_string": (
                f"p < {p_resolution_floor:.4g} (0/{n_bootstrap} sign flips)"
                if at_floor
                else f"p = {p_raw:.6f}"
            ),
        }

    reject, p_holm, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")
    for key, adj_p, is_sig in zip(keys_order, p_holm, reject):
        comparisons_out[key]["p_holm"] = round(float(adj_p), 6)
        comparisons_out[key]["significant_holm_0.05"] = bool(is_sig)
        if comparisons_out[key]["p_raw_at_resolution_floor"]:
            comparisons_out[key]["p_holm_note"] = (
                f"Bounded by Monte Carlo resolution floor (B={n_bootstrap}); "
                f"adjusted upper bound p_holm <= {float(adj_p):.6f}"
            )

    print(
        f"    [Task 7/{system_name}] Vectorized B={n_bootstrap} cluster bootstrap finished in "
        f"{time.perf_counter() - t_b0:.2f}s.",
        flush=True,
    )
    return {
        "system": system_name,
        "split_stage": "Stage 4: True Euclidean distance eps=0.01 connected-component clusters",
        "svm_implementation": "Nystroem(kernel='rbf', n_components=300) + LinearSVC",
        "seeds": list(seeds),
        "n_bootstrap": int(n_bootstrap),
        "p_resolution_floor": round(p_resolution_floor, 6),
        "per_seed_stage4_summary": per_seed_summary,
        "comparisons": comparisons_out,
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

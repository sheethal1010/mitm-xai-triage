"""Branch 2: Unified GroupKFold-tuned Random Forest, stratified TreeExplainer SHAP, and SOC Triage Cards."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedShuffleSplit
from sklearn.neighbors import NearestNeighbors


PLAYBOOK_MAP = {
    ("System A", 1): (
        "Correlate alert timestamp in SIEM/gateway logs to identify and isolate the affected "
        "IoT/IIoT node, inspect MQTT/Modbus broker logs, and enforce static ARP/DNS entries."
    ),
    ("System A", 0): "Log as benign IoT telemetry; no containment action required.",
    ("System B", 1): (
        "Correlate alert timestamp in SIEM/switch CAM table to identify and isolate the spoofing "
        "host, enable Dynamic ARP Inspection (DAI), and clear poisoned ARP caches."
    ),
    ("System B", 0): "Log as normal smart-home IoT LAN (UNSW/CIC MitM) flow; close alert.",
    ("System C", 1): (
        "Correlate alert timestamp with IoT gateway DHCP/ARP tables to isolate spoofing IoT device, "
        "enable Dynamic ARP Inspection (DAI), and verify internal DNS resolver integrity."
    ),
    ("System C", 0): "Log as benign IoT testbed traffic; close alert.",
    ("System D", 1): (
        "Correlate alert timestamp in SIEM/firewall logs to isolate offending endpoint, verify "
        "TLS/DNS integrity, enable DAI on access ports, and flush local ARP caches."
    ),
    ("System D", 0): "Log as benign network flow; close alert.",
    ("System E", 1): (
        "Correlate alert timestamp with switch CAM/DHCP snooping table to locate the active MAC "
        "(accounting for MAC rotation), enforce DAI/port security, and flush poisoned ARP/DNS caches."
    ),
    ("System E", 0): "Log as benign lab network telemetry; close alert.",
}


def _extract_positive_shap(shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions into 2D array (n_samples, n_features) for class 1."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1], dtype=np.float64)
    arr = np.asarray(shap_values, dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def extract_rf_hyperparameters(rf: RandomForestClassifier) -> Dict[str, Any]:
    """Extract exact Random Forest hyperparameters for reproducibility logging."""
    params = rf.get_params()
    return {
        "n_estimators": int(params["n_estimators"]),
        "max_depth": None if params["max_depth"] is None else int(params["max_depth"]),
        "min_samples_leaf": int(params["min_samples_leaf"]),
        "min_samples_split": int(params["min_samples_split"]),
        "max_features": params["max_features"],
        "class_weight": params["class_weight"],
        "random_state": params["random_state"],
    }


def tune_rf_with_groupkfold(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    random_state: int = 42,
    fast_mode: bool = False,
) -> Tuple[RandomForestClassifier, float]:
    """Tune Random Forest once via GroupKFold GridSearchCV; return fitted best_rf & CV F1."""
    if fast_mode:
        param_grid = {
            "n_estimators": [100],
            "max_depth": [10, 16, 20],
        }
        max_cv_splits = 3
    else:
        param_grid = {
            "n_estimators": [100, 150],
            "max_depth": [10, 20, None],
        }
        max_cv_splits = 5
    base_rf = RandomForestClassifier(
        class_weight="balanced",
        random_state=random_state,
        n_jobs=2 if os.name == "nt" else -1,
    )
    n_splits = min(max_cv_splits, max(2, len(np.unique(groups_train))))
    gkf = GroupKFold(n_splits=n_splits)
    grid = GridSearchCV(
        base_rf,
        param_grid=param_grid,
        cv=gkf,
        scoring="f1",
        n_jobs=1,  # base_rf already uses n_jobs=-1 threads; avoids nested loky process bloat
    )
    grid.fit(X_train_raw, y_train, groups=groups_train)
    return grid.best_estimator_, float(grid.best_score_)


def compute_shap_for_rf(
    rf_model: RandomForestClassifier,
    X_test_raw: np.ndarray,
    feature_names: List[str],
    max_shap_samples: int = 500,
    random_state: int = 42,
    y_test: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Compute raw-feature TreeExplainer SHAP values on a stratified subsample (capped at 500)."""
    n_total = len(X_test_raw)
    n_eval = min(max_shap_samples, n_total)
    if n_eval >= n_total:
        shap_idx = np.arange(n_total, dtype=int)
    elif y_test is not None and len(np.unique(y_test)) == 2 and min(np.bincount(y_test.astype(int))) >= 2:
        try:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=n_eval, random_state=random_state)
            _, shap_idx = next(sss.split(X_test_raw, y_test))
            shap_idx = np.sort(shap_idx)
        except ValueError:
            rng = np.random.default_rng(random_state)
            shap_idx = np.sort(rng.choice(n_total, size=n_eval, replace=False))
    else:
        rng = np.random.default_rng(random_state)
        shap_idx = np.sort(rng.choice(n_total, size=n_eval, replace=False))

    X_shap = X_test_raw[shap_idx]

    explainer = shap.TreeExplainer(rf_model)
    raw_shap = explainer.shap_values(X_shap, check_additivity=False)
    shap_pos = _extract_positive_shap(raw_shap)

    mean_abs_shap = np.abs(shap_pos).mean(axis=0)
    shap_df = (
        pd.DataFrame({"Feature": feature_names, "Mean_Abs_SHAP": mean_abs_shap})
        .sort_values("Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    return shap_df, shap_pos, shap_idx


def train_and_explain_rf(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    feature_names: List[str],
    groups_train: np.ndarray,
    max_shap_samples: int = 500,
    random_state: int = 42,
    rf_template: RandomForestClassifier | None = None,
    y_test: Optional[np.ndarray] = None,
) -> Tuple[RandomForestClassifier, pd.DataFrame, np.ndarray, np.ndarray]:
    """Fit unified RF (or tune via GroupKFold if no template provided) and compute stratified SHAP."""
    if rf_template is not None:
        best_rf = clone(rf_template)
        best_rf.fit(X_train_raw, y_train)
    else:
        best_rf, _ = tune_rf_with_groupkfold(
            X_train_raw, y_train, groups_train, random_state=random_state
        )

    shap_df, shap_pos, shap_idx = compute_shap_for_rf(
        best_rf,
        X_test_raw,
        feature_names,
        max_shap_samples=max_shap_samples,
        random_state=random_state,
        y_test=y_test,
    )
    return best_rf, shap_df, shap_pos, shap_idx


def generate_triage_card(
    system_name: str,
    rf_model: RandomForestClassifier,
    nn_index: NearestNeighbors,
    X_test_raw: np.ndarray,
    X_test_pca: np.ndarray,
    y_test: np.ndarray,
    y_train: np.ndarray,
    shap_pos: np.ndarray,
    shap_idx: np.ndarray,
    feature_names: List[str],
    split_description: str = "Stage 4: True Euclidean distance epsilon-clustered split (eps=0.01)",
) -> Dict[str, Any]:
    """Generate a concrete SOC Triage Card for a held-out true-positive MitM alert."""
    preds = rf_model.predict(X_test_raw[shap_idx])
    probs = rf_model.predict_proba(X_test_raw[shap_idx])[:, 1]
    true_labels = y_test[shap_idx]

    tp_positions = np.where((true_labels == 1) & (preds == 1))[0]
    local_pos = int(tp_positions[0]) if len(tp_positions) > 0 else 0
    test_idx = int(shap_idx[local_pos])

    dists, nbrs = nn_index.kneighbors(X_test_pca[test_idx : test_idx + 1], n_neighbors=3)
    retrieved_cases = []
    for rank, (d, nid) in enumerate(zip(dists[0], nbrs[0]), start=1):
        lbl = int(y_train[nid])
        retrieved_cases.append(
            {
                "rank": rank,
                "historical_alert_id": f"{system_name.replace(' ', '_')}_HIST_{int(nid)}",
                "historical_label": "MitM" if lbl == 1 else "Normal",
                "euclidean_distance": round(float(d), 4),
            }
        )

    sample_shap = shap_pos[local_pos]
    top_feat_idx = np.argsort(np.abs(sample_shap))[::-1][:3]
    top_drivers = [
        {
            "feature": feature_names[i],
            "feature_value": round(float(X_test_raw[test_idx, i]), 4),
            "shap_contribution": round(float(sample_shap[i]), 4),
        }
        for i in top_feat_idx
    ]

    pred_label = int(preds[local_pos])
    playbook = PLAYBOOK_MAP.get(
        (system_name, pred_label),
        PLAYBOOK_MAP[("System B", pred_label)],
    )
    return {
        "system": system_name,
        "split_provenance": split_description,
        "test_alert_index": test_idx,
        "true_label": "MitM" if int(true_labels[local_pos]) == 1 else "Normal",
        "predicted_label": "MitM" if pred_label == 1 else "Normal",
        "rf_mitm_confidence": round(float(probs[local_pos]), 4),
        "top_3_similar_historical_incidents": retrieved_cases,
        "top_3_raw_feature_shap_drivers": top_drivers,
        "recommended_soc_playbook": playbook,
    }

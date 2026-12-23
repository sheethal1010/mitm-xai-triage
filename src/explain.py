"""Branch 2: Raw-feature Random Forest classification, TreeExplainer SHAP, and SOC Triage Cards."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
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
    ("System B", 0): "Log as normal enterprise LAN flow; close alert.",
}


def _extract_positive_shap(shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions into 2D array (n_samples, n_features) for class 1."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1], dtype=np.float64)
    arr = np.asarray(shap_values, dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def train_and_explain_rf(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    feature_names: List[str],
    groups_train: np.ndarray,
    max_shap_samples: int = 400,
    random_state: int = 42,
) -> Tuple[RandomForestClassifier, pd.DataFrame, np.ndarray, np.ndarray]:
    """Train Random Forest on raw named features with GroupKFold CV and compute raw-feature SHAP."""
    param_grid = {
        "n_estimators": [100, 150],
        "max_depth": [10, 20, None],
    }
    base_rf = RandomForestClassifier(
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    gkf = GroupKFold(n_splits=5)
    grid = GridSearchCV(
        base_rf,
        param_grid=param_grid,
        cv=gkf,
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(X_train_raw, y_train, groups=groups_train)
    best_rf: RandomForestClassifier = grid.best_estimator_

    # Compute SHAP on a deterministic subsample of X_test_raw for speed and reproducibility
    rng = np.random.default_rng(random_state)
    n_eval = min(max_shap_samples, len(X_test_raw))
    shap_idx = np.sort(rng.choice(len(X_test_raw), size=n_eval, replace=False))
    X_shap = X_test_raw[shap_idx]

    explainer = shap.TreeExplainer(best_rf)
    raw_shap = explainer.shap_values(X_shap, check_additivity=False)
    shap_pos = _extract_positive_shap(raw_shap)

    mean_abs_shap = np.abs(shap_pos).mean(axis=0)
    shap_df = (
        pd.DataFrame({"Feature": feature_names, "Mean_Abs_SHAP": mean_abs_shap})
        .sort_values("Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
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
    split_description: str = "Stage 4: Near-duplicate epsilon-clustered GroupShuffleSplit (eps=0.01)",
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
    return {
        "system": system_name,
        "split_provenance": split_description,
        "test_alert_index": test_idx,
        "true_label": "MitM" if int(true_labels[local_pos]) == 1 else "Normal",
        "predicted_label": "MitM" if pred_label == 1 else "Normal",
        "rf_mitm_confidence": round(float(probs[local_pos]), 4),
        "top_3_similar_historical_incidents": retrieved_cases,
        "top_3_raw_feature_shap_drivers": top_drivers,
        "recommended_soc_playbook": PLAYBOOK_MAP[(system_name, pred_label)],
    }

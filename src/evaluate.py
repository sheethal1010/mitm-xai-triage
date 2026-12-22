"""Baselines, ablation study, GroupKFold 95% CIs, McNemar test, and 300-DPI IEEE plots."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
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
from statsmodels.stats.contingency_tables import mcnemar

from .preprocess import PreparedData
from .retrieval import SklearnAutoencoder, evaluate_retrieval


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


def run_mcnemar_test(preds_a: np.ndarray, preds_b: np.ndarray, y_true: np.ndarray) -> float:
    """Exact McNemar p-value comparing two classifiers on identical test samples."""
    ca = preds_a == y_true
    cb = preds_b == y_true
    table = [
        [int(np.sum(ca & cb)), int(np.sum(ca & ~cb))],
        [int(np.sum(~ca & cb)), int(np.sum(~ca & ~cb))],
    ]
    res = mcnemar(table, exact=True)
    return float(res.pvalue)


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


def run_baselines_and_ablation(
    data: PreparedData,
    best_rf: RandomForestClassifier,
    system_name: str,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Run all standard ML baselines, Autoencoder+k-NN, ablation variants, and McNemar tests."""
    rows: List[Dict] = []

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
        }
    )

    # 3. Ablation: Coupled PCA + RF (shows why decoupling beats PCA+RF)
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
        }
    )

    # 5. Ablation: Autoencoder(16) + k-NN
    ae = SklearnAutoencoder(latent_dim=min(16, data.X_train_scaled.shape[1]), random_state=random_state)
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
        }
    )

    # 6. Standard Supervised Baselines (on scaled raw features)
    baselines = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        "SVM (RBF)": SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "MLP (Neural Net)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=random_state),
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
            }
        )

    mcnemar_pvals = {
        "RF_vs_LR_p": run_mcnemar_test(rf_preds, baseline_preds["Logistic Regression"], data.y_test),
        "RF_vs_SVM_p": run_mcnemar_test(rf_preds, baseline_preds["SVM (RBF)"], data.y_test),
        "PCA_kNN_vs_LR_p": run_mcnemar_test(knn_preds, baseline_preds["Logistic Regression"], data.y_test),
    }

    return pd.DataFrame(rows), mcnemar_pvals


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
    cols = [c for c in latency_df.columns if c != "Index Size"]
    colors = ["#c53030", "#1f5a99"]
    markers = ["o", "s"]

    for col, color, marker in zip(cols, colors, markers):
        ax.plot(x, latency_df[col], marker=marker, linewidth=2.0, markersize=5.5, label=col, color=color)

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

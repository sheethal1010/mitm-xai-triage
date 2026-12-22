"""Single-command reproduction script generating all paper tables and 300-DPI figures."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Prevent OpenBLAS/OpenMP thread-pool memory exhaustion on Windows when combining
# scikit-learn (joblib/OpenBLAS) with FAISS HNSW in the same process.
if os.name == "nt":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd

from src.data_loader import (
    generate_synthetic_system,
    load_system_a_edge_iiot,
    load_system_b_cic_mitm,
)
from src.evaluate import (
    group_kfold_ci,
    plot_latency_scaling,
    plot_shap_comparison,
    run_baselines_and_ablation,
)
from src.explain import generate_triage_card, train_and_explain_rf
from src.preprocess import group_aware_split_and_transform
from src.retrieval import benchmark_latency, evaluate_retrieval


def run_pipeline(synthetic_test: bool = False, out_dir: Path = Path("results")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if synthetic_test:
        print("[MODE] Running offline synthetic smoke test...")
        datasets = [
            generate_synthetic_system("System A", n_samples=2000, random_state=42),
            generate_synthetic_system("System B", n_samples=2400, random_state=43),
        ]
        index_sizes = (1000, 5000, 10000, 25000)
    else:
        print("[MODE] Running full reproduction on Edge-IIoTset (System A) & CIC MitM (System B)...")
        datasets = [
            load_system_a_edge_iiot(normal_per_file=1200, random_state=42),
            load_system_b_cic_mitm(random_state=42),
        ]
        index_sizes = (1000, 5000, 10000, 25000, 50000, 75000, 100000)

    table2_rows = []
    table3_rows = []
    table4_frames = []
    shap_tables = {}
    triage_cards = []
    mcnemar_summary = {}
    latency_source = None

    for X_df, y, meta in datasets:
        sys_name = meta["system"]
        print(f"\n{'='*60}\nProcessing {sys_name}: {meta['dataset']}\n{'='*60}")

        data = group_aware_split_and_transform(X_df, y, test_size=0.30, n_pca=16, random_state=42)
        if data.zero_overlap_warnings:
            print(f"[WARNING] Zero-overlap features detected in {sys_name}: {data.zero_overlap_warnings}")

        # Branch 1: PCA(16) + k-NN Retrieval
        ret_metrics, nn_index, _, _ = evaluate_retrieval(
            data.X_train_pca, data.y_train, data.X_test_pca, data.y_test, k_list=(1, 3, 5)
        )

        # Branch 2: Raw-Feature RF + SHAP
        best_rf, shap_df, shap_pos, shap_idx = train_and_explain_rf(
            data.X_train_raw,
            data.y_train,
            data.X_test_raw,
            data.feature_names,
            data.groups_train,
            max_shap_samples=300 if synthetic_test else 500,
            random_state=42,
        )
        shap_tables[sys_name] = shap_df

        # Leak-free 5-fold GroupKFold 95% CI on Raw-Feature RF
        cv_f1, ci_lo, ci_hi = group_kfold_ci(
            best_rf, data.X_train_raw, data.y_train, data.groups_train, n_splits=5
        )

        # Baselines, Ablation & McNemar
        df_base, pvals = run_baselines_and_ablation(data, best_rf, sys_name, random_state=42)
        table4_frames.append(df_base)
        mcnemar_summary[sys_name] = pvals

        # Triage Card Case Study
        card = generate_triage_card(
            sys_name,
            best_rf,
            nn_index,
            data.X_test_raw,
            data.X_test_pca,
            data.y_test,
            data.y_train,
            shap_pos,
            shap_idx,
            data.feature_names,
        )
        triage_cards.append(card)

        # Collect Table II (Dataset Summary)
        table2_rows.append(
            {
                "System": sys_name,
                "Dataset": meta["dataset"],
                "Network_Type": meta["network_type"],
                "Attack_Types": meta["attack_types"],
                "Total_Rows": meta["raw_total_rows"],
                "Unique_Groups": data.n_unique_groups,
                "Train_Rows": len(data.y_train),
                "Test_Rows": len(data.y_test),
                "Test_MitM": int((data.y_test == 1).sum()),
                "Test_Benign": int((data.y_test == 0).sum()),
                "Clean_Features": len(data.feature_names),
                "PCA_Variance_Retained": round(data.pca_explained_variance, 4),
            }
        )

        # Collect Table III (Primary Retrieval + Classification Metrics)
        rf_row = df_base[df_base["Method"].str.contains("Dual-Branch RF")].iloc[0]
        table3_rows.append(
            {
                "System": sys_name,
                "Precision@1": round(ret_metrics["Precision@1"], 4),
                "Precision@3": round(ret_metrics["Precision@3"], 4),
                "MRR": round(ret_metrics["MRR"], 4),
                "RF_Accuracy": round(float(rf_row["Accuracy"]), 4),
                "RF_Precision": round(float(rf_row["Precision"]), 4),
                "RF_Recall": round(float(rf_row["Recall"]), 4),
                "RF_F1": round(float(rf_row["F1"]), 4),
                "RF_PR_AUC": round(float(rf_row["PR_AUC"]), 4),
                "GroupKFold_F1_Mean": round(cv_f1, 4),
                "GroupKFold_F1_95CI": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            }
        )

        if sys_name == "System B":
            latency_source = data.X_train_pca

    # Save all CSVs and JSON
    pd.DataFrame(table2_rows).to_csv(out_dir / "table2_datasets.csv", index=False)
    pd.DataFrame(table3_rows).to_csv(out_dir / "table3_retrieval_classification.csv", index=False)
    pd.concat(table4_frames, ignore_index=True).to_csv(
        out_dir / "table4_baselines_ablation.csv", index=False
    )

    shap_combined = pd.concat(
        [
            shap_tables["System A"].head(10).assign(System="System A"),
            shap_tables["System B"].head(10).assign(System="System B"),
        ],
        ignore_index=True,
    )
    shap_combined.to_csv(out_dir / "table5_shap_top10.csv", index=False)

    with open(out_dir / "mcnemar_pvalues.json", "w", encoding="utf-8") as f:
        json.dump(mcnemar_summary, f, indent=2)
    with open(out_dir / "triage_case_study.json", "w", encoding="utf-8") as f:
        json.dump(triage_cards, f, indent=2)

    # Latency benchmark & Figures
    latency_df = benchmark_latency(latency_source, index_sizes=index_sizes, k=3)
    latency_df.to_csv(out_dir / "latency_benchmark.csv", index=False)

    plot_shap_comparison(
        shap_tables["System A"],
        shap_tables["System B"],
        out_dir / "fig2_shap_comparison.png",
    )
    plot_latency_scaling(latency_df, out_dir / "fig3_latency_scaling.png")

    print(f"\n[DONE] All tables and 300-DPI figures saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce MITM XAI Incident Triage experiments.")
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run fast offline verification on synthetic data without downloading Kaggle datasets.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_pipeline(synthetic_test=args.synthetic_test, out_dir=args.out_dir)

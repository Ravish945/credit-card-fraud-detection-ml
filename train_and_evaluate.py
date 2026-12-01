"""
Main Training, Benchmarking, and Evaluation Pipeline for PBL-11
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend

import json
import time
from pathlib import Path
import joblib
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    IsolationForest,
    HistGradientBoostingClassifier
)

from src.data_loader import load_credit_card_data, get_data_summary
from src.preprocess import FraudDataPreprocessor, apply_smote, apply_undersampling
from src.evaluate import (
    evaluate_classifier,
    plot_confusion_matrices,
    plot_curves,
    generate_comparison_table
)

# Safe XGBoost import
HAS_XGBOOST = False
try:
    from xgboost import XGBClassifier
    _test = XGBClassifier()
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False



def run_pipeline():
    print("=" * 70)
    print("🚀 CREDIT CARD FRAUD DETECTION: PBL-11 ML PIPELINE")
    print("=" * 70)

    # 1. Load Data
    print("\n[Step 1/5] Loading raw transaction dataset...")
    df = load_credit_card_data("data/creditcard.csv")
    summary = get_data_summary(df)
    print(f"  • Total Transactions: {summary['total_records']:,}")
    print(f"  • Legitimate Transactions: {summary['legit_count']:,} ({100 - summary['fraud_percentage']:.3f}%)")
    print(f"  • Fraudulent Transactions: {summary['fraud_count']:,} ({summary['fraud_percentage']:.3f}%)")
    print(f"  • Missing Values: {summary['missing_values']}")

    # 2. Preprocessing & Data Partitioning
    print("\n[Step 2/5] Preprocessing and Stratified Splitting (80% Train, 20% Holdout Test)...")
    preprocessor = FraudDataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.fit_transform_split(df, test_size=0.20, random_state=42)
    preprocessor.save("models/preprocessor.joblib")
    print(f"  • Training Samples: {len(X_train):,} (Frauds: {y_train.sum()})")
    print(f"  • Testing Samples:  {len(X_test):,} (Frauds: {y_test.sum()})")

    # 3. Create Resampled Training Variants
    print("\n[Step 3/5] Generating Resampled Training Variants...")
    print("  • Applying SMOTE oversampling...")
    X_train_smote, y_train_smote = apply_smote(X_train, y_train, random_state=42)
    print(f"    -> SMOTE Balanced Training Size: {len(X_train_smote):,} (50% Fraud / 50% Legit)")

    print("  • Applying Random Under-Sampling (RUS)...")
    X_train_rus, y_train_rus = apply_undersampling(X_train, y_train, random_state=42)
    print(f"    -> RUS Training Size: {len(X_train_rus):,} (50% Fraud / 50% Legit)")

    # Calculate scale_pos_weight for Cost-Sensitive XGBoost
    scale_pos = (len(y_train) - y_train.sum()) / y_train.sum()
    print(f"  • Calculated scale_pos_weight for XGBoost: {scale_pos:.1f}")

    # 4. Model Training & Benchmarking
    print("\n[Step 4/5] Training Benchmark Models...")
    experiments = [
        {
            "name": "Logistic Regression (Standard)",
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "X_tr": X_train,
            "y_tr": y_train,
            "is_anomaly": False
        },
        {
            "name": "Logistic Regression (SMOTE)",
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "X_tr": X_train_smote,
            "y_tr": y_train_smote,
            "is_anomaly": False
        },
        {
            "name": "Logistic Regression (RUS)",
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "X_tr": X_train_rus,
            "y_tr": y_train_rus,
            "is_anomaly": False
        },
        {
            "name": "Logistic Regression (Cost-Weighted)",
            "model": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
            "X_tr": X_train,
            "y_tr": y_train,
            "is_anomaly": False
        },
        {
            "name": "Random Forest (Balanced Subsample)",
            "model": RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1
            ),
            "X_tr": X_train,
            "y_tr": y_train,
            "is_anomaly": False
        },
        {
            "name": "XGBoost (Cost-Sensitive)" if HAS_XGBOOST else "HistGradientBoosting (Cost-Sensitive)",
            "model": XGBClassifier(
                n_estimators=120,
                max_depth=5,
                learning_rate=0.08,
                scale_pos_weight=scale_pos,
                eval_metric="logloss",
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            ) if HAS_XGBOOST else HistGradientBoostingClassifier(
                max_iter=120,
                max_depth=5,
                learning_rate=0.08,
                class_weight="balanced",
                random_state=42
            ),
            "X_tr": X_train,
            "y_tr": y_train,
            "is_anomaly": False
        },
        {
            "name": "Isolation Forest (Anomaly Detection)",
            "model": IsolationForest(
                contamination=0.00173,
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            ),
            "X_tr": X_train,
            "y_tr": y_train,
            "is_anomaly": True
        }
    ]

    results = []
    best_pr_auc = -1.0
    best_model_info = None
    best_res = None

    for exp in experiments:
        name = exp["name"]
        model = exp["model"]
        print(f"\n  ▶ Training: {name} ...", end=" ", flush=True)
        t0 = time.time()
        if exp["is_anomaly"]:
            model.fit(exp["X_tr"])
        else:
            model.fit(exp["X_tr"], exp["y_tr"])
        t1 = time.time()
        print(f"Done in {t1 - t0:.2f}s")

        # Evaluate on test set
        res = evaluate_classifier(name, model, X_test, y_test, is_anomaly_detector=exp["is_anomaly"])
        print(f"    Precision: {res['precision']:.4f} | Recall: {res['recall']:.4f} | F1: {res['f1_score']:.4f} | PR-AUC: {res['pr_auc']:.4f}")
        results.append(res)

        if not exp["is_anomaly"] and res["pr_auc"] > best_pr_auc:
            best_pr_auc = res["pr_auc"]
            best_model_info = (name, model)
            best_res = res

    # 5. Save Artifacts, Plots & Reports
    print("\n[Step 5/5] Generating Visualizations and Academic Reports...")
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)

    # Save best model
    best_name, best_model = best_model_info
    joblib.dump(best_model, "models/best_model.joblib")
    with open("models/model_metadata.json", "w") as f:
        json.dump({
            "best_model_name": best_name,
            "best_pr_auc": float(best_pr_auc),
            "best_recall": float(best_res["recall"]),
            "best_precision": float(best_res["precision"]),
            "best_f1_score": float(best_res["f1_score"]),
            "best_roc_auc": float(best_res["roc_auc"]),
            "confusion_matrix": {
                "tn": int(best_res["true_negatives"]),
                "fp": int(best_res["false_positives"]),
                "fn": int(best_res["false_negatives"]),
                "tp": int(best_res["true_positives"]),
            },
            "features": preprocessor.feature_names
        }, f, indent=4)
    print(f"  • Best Model Saved: {best_name} (PR-AUC: {best_pr_auc:.4f}) -> models/best_model.joblib")

    # Generate comparison table
    comp_df = generate_comparison_table(results)
    comp_df.to_csv("reports/model_comparison.csv", index=False)
    print("\n" + "=" * 70)
    print("📊 BENCHMARK COMPARISON TABLE:")
    print("=" * 70)
    print(comp_df.to_string(index=False))

    # Generate Confusion Matrices Plot
    plot_confusion_matrices(results, "reports/figures/confusion_matrices.png")
    print("  • Saved: reports/figures/confusion_matrices.png")

    # Generate PR and ROC Curves
    plot_curves(results, y_test, "reports/figures/pr_curves.png", "reports/figures/roc_curves.png")
    print("  • Saved: reports/figures/pr_curves.png")
    print("  • Saved: reports/figures/roc_curves.png")

    # Feature Importance (if best model is tree-based)
    if hasattr(best_model, "feature_importances_"):
        plt.figure(figsize=(10, 6))
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]
        features = [preprocessor.feature_names[i] for i in indices]
        plt.barh(range(len(indices)), importances[indices][::-1], align="center", color="#1f77b4")
        plt.yticks(range(len(indices)), features[::-1])
        plt.xlabel("Relative Feature Importance")
        plt.title(f"Top 15 Predictive Features ({best_name})")
        plt.tight_layout()
        plt.savefig("reports/figures/feature_importance.png", dpi=300)
        plt.close()
        print("  • Saved: reports/figures/feature_importance.png")

    print("\n✅ Pipeline executed successfully! All models and reports are ready.")


if __name__ == "__main__":
    run_pipeline()

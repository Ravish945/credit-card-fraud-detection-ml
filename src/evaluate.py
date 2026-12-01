"""
Model Evaluation and Metric Visualization Module for Imbalanced Fraud Detection
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend to prevent macOS GUI threading crash

from pathlib import Path
from typing import Dict, Any, List
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve
)


def evaluate_classifier(
    name: str,
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    is_anomaly_detector: bool = False
) -> Dict[str, Any]:
    """Computes all key fraud evaluation metrics."""
    if is_anomaly_detector:
        # Isolation Forest outputs 1 for inlier, -1 for outlier
        raw_preds = model.predict(X_test)
        y_pred = np.where(raw_preds == -1, 1, 0)
        # Decision function: lower values mean more anomalous
        scores = -model.decision_function(X_test)
        # Min-max scale scores to [0, 1] for PR-AUC/ROC-AUC
        y_prob = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    else:
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_test)
            y_prob = 1 / (1 + np.exp(-scores))
        else:
            y_prob = y_pred

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "model_name": name,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "y_pred": y_pred,
        "y_prob": y_prob
    }


def plot_confusion_matrices(results: List[Dict[str, Any]], output_path: str = "reports/figures/confusion_matrices.png"):
    """Plots side-by-side heatmaps of confusion matrices."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        cm = np.array([
            [res["true_negatives"], res["false_positives"]],
            [res["false_negatives"], res["true_positives"]]
        ])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred Legit", "Pred Fraud"],
            yticklabels=["Actual Legit", "Actual Fraud"]
        )
        ax.set_title(f"{res['model_name']}\n(Recall: {res['recall']:.2f}, F1: {res['f1_score']:.2f})")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_curves(
    results: List[Dict[str, Any]],
    y_test: pd.Series,
    output_pr_path: str = "reports/figures/pr_curves.png",
    output_roc_path: str = "reports/figures/roc_curves.png"
):
    """Plots and saves Precision-Recall and ROC curves."""
    Path(output_pr_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_roc_path).parent.mkdir(parents=True, exist_ok=True)

    # 1. Precision-Recall Curve
    plt.figure(figsize=(8, 6))
    for res in results:
        prec, rec, _ = precision_recall_curve(y_test, res["y_prob"])
        plt.plot(rec, prec, label=f"{res['model_name']} (PR-AUC = {res['pr_auc']:.3f})")

    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Critical for Imbalanced Data)")
    plt.legend(loc="lower left")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_pr_path, dpi=300)
    plt.close()

    # 2. ROC Curve
    plt.figure(figsize=(8, 6))
    for res in results:
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        plt.plot(fpr, tpr, label=f"{res['model_name']} (ROC-AUC = {res['roc_auc']:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Chance (0.50)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_roc_path, dpi=300)
    plt.close()


def generate_comparison_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Creates a formatted metrics comparison DataFrame."""
    rows = []
    for r in results:
        rows.append({
            "Model Name": r["model_name"],
            "Accuracy": f"{r['accuracy']:.4f}",
            "Precision": f"{r['precision']:.4f}",
            "Recall (Catch Rate)": f"{r['recall']:.4f}",
            "F1-Score": f"{r['f1_score']:.4f}",
            "PR-AUC": f"{r['pr_auc']:.4f}",
            "ROC-AUC": f"{r['roc_auc']:.4f}",
            "Caught Frauds (TP)": f"{r['true_positives']} / {r['true_positives'] + r['false_negatives']}",
            "False Alarms (FP)": r["false_positives"]
        })
    return pd.DataFrame(rows)

"""
Generate all figures and charts for the Academic PBL Project Report
Exact styling matching the university sample report format.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import joblib

# Set clean aesthetic matching the university sample report
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10

Path("reports/figures").mkdir(parents=True, exist_ok=True)

# 1. Load Data
print("Loading data for report charts...")
df = pd.read_csv("data/creditcard.csv")

# Figure 2: Class distribution
plt.figure(figsize=(7, 4.5))
classes = ["0 (Legitimate)", "1 (Fraudulent)"]
counts = [284315, 492]
colors = ["#1f77b4", "#ff7f0e"]
bars = plt.bar(classes, counts, color=colors, width=0.55, edgecolor="black", linewidth=0.8)
plt.ylabel("Number of Transactions (Log Scale)")
plt.yscale("log")
plt.title("Transaction Class Distribution (Extreme Imbalance: 0.17% Fraud)")
for bar, count in zip(bars, counts):
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval * 1.5, f"{count:,}\n({count/284807*100:.2f}%)", ha="center", va="bottom", fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/class_distribution.png", dpi=300)
plt.close()
print("Saved reports/figures/class_distribution.png")

# Figure 3: Amount distribution by Fraud status
plt.figure(figsize=(8, 4.5))
sns.boxplot(x="Class", y="Amount", data=df, palette=["#1f77b4", "#d62728"], showfliers=False)
plt.xticks([0, 1], ["0 (Legitimate)", "1 (Fraudulent)"])
plt.ylabel("Transaction Amount ($ USD / Normalized)")
plt.title("Transaction Amount Distribution by Class (Excluding Outliers)")
plt.tight_layout()
plt.savefig("reports/figures/amount_distribution.png", dpi=300)
plt.close()
print("Saved reports/figures/amount_distribution.png")

# Figure 4: Top predictive feature (V14) distribution
plt.figure(figsize=(8, 4.5))
sns.kdeplot(df[df["Class"] == 0]["V14"], label="Legitimate (0)", color="#1f77b4", fill=True, alpha=0.3)
sns.kdeplot(df[df["Class"] == 1]["V14"], label="Fraudulent (1)", color="#d62728", fill=True, alpha=0.5)
plt.xlabel("Feature V14 (Principal Component Value)")
plt.ylabel("Density")
plt.title("Distribution of Latent Feature V14 across Classes (Severe Anomaly Indicator)")
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig("reports/figures/v14_distribution.png", dpi=300)
plt.close()
print("Saved reports/figures/v14_distribution.png")

# Figure 5: Correlation Heatmap of top attributes
plt.figure(figsize=(9, 7))
cols_to_plot = ["Time", "Amount", "V14", "V4", "V12", "V10", "V17", "V11", "V16", "Class"]
corr = df[cols_to_plot].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.8, vmax=0.8, linewidths=0.5)
plt.title("Correlation Heatmap of Key Features and Target Class")
plt.tight_layout()
plt.savefig("reports/figures/correlation_heatmap.png", dpi=300)
plt.close()
print("Saved reports/figures/correlation_heatmap.png")

# Figure 9: Model Comparison Bar Chart (Dynamic from model_comparison.csv)
import json
comp_df = pd.read_csv("reports/model_comparison.csv")
short_label_map = {
    "Logistic Regression (Standard)": "Logistic (Std)",
    "Logistic Regression (SMOTE)": "Logistic (SMOTE)",
    "Logistic Regression (RUS)": "Logistic (RUS)",
    "Logistic Regression (Cost-Weighted)": "Logistic (Cost)",
    "Random Forest (Balanced Subsample)": "Random Forest",
    "XGBoost (Cost-Sensitive)": "XGBoost (Cost)",
    "Isolation Forest (Anomaly Detection)": "Isolation Forest",
}
models_clean = [short_label_map.get(m, m) for m in comp_df["Model Name"]]
x = np.arange(len(models_clean))
width = 0.22

plt.figure(figsize=(12, 5.5))
plt.bar(x - width, comp_df["Accuracy"], width, label="Accuracy", color="#1f77b4")
plt.bar(x, comp_df["Precision"], width, label="Precision", color="#ff7f0e")
plt.bar(x + width, comp_df["Recall (Catch Rate)"], width, label="Recall (Catch Rate)", color="#2ca02c")

plt.xlabel("Machine Learning Algorithm")
plt.ylabel("Score")
plt.title("Comparison of Model Performance across Imbalance Evaluation Metrics")
plt.xticks(x, models_clean, rotation=15, ha="right")
plt.ylim(0, 1.15)
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig("reports/figures/model_comparison_bar.png", dpi=300)
plt.close()
print("Saved reports/figures/model_comparison_bar.png")

# Figure 10: Confusion Matrix of Final Model (Dynamic from model_metadata.json)
with open("models/model_metadata.json", "r") as f:
    meta = json.load(f)
cm = meta["confusion_matrix"]
best_name = meta["best_model_name"]
best_recall = meta["best_recall"] * 100
total_frauds = cm["tp"] + cm["fn"]

plt.figure(figsize=(6, 5))
cm_data = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
sns.heatmap(cm_data, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred Legit (0)", "Pred Fraud (1)"],
            yticklabels=["Actual Legit (0)", "Actual Fraud (1)"],
            annot_kws={"size": 14, "weight": "bold"})
plt.title(f"Confusion Matrix of Final Model ({best_name})\nRecall: {best_recall:.1f}% | Caught: {cm['tp']}/{total_frauds}")
plt.tight_layout()
plt.savefig("reports/figures/final_confusion_matrix.png", dpi=300)
plt.close()
print("Saved reports/figures/final_confusion_matrix.png")

print("All academic report charts generated successfully!")

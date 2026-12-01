# 💳 Credit Card Fraud Detection using Advanced Resampling & Cost-Sensitive Ensemble Machine Learning

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![Course](https://img.shields.io/badge/Course-BCA602%20%2F%20B.Tech%20ML-green.svg)](https://itmuniversity.ac.in)

> **ITM UNIVERSITY GWALIOR**  
> **School of Engineering & Technology (SOET) / Department of CSE**  
> **Project-Based Learning (PBL-11): Credit Card Fraud Detection**  
> **Student:** Ravish Patel (Roll No.: `BETN1CS23100`)

---

## 📋 PBL-11 Official Specification Mapping

| Field | Specification | Implementation in This Project |
| :--- | :--- | :--- |
| **Title** | PBL-11: Credit Card Fraud Detection | End-to-end fraud detection pipeline & dashboard |
| **Description** | Detect fraudulent credit card transactions | Binary classification & anomaly scoring on 284,807 transactions |
| **Dataset** | Credit Card Fraud Detection Dataset ([Kaggle / ULB](https://www.kaggle.com/mlg-ulb/creditcardfraud)) | `data/creditcard.csv` (284,807 rows, 31 features, 492 frauds) |
| **Key Skills** | Classification, anomaly detection, data balancing | **Classification** (Logistic Regression, Random Forest, XGBoost), **Anomaly Detection** (Isolation Forest), **Data Balancing** (SMOTE, Random Under-Sampling, Cost-Sensitive Weights) |
| **Tools** | Python, Scikit-Learn, Pandas, Matplotlib | Python 3.9+, `scikit-learn`, `pandas`, `matplotlib`, `imbalanced-learn`, `xgboost`, `seaborn`, `streamlit` |

---

## 📌 Executive Summary
Financial transaction logs suffer from **extreme class imbalance**: legitimate transactions account for **99.83%**, while fraudulent ones constitute only **0.17%** ($\approx 1$ fraud per 578 events). Standard algorithms optimized for accuracy fail due to the **Accuracy Paradox**—achieving 99.83% nominal accuracy while missing 100% of frauds.

This engineering project implements an end-to-end, reproducible Machine Learning pipeline utilizing:
1. **Outlier-Resistant Preprocessing**: `RobustScaler` (Median & IQR) on transaction `Amount` and `Time` to handle extreme financial spikes without distortion.
2. **Class Imbalance Mitigation**: Comparative benchmark between **SMOTE**, **Random Under-Sampling (RUS)**, and **Cost-Sensitive Loss Weighting (`scale_pos_weight = 578`)**.
3. **Multi-Model Benchmark**: Logistic Regression, Random Forest, Cost-Sensitive XGBoost, and Unsupervised Isolation Forest.
4. **Imbalance Metrics Focus**: **PR-AUC (Precision-Recall AUC)**, **Recall (Fraud Catch Rate)**, and **F1-Score**.
5. **Interactive Live Demo**: Modern **Streamlit** web application for real-time transaction screening and risk profiling.

---

## 🗂️ Project Repository Structure

```text
ml_project/
├── data/
│   └── creditcard.csv                 # 284,807 European cardholder transactions
├── docs/
│   ├── 01_PBL_Synopsis.md             # Task 1: PBL Synopsis (Deadline: 20 Jan 2026)
│   ├── 02_Design_and_Flowchart.md     # Task 2: Architecture & Flowchart (05 Feb 2026)
│   ├── 04_PBL_Evaluation_Report.md    # Task 4: Comprehensive Project Report (25 Mar 2026)
│   └── 05_Viva_and_Presentation_Guide.md # Task 5: 10-Slide PPT & Top 15 Viva Q&A
├── models/
│   ├── best_model.joblib              # Serialized best trained model (XGBoost)
│   ├── preprocessor.joblib            # Serialized RobustScaler preprocessor
│   └── model_metadata.json            # Model parameters and feature metadata
├── reports/
│   ├── model_comparison.csv          # Benchmark evaluation metrics across all models
│   └── figures/
│       ├── confusion_matrices.png     # Side-by-side confusion matrix heatmaps
│       ├── pr_curves.png              # Precision-Recall curves (Primary metric)
│       ├── roc_curves.png             # ROC curves
│       └── feature_importance.png     # Top 15 predictive feature attributions
├── src/
│   ├── __init__.py
│   ├── data_loader.py                 # Data loading and summary statistics
│   ├── preprocess.py                  # Robust scaling and SMOTE/RUS resampling
│   ├── models.py                      # Model definitions and classifier factory
│   └── evaluate.py                    # Metrics calculation and plotting functions
├── app.py                             # Interactive Streamlit Web Application
├── train_and_evaluate.py              # End-to-end pipeline training and benchmark script
├── requirements.txt                   # Project Python dependencies
└── README.md                          # Project documentation
```

---

## 🗓️ ITM University PBL Evaluation Mapping

| Task | Task Description | Marks | Deadline | Deliverable in this Repo |
| :---: | :--- | :---: | :---: | :--- |
| **1** | Identify problem, select dataset, submit **PBL Synopsis** | **1** | 20 Jan 2026 | [`docs/01_PBL_Synopsis.md`](docs/01_PBL_Synopsis.md) |
| **2** | Preprocessing, feature selection, **Design Flowchart** | **2** | 05 Feb 2026 | [`docs/02_Design_and_Flowchart.md`](docs/02_Design_and_Flowchart.md) |
| **3** | Python **Source Code** implementation & training | **2** | 05 Mar 2026 | `src/`, `train_and_evaluate.py` |
| **4** | Performance evaluation, metrics, **PBL Report** | **2** | 25 Mar 2026 | [`docs/04_PBL_Evaluation_Report.md`](docs/04_PBL_Evaluation_Report.md) |
| **5** | Deliver **Final Presentation & Viva-Voce (PPT + Live Demo)** | **3** | 15-20 Apr 2026 | [`app.py`](app.py) + [`docs/05_Viva_and_Presentation_Guide.md`](docs/05_Viva_and_Presentation_Guide.md) |
| **Total** | | **10** | | |

---

## 🚀 Quick Start Guide

### 1. Clone & Set Up Virtual Environment
```bash
# Navigate to project directory
cd ml_project

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate    # On macOS/Linux
# venv\Scripts\activate     # On Windows
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run End-to-End Training & Evaluation Pipeline
```bash
python train_and_evaluate.py
```
*This command loads `data/creditcard.csv`, applies `RobustScaler`, generates SMOTE/RUS splits, trains all models, computes evaluation metrics, and saves high-resolution charts in `reports/figures/`.*

### 4. Launch the Interactive Streamlit Web App (Live Demo)
```bash
streamlit run app.py
```
*Opens an interactive web dashboard in your browser (`http://localhost:8501`) where you or the examiner can test real-time transactions, adjust risk thresholds, and inspect visual metrics.*

---

## 📊 Benchmark Results Summary

*Evaluated on independent holdout test set of 56,962 transactions (including 98 verified frauds):*

| Model & Strategy | Accuracy | Precision | Recall (Catch Rate) | F1-Score | PR-AUC | ROC-AUC | Frauds Caught | False Alarms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Standard)** | $0.9992$ | $0.8289$ | $0.6429$ | $0.7241$ | $0.7388$ | $0.9572$ | $63 / 98$ | $13$ |
| **Logistic Regression (SMOTE)** | $0.9746$ | $0.0589$ | $0.9184$ | $0.1106$ | $0.7251$ | $0.9712$ | $90 / 98$ | $1,439$ |
| **Logistic Regression (RUS)** | $0.9603$ | $0.0384$ | $0.9184$ | $0.0737$ | $0.6933$ | $0.9761$ | $90 / 98$ | $2,254$ |
| **Logistic Regression (Cost-Weighted)** | $0.9755$ | $0.0609$ | $0.9184$ | $0.1142$ | $0.7175$ | $0.9720$ | $90 / 98$ | $1,388$ |
| **Random Forest (Balanced Subsample)** | $0.9994$ | $0.8404$ | $0.8061$ | $0.8229$ | $0.8251$ | $0.9751$ | $79 / 98$ | $15$ |
| **XGBoost (Cost-Sensitive)** | **$0.9987$** | **$0.5811$** | **$0.8776$** | **$0.6992$** | **$0.8614$** | **$0.9800$** | **$86 / 98$** | **$62$** |
| **Isolation Forest (Anomaly Detection)** | $0.9976$ | $0.3048$ | $0.3265$ | $0.3153$ | $0.1916$ | $0.9536$ | $32 / 98$ | $73$ |

---

## 💡 Live Demo Features
* **Real-time Transaction Sandbox**: Test pre-configured legitimate or fraudulent transaction patterns or input custom INR amounts & behavioral deviation parameters.
* **Explicit Button Trigger**: Inference executes cleanly only upon clicking **Analyze Transaction Risk**.
* **Automated Bank Action Recommendation**:
  * 🟢 **Low Risk (`< 30%`)**: Frictionless Approval.
  * 🟡 **Moderate Risk (`30%–70%`)**: Trigger Step-Up 2FA / OTP SMS.
  * 🔴 **High Alert (`>= 70%`)**: Immediate Decline & Card Freeze.

---

## 👤 Author
* **Name:** Ravish Patel
* **Roll No.:** BETN1CS23100
* **Course / Branch:** B.Tech Computer Science Engineering (SOCIS)
* **Guide:** Mr. Somesh Sharma
* **Institution:** ITM University Gwalior, MP, India

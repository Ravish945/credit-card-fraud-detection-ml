# ITM UNIVERSITY GWALIOR
### School of Engineering & Technology (SOET) / Department of CSA
### Project-Based Learning (PBL) — Machine Learning

---

# PBL SYNOPSIS (Task 1)
**Submission Deadline:** 20 January 2026 | **Marks:** 01 | **COs Achieved:** CO1, CO2 | **Bloom's Level:** BL2

---

## 1. Project Title
**Credit Card Fraud Detection using Advanced Resampling and Cost-Sensitive Ensemble Machine Learning**

* **PBL Track:** PBL-11 (Credit Card Fraud Detection)
* **Domain:** Financial Technology (FinTech), Cyber Anomaly Detection, Applied Machine Learning

---

## 2. Student Details
| S. No. | Student Name | Roll / Enrollment Number | Branch / Department |
| :---: | :--- | :--- | :--- |
| 1 | **Ravish Patel** | **BETN1CS23100** | B.Tech CSE (SOCIS) |

* **Faculty Guide:** Mr. Somesh Sharma
* **Key Skills Covered:** Classification, Anomaly Detection, Data Balancing
* **Tools Used:** Python, Scikit-Learn, Pandas, Matplotlib

---

## 3. Problem Statement & Motivation
Financial fraud costs the global economy tens of billions of dollars annually. With the explosive rise in e-commerce, digital wallets, and cashless transactions, automated real-time fraud detection systems are vital for financial institutions.

However, credit card transaction data presents a severe **extreme class imbalance challenge**:
* Out of hundreds of thousands of daily transactions, legitimate transactions comprise over **99.8%**, while fraudulent ones account for less than **0.2%**.
* Conventional machine learning classifiers trained naively on such data suffer from the **"Accuracy Paradox"**—achieving 99.8% nominal accuracy simply by predicting every transaction as legitimate, completely failing to flag fraudulent events.
* False Negatives (missing a fraudulent charge) incur direct financial loss and reputational damage, whereas False Positives (blocking a legitimate customer card) damage user experience.

**Problem Definition:**  
To engineer, train, evaluate, and deploy an end-to-end Machine Learning pipeline that effectively addresses high-dimensional extreme class imbalance to accurately identify fraudulent credit card transactions with high Recall and high Precision-Recall AUC (PR-AUC).

---

## 4. Dataset Description
* **Dataset Name:** Credit Card Fraud Detection Dataset (ULB Machine Learning Group)
* **Source:** [Kaggle / ULB ML Group](https://www.kaggle.com/mlg-ulb/creditcardfraud)
* **Total Records:** 284,807 transactions recorded over a two-day period in September 2013 by European cardholders.
* **Class Distribution:**
  * Legitimate (`Class = 0`): 284,315 (99.827%)
  * Fraudulent (`Class = 1`): 492 (0.173%)
* **Feature Schema:**
  * **$V_1$ through $V_{28}$:** 28 numerical principal components obtained via Principal Component Analysis (PCA) to maintain customer confidentiality and privacy.
  * **`Time`:** Seconds elapsed between each transaction and the first transaction in the dataset.
  * **`Amount`:** Transaction currency amount.
  * **`Class`:** Ground truth target label ($0 = \text{Legitimate}$, $1 = \text{Fraud}$).

---

## 5. Objectives
1. Perform rigorous Exploratory Data Analysis (EDA) on transaction distribution, temporal patterns, and transaction amounts.
2. Formulate robust preprocessing strategies, specifically Robust/Standard Scaling for `Amount` and `Time` features while preserving anonymized PCA features.
3. Solve extreme class imbalance through comparative benchmarking:
   - Baseline (Imbalanced data without sampling)
   - Synthetic Minority Over-sampling Technique (**SMOTE**)
   - Random Under-Sampling (**RUS**)
   - Cost-Sensitive Weighting (**Scale Pos Weight / Class Weights**)
4. Train and benchmark multiple supervised classifiers and anomaly detection models:
   - Logistic Regression (Linear Baseline)
   - Random Forest Classifier (Bagging Ensemble)
   - XGBoost / LightGBM (Gradient Boosting Ensemble)
   - Isolation Forest (Unsupervised Anomaly Detection Baseline)
5. Evaluate models using imbalance-appropriate metrics: Precision, Recall, F1-Score, Confusion Matrix, and Precision-Recall Area Under Curve (**PR-AUC**).
6. Build a live, interactive web dashboard using **Streamlit** for real-time transaction screening and model explainability via **SHAP**.

---

## 6. Proposed Machine Learning Workflow
```
[Raw Data: 284k Rows]
       │
       ▼
[Data Preprocessing & Scaling (RobustScaler for Amount & Time)]
       │
       ▼
[Stratified Train-Test Split (80% Train, 20% Holdout Test)]
       │
       ▼
[Imbalance Mitigation on Training Data (SMOTE / Cost Weights)]
       │
       ▼
[Model Training: Logistic Regression | Random Forest | XGBoost | Isolation Forest]
       │
       ▼
[Rigorous Evaluation: PR-AUC, Recall@Precision, Confusion Matrix, F1]
       │
       ▼
[Model Explainability (SHAP / Feature Importance)]
       │
       ▼
[Interactive Deployment & Live Demo (Streamlit Web App)]
```

---

## 7. Tools, Frameworks & Libraries
* **Programming Language:** Python 3.9+
* **Data Processing & Manipulation:** Pandas, NumPy
* **Machine Learning & Preprocessing:** Scikit-Learn (`sklearn`), `imbalanced-learn`
* **Advanced Ensembles:** XGBoost (`xgboost`)
* **Visualization:** Matplotlib, Seaborn
* **Interactive Web Application:** Streamlit
* **Hardware Environment:** Standard Multi-core CPU / 8GB+ RAM

---

## 8. Expected Outcomes & Milestones
* **Milestone 1 (20 Jan 2026):** Submission and approval of PBL Synopsis.
* **Milestone 2 (05 Feb 2026):** Preprocessing pipeline, EDA insights, and architecture design document.
* **Milestone 3 (05 Mar 2026):** Clean, modular Python source code with trained models.
* **Milestone 4 (25 Mar 2026):** Comprehensive comparative evaluation report and ablation study.
* **Milestone 5 (Apr 2026):** Live Streamlit demo and PowerPoint presentation for final viva.

---
**Faculty Mentor Signature:** ______________________ &nbsp;&nbsp;&nbsp;&nbsp; **Date:** ______________

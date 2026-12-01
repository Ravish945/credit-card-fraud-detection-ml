# ITM UNIVERSITY GWALIOR
### School of Engineering & Technology (SOET) / Department of CSA
### Project-Based Learning (PBL) — Machine Learning

---

# DESIGN DOCUMENT & ARCHITECTURE FLOWCHART (Task 2)
**Submission Deadline:** 05 February 2026 | **Marks:** 02 | **COs Achieved:** CO2, CO3 | **Bloom's Level:** BL3

---

## 1. System Architecture Overview

The system processes high-volume transaction stream logs through a resilient multi-stage pipeline: ingestion, outlier-robust transformation, stratified sampling, cost-sensitive and resampled ensemble training, metric verification, and real-time inference via an interactive dashboard.

```mermaid
flowchart TD
    A["Raw Transaction Dataset<br/>(284,807 Rows, 31 Columns)"] --> B["Data Inspection & Exploratory Data Analysis (EDA)"]
    B --> C["Feature Preprocessing & Scaling"]
    
    subgraph Preprocessing ["Robust Preprocessing Module"]
        C --> C1["RobustScaler on 'Amount'<br/>(Median & IQR, resistant to financial outliers)"]
        C --> C2["RobustScaler on 'Time'<br/>(Normalized temporal distribution)"]
        C --> C3["Preserve PCA Components (V1 to V28)"]
    end
    
    Preprocessing --> D["Stratified Train-Test Split<br/>(80% Train, 20% Holdout Test with preserved 0.17% fraud ratio)"]
    
    subgraph Resampling ["Training Resampling Engine (Train Set Only)"]
        D --> E1["Strategy A: Baseline (Imbalanced)"]
        D --> E2["Strategy B: SMOTE (Synthetic Minority Over-sampling)"]
        D --> E3["Strategy C: Random Under-Sampling (RUS)"]
        D --> E4["Strategy D: Cost-Sensitive (scale_pos_weight)"]
    end

    subgraph Modeling ["Model Training & Benchmarking"]
        E1 & E2 & E3 & E4 --> F1["Logistic Regression (Linear Benchmark)"]
        E1 & E2 & E3 & E4 --> F2["Random Forest (Bagging Ensemble)"]
        E1 & E2 & E3 & E4 --> F3["XGBoost (Gradient Boosted Decision Trees)"]
        E1 --> F4["Isolation Forest (Unsupervised Anomaly Detector)"]
    end

    Modeling --> G["Rigorous Evaluation on Pristine Test Set"]
    
    subgraph Evaluation ["Evaluation Metrics (Imbalance-Specific)"]
        G --> H1["Precision-Recall AUC (PR-AUC)"]
        G --> H2["Recall / Sensitivity (Fraud Catch Rate)"]
        G --> H3["Precision (False Alarm Rate)"]
        G --> H4["Cost-Sensitive Confusion Matrix"]
    end

    Evaluation --> I["Model Explainability (SHAP / Feature Attribution)"]
    I --> J["Interactive Web UI & Real-Time Demo (Streamlit)"]
```

---

## 2. Data Understanding & Exploratory Insights

### 2.1 Feature Breakdown
* **$V_1$ through $V_{28}$:** 28 numerical features generated via Principal Component Analysis (PCA) due to strict financial compliance and non-disclosure constraints. Features are orthogonal and zero-centered.
* **`Time`:** Numeric timestamp in seconds elapsed since the recording began. Exhibits circadian rhythms (day/night periodicity).
* **`Amount`:** Transaction currency amount. Right-skewed heavily with extreme outliers (e.g., majority transactions < $50, maximum transaction exceeds $25,000).
* **`Class`:** Target variable ($0 = \text{Legitimate}$, $1 = \text{Fraudulent}$).

### 2.2 Class Imbalance Quantification
$$\text{Fraud Ratio} = \frac{492}{284,807} \approx 0.1727\%$$
$$\text{Legitimate Ratio} = \frac{284,315}{284,807} \approx 99.8273\%$$

This ratio ($\approx 1 : 578$) poses a severe classification obstacle. A standard model minimizing cross-entropy loss or mean squared error will optimize for the 99.82% majority class and classify every sample as legitimate.

---

## 3. Preprocessing & Feature Engineering Justification

### 3.1 Why `RobustScaler` Instead of `StandardScaler` or `MinMaxScaler`?
* `StandardScaler` computes $z = \frac{x - \mu}{\sigma}$, which relies on the sample mean ($\mu$) and standard deviation ($\sigma$). Both are heavily influenced by extreme transaction values (e.g., $25,691).
* `MinMaxScaler` squashes data to $[0, 1]$, causing normal amounts to cluster in a tiny interval near zero because of large outliers.
* **`RobustScaler`** uses the **Median** and the **Interquartile Range (IQR = Q3 - Q1)**:
  $$x_{\text{scaled}} = \frac{x - \text{median}(x)}{\text{IQR}(x)}$$
  This is mathematically immune to outliers, making it optimal for financial transaction values.

### 3.2 Data Leakage Prevention (Crucial Academic Requirement)
* **Rule:** The test set must represent the true distribution of incoming transactions in production.
* **Protocol:**
  1. Split raw data into **Train (80%)** and **Test (20%)** using `StratifiedShuffleSplit`.
  2. Compute scaling parameters on `X_train` **only**, then apply the transformation to both `X_train` and `X_test`.
  3. Apply resampling techniques (**SMOTE / RUS**) **strictly to `X_train`**. Never oversample or synthesize test points, as doing so introduces optimistic data leakage.

---

## 4. Algorithm Selection & Theoretical Justification

| Algorithm | Mechanism | Justification for This PBL |
| :--- | :--- | :--- |
| **Logistic Regression** | Generalized Linear Model with Sigmoid function: $P(y=1\|x) = \frac{1}{1 + e^{-w^Tx}}$ | Serves as an interpretable mathematical baseline. Fast, convex optimization. |
| **Random Forest** | Bagging Ensemble of De-correlated Decision Trees | Handles non-linear feature boundaries and feature interactions without overfitting. Robust to noisy PCA components. |
| **XGBoost Classifier** | Sequential Gradient Boosted Trees with Regularized Objective: $\mathcal{L} = \sum l(y_i, \hat{y}_i) + \sum \Omega(f_k)$ | State-of-the-art for tabular data. Supports native parameter `scale_pos_weight = \frac{\text{negatives}}{\text{positives}} \approx 578$ for cost-sensitive optimization. |
| **Isolation Forest** | Unsupervised Recursive Partitioning | Tree-based anomaly detection that isolates rare, abnormal feature instances near tree roots without requiring labelled fraud training data. |

---

## 5. Evaluation Metric Justification over Accuracy

In fraud detection, **Accuracy is a misleading metric**. An algorithm that predicts all zeros achieves $99.83\%$ accuracy while missing $100\%$ of frauds.

We enforce the following specialized metrics:
1. **Recall (Sensitivity / True Positive Rate)**:
   $$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
   Measures the proportion of actual frauds successfully caught. In banking, high recall is prioritized to prevent capital loss.
2. **Precision (Positive Predictive Value)**:
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$
   Measures the proportion of flagged transactions that are genuinely fraudulent. High precision minimizes false alarms and customer dissatisfaction.
3. **F1-Score**:
   $$\text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
4. **Precision-Recall Area Under Curve (PR-AUC / Average Precision)**:
   Unlike ROC-AUC (which can be overly optimistic when the negative class dominates), PR-AUC focuses specifically on the minority positive class.

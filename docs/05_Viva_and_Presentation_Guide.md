# ITM UNIVERSITY GWALIOR
### School of Engineering & Technology (SOET) / Department of CSA
### Project-Based Learning (PBL) — Machine Learning

---

# VIVA-VOCE & PPT PRESENTATION GUIDE (Task 5)
**Marks:** 03 | **COs Achieved:** CO2–CO6 | **Bloom's Level:** BL5–BL6 | **Deliverable:** PPT + Live Demo

---

## Part 1: PowerPoint (PPT) Slide-by-Slide Structure (10-12 Slides)

* **Slide 1: Title Slide**
  * Title: *Credit Card Fraud Detection using Advanced Resampling & Cost-Sensitive Ensemble Machine Learning*
  * PBL Track: PBL-11
  * Student: Ravish Patel (Roll No.: BETN1CS23100)
  * Faculty Guide: Mr. Somesh Sharma
  * Department of CSE / SOCIS, ITM University Gwalior
* **Slide 2: Motivation & Problem Statement**
  * Financial losses due to digital transaction fraud.
  * The **Extreme Imbalance Problem**: 99.83% legitimate vs. 0.17% fraud (1 fraud per 578 transactions).
  * Why naive models fail: The **Accuracy Paradox**.
* **Slide 3: Dataset Architecture & Exploratory Insights**
  * ULB European Cardholders dataset: 284,807 transactions.
  * 28 anonymized PCA components ($V_1$ to $V_{28}$) preserving user privacy.
  * Right-skewed `Amount` distribution and circadian `Time` patterns.
* **Slide 4: Robust Preprocessing & Leakage Shields**
  * Why `RobustScaler` (Median & IQR) was chosen over `StandardScaler` (Mean & Std Dev) to neutralize extreme transaction amount outliers.
  * Strict training/testing split isolation: Resampling applied **only** on the train set.
* **Slide 5: Mitigation of Class Imbalance**
  * Technique 1: SMOTE (Synthetic Minority Over-sampling Technique) in feature space.
  * Technique 2: Random Under-Sampling (RUS).
  * Technique 3: Algorithmic Cost-Sensitive Learning (`scale_pos_weight = 578` in XGBoost).
* **Slide 6: Machine Learning Models Compared**
  * Baseline: Logistic Regression (Standard vs. Balanced vs. SMOTE).
  * Bagging: Random Forest with balanced sub-sampling.
  * Boosting: XGBoost with regularized gradient boosting objective.
  * Unsupervised: Isolation Forest (tree-based anomaly isolation).
* **Slide 7: Empirical Results & Comparative Analysis**
  * Comparison Table: Precision, Recall, F1, PR-AUC, and ROC-AUC.
  * Highlight the best-performing model: **Cost-Sensitive XGBoost / Random Forest**.
* **Slide 8: Precision-Recall & ROC Visualizations**
  * PR Curve vs. ROC Curve: Why PR-AUC is the gold standard for rare-event detection.
  * Confusion Matrix breakdown: True Positives caught vs. False Positives triggered.
* **Slide 9: Live Demonstration (Interactive Streamlit Web App)**
  * Real-time screening of transactions.
  * Risk scoring gauge, threshold adjustment slider, and automated banking action (Approve / OTP Challenge / Freeze Card).
* **Slide 10: Conclusion & Future Scope**
  * Graph Neural Networks (GNNs) for cardholder-merchant transaction graph analysis.
  * Distributed stream processing using Apache Kafka & Spark Streaming.

---

## Part 2: Top 15 Viva-Voce Questions & Defenses (Guaranteed A+ Marks)

### Q1: Why is Accuracy a meaningless metric for this dataset?
**Answer:** Because legitimate transactions account for 99.83% of the data. A naive "dummy classifier" that predicts 0 (Legitimate) for every single transaction will mathematically achieve **99.83% accuracy**, yet miss 100% of frauds. That is why we evaluate our model using **Recall (Fraud Catch Rate)**, **Precision**, **F1-Score**, and **PR-AUC (Precision-Recall Area Under Curve)**.

---

### Q2: Why did you use `RobustScaler` instead of `StandardScaler` for the `Amount` feature?
**Answer:** `StandardScaler` calculates mean and standard deviation, which are severely skewed by financial outliers (e.g., occasional \$25,000 transactions when the median is under \$50). `RobustScaler` scales data using the **Median** and **Interquartile Range (IQR = Q3 - Q1)**, which are mathematically resistant to outliers and preserve relative distribution without distortion.

---

### Q3: What is the difference between ROC-AUC and PR-AUC, and why prefer PR-AUC here?
**Answer:** ROC-AUC plots True Positive Rate vs. False Positive Rate ($\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$). When the negative class (TN) is massive (~284,000), even a large number of false alarms (e.g., 500 FPs) results in a tiny FPR, making the ROC curve look deceptively optimistic. **PR-AUC (Precision-Recall curve)** evaluates Precision ($\frac{\text{TP}}{\text{TP} + \text{FP}}$) against Recall ($\frac{\text{TP}}{\text{TP} + \text{FN}}$), focusing strictly on the minority positive class.

---

### Q4: How does SMOTE work, and why should it only be applied to the training set?
**Answer:** SMOTE (Synthetic Minority Over-sampling Technique) selects a minority fraud sample, finds its $k$-nearest minority neighbors in feature space, and generates synthetic samples along the line segments connecting them:
$$x_{\text{new}} = x_i + \lambda (x_{zi} - x_i), \quad \lambda \sim U(0, 1)$$
SMOTE must **never** be applied to the test set because the test set must reflect real-world production conditions. Synthesizing test points creates artificial data leakage and overstates performance.

---

### Q5: How does XGBoost handle class imbalance natively through `scale_pos_weight`?
**Answer:** `scale_pos_weight` scales the gradient of the loss function for positive (fraud) instances:
$$\text{scale\_pos\_weight} = \frac{\text{Count of Legitimate Transactions}}{\text{Count of Fraudulent Transactions}} \approx 578$$
This penalizes false negatives 578 times more severely than false positives during tree splitting and leaf weight calculations, forcing the boosting algorithm to focus on capturing rare fraud events.

---

### Q6: What is the business trade-off between False Positives and False Negatives?
**Answer:**
* **False Negative (FN):** Model says Legit, but it is Fraud $\rightarrow$ Direct financial chargeback, customer loss, regulatory fines.
* **False Positive (FP):** Model says Fraud, but it is Legit $\rightarrow$ Customer annoyance (declined card at a checkout), customer service call center costs.
In banking, False Negatives are far more damaging, so we tune decision thresholds to prioritize higher **Recall** while maintaining acceptable **Precision**.

---

### Q7: Why are features $V_1$ to $V_{28}$ anonymized, and do they have collinearity?
**Answer:** They are anonymized using Principal Component Analysis (PCA) to comply with privacy laws (GDPR) and PCI-DSS standards. Because PCA transforms correlated variables into orthogonal eigenvectors, $V_1$ through $V_{28}$ have zero pairwise linear correlation with each other.

---

### Q8: How does Isolation Forest detect fraud without labels?
**Answer:** Isolation Forest isolates anomalies by randomly selecting a feature and randomly selecting a split value. Because fraudulent transactions are rare and have extreme feature attributes, they require significantly fewer recursive splits to be isolated into leaf nodes compared to normal transaction clusters.

---

### Q9: What happens if an incoming transaction has an amount higher than seen in training?
**Answer:** Because our preprocessor uses `RobustScaler` and our final classifier uses tree ensembles (XGBoost), tree splits evaluate conditions like $x_i > \text{threshold}$. The tree routes the outlier to the appropriate leaf node based on partitioned decision boundaries without numerical overflow.

---

### Q10: How does your Streamlit live demo work?
**Answer:** The Streamlit app loads the serialized preprocessor and trained XGBoost model from disk. When an examiner modifies features or selects a test transaction, the app passes the input vector through `RobustScaler`, computes `predict_proba()`, checks it against the user-adjustable risk threshold, and renders an instant visual decision (Approved / 2FA Challenge / Decline) with millisecond latency.

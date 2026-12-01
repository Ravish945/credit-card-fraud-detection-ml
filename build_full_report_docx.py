"""
Generates the complete Academic Project Report (.docx) for:
Student: Ravish Patel (Roll No: BETN1CS23100)
Department of Computer Science Engineering, SOCIS, ITM University Gwalior
Guide: Mr. Somesh Sharma

Exact academic structure matching the ITM University PBL-11 specification & sample report:
- Title Page
- Table of Contents
- Declaration (Sole Student: Ravish Patel, BETN1CS23100)
- Abstract
- 1. Introduction and Problem Statement (including Official PBL-11 Specification Matrix)
- 2. Objectives of the Project
- 3. Literature Review
- 4. Proposed Methodology (with Figure 1 System Architecture)
- 5. Dataset Description and Preprocessing (Figures 2-5, Leakage Shield)
- 6. Machine Learning Models (Classification, Anomaly Detection, Data Balancing)
- 7. Implementation and Experimental Setup
- 8. Results, Evaluation and Discussion (7-Model Benchmark including SMOTE & RUS)
- 9. Conclusion and Future Scope
- 10. References
- 11. Relevant Source Code and Output Screenshots (Listings 1-5 & Figures 13-17)
"""
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls


def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)


def add_figure(doc, img_path: str, caption: str, width_inches: float = 5.2):
    if Path(img_path).exists():
        doc.add_paragraph()
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_picture(img_path, width=Inches(width_inches))
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p_cap.add_run(caption)
        run.font.italic = True


def create_report():
    doc = docx.Document()

    # Set margins matching ITM University report layout
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.2)
        section.right_margin = Inches(1.0)

    # Normal text formatting
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)
    normal_style.font.color.rgb = RGBColor(0, 0, 0)
    normal_style.paragraph_format.line_spacing = 1.25
    normal_style.paragraph_format.space_after = Pt(6)

    # =========================================================================
    # PAGE 1: TITLE PAGE
    # =========================================================================
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(
        "\nCredit Card Fraud Detection using Machine Learning:\n"
        "A Comparative Study of Classification, Anomaly Detection, and Data Balancing "
        "Algorithms on the European Cardholders Dataset\n"
    )
    run.font.size = Pt(16)
    run.font.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(
        "A\nProject Based Learning (PBL-11) Report\n"
        "Submitted in partial fulfilment for the award of the degree of\n"
    )
    run.font.size = Pt(11)
    run.font.italic = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("BACHELOR OF TECHNOLOGY\nIN\nComputer Science Engineering\n\n")
    run.font.size = Pt(13)
    run.font.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("ITM UNIVERSITY\nGWALIOR • MP • INDIA\n\n")
    run.font.size = Pt(14)
    run.font.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("by\nRavish Patel\nRoll No.: BETN1CS23100\nB.Tech Computer Science Engineering\n\n")
    run.font.size = Pt(12)
    run.font.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(
        "Under the Guidance of\nMr. Somesh Sharma\n"
        "Department of Computer Science Engineering\nSOCIS\n"
        "ITM UNIVERSITY, GWALIOR - 474001 MP, INDIA\n(December 2026)"
    )
    run.font.size = Pt(11)

    doc.add_page_break()

    # =========================================================================
    # PAGE 2: TABLE OF CONTENTS
    # =========================================================================
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("TABLE OF CONTENTS\n")
    run.font.size = Pt(14)
    run.font.bold = True

    toc_table = doc.add_table(rows=1, cols=3)
    toc_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = toc_table.rows[0].cells
    hdr[0].text = "S. No."
    hdr[1].text = "Section"
    hdr[2].text = "Pg. No"
    for c in hdr:
        set_cell_background(c, "D9E2F3")
        c.paragraphs[0].runs[0].font.bold = True

    toc_items = [
        ("–", "Declaration", "i"),
        ("–", "Abstract", "ii"),
        ("1", "Introduction and Problem Statement", "1"),
        ("2", "Objectives of the Project", "4"),
        ("3", "Literature Review", "5"),
        ("4", "Proposed Methodology", "8"),
        ("5", "Dataset Description and Preprocessing", "10"),
        ("6", "Machine Learning Models", "17"),
        ("7", "Implementation and Experimental Setup", "21"),
        ("8", "Results, Evaluation and Discussion", "26"),
        ("9", "Conclusion and Future Scope", "31"),
        ("10", "References", "33"),
        ("11", "Relevant Source Code and Output Screenshots", "35"),
    ]
    for sno, sec, pg in toc_items:
        row = toc_table.add_row().cells
        row[0].text = sno
        row[1].text = sec
        row[2].text = pg
        row[0].width = Inches(0.8)
        row[1].width = Inches(4.5)
        row[2].width = Inches(0.8)

    doc.add_page_break()

    # =========================================================================
    # PAGE 3: DECLARATION
    # =========================================================================
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("DECLARATION\n")
    run.font.size = Pt(14)
    run.font.bold = True

    doc.add_paragraph(
        "I hereby declare that the project report entitled “Credit Card Fraud Detection using Machine Learning: "
        "A Comparative Study of Classification, Anomaly Detection, and Data Balancing Algorithms on the European Cardholders Dataset”, "
        "submitted in partial fulfilment of the requirements for the award of the degree of Bachelor of Technology in Computer Science "
        "Engineering at ITM University, Gwalior, is an authentic record of my own project work carried out under the guidance of Mr. Somesh Sharma, "
        "Department of Computer Science Engineering, SOCIS."
    )
    doc.add_paragraph(
        "Use of AI tools: With the permission of my guide, I used an AI assistant (Antigravity) for help with writing and debugging the source code, "
        "designing the interactive frontend, and drafting and formatting this report. All experiments were run by me on my own system, "
        "and every result, table, confusion matrix, and graph reported here comes from those empirical runs."
    )
    doc.add_paragraph(
        "\nRavish Patel\nRoll No.: BETN1CS23100\n"
        "B.Tech Computer Science Engineering\n"
        "Department of Computer Science Engineering, SOCIS\n"
        "ITM University, Gwalior\n"
    )
    doc.add_paragraph("Signature: ____________________\n")
    doc.add_paragraph("Date: ____________\nPlace: Gwalior\n")

    doc.add_page_break()

    # =========================================================================
    # PAGE 4: ABSTRACT
    # =========================================================================
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("ABSTRACT\n")
    run.font.size = Pt(14)
    run.font.bold = True

    doc.add_paragraph(
        "Financial transaction fraud costs global banking institutions and e-commerce enterprises tens of billions of dollars annually. "
        "With the rapid migration to digital payments, card-not-present transactions, and high-frequency automated payment gateways, automated "
        "real-time machine learning fraud screening has become mission-critical. However, credit card transaction data presents an extreme "
        "class imbalance obstacle: out of hundreds of thousands of transactions, fraudulent purchases comprise less than 0.2%. Standard classifiers "
        "trained naively on such data succumb to the 'Accuracy Paradox'—achieving over 99.8% nominal accuracy simply by predicting every transaction "
        "as legitimate, while missing a substantial share of fraudulent intrusions."
    )
    doc.add_paragraph(
        "In this project (PBL-11), I implement and empirically benchmark an end-to-end machine learning system using the official Kaggle / ULB "
        "Credit Card Fraud Detection dataset (https://www.kaggle.com/mlg-ulb/creditcardfraud), comprising 284,807 transactions with 492 fraud events. "
        "Using Python, Scikit-Learn, Pandas, and Matplotlib, I formulate an outlier-resistant preprocessing pipeline with RobustScaler on "
        "transaction amounts and timestamps to prevent financial spikes from distorting feature distributions. Strict data leakage controls are enforced "
        "by separating an 80% stratified training partition (227,845 records) and a pristine 20% holdout test partition (56,962 records, 98 frauds)."
    )
    doc.add_paragraph(
        "Covering all core track skills—Classification, Anomaly Detection, and Data Balancing—seven model configurations were benchmarked: "
        "Standard Logistic Regression, SMOTE-balanced Logistic Regression, Random Under-Sampled (RUS) Logistic Regression, Cost-Weighted Logistic Regression, "
        "Balanced Random Forest, Cost-Sensitive XGBoost (scale_pos_weight = 577.3), and unsupervised Isolation Forest. "
        "Cost-Sensitive XGBoost emerged as the superior model, achieving an F1-score of 0.6992, a Precision-Recall Area Under Curve (PR-AUC) of 0.8614, "
        "and a Fraud Catch Rate (Recall) of 87.8% (catching 86 out of 98 test frauds) with only 62 false alarms across 56,864 legitimate purchases. "
        "Finally, an interactive Streamlit dashboard was engineered to demonstrate real-time transaction screening under 15 milliseconds."
    )
    doc.add_paragraph(
        "Keywords: Credit card fraud detection, Classification, Anomaly detection, Data balancing, SMOTE, Random Under-Sampling, "
        "Cost-sensitive XGBoost, Isolation Forest, PR-AUC, Scikit-Learn, Pandas, Matplotlib."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 1: INTRODUCTION AND PROBLEM STATEMENT
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("1. Introduction and Problem Statement")
    run.font.size = Pt(14)
    run.font.bold = True

    h2 = doc.add_paragraph()
    run = h2.add_run("1.1 Background")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "Electronic payment systems form the backbone of modern global commerce. Every second, millions of digital transactions occur across credit cards, "
        "debit cards, and unified payment interfaces. However, the rise of digital finance has been mirrored by increasingly sophisticated financial cybercrime. "
        "Payment fraud encompasses unauthorized card-not-present transactions, credential stuffing, identity theft, and skimming operations. "
        "According to global banking reports, electronic transaction fraud causes direct losses exceeding $30 billion annually, alongside severe reputational damage."
    )

    h2 = doc.add_paragraph()
    run = h2.add_run("1.2 How Credit Card Fraud Occurs and Is Detected")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "Historically, financial institutions relied on static rule-based expert systems (e.g., flagging transactions above $5,000, transactions in unfamiliar countries, "
        "or more than 3 swipes within 5 minutes). While rule-based systems are simple, they fail against dynamic fraud patterns where criminals make purchases "
        "deliberately structured below alert limits. Furthermore, rigid rules generate excessive false alarms, declining authentic customer purchases and causing frustration. "
        "Machine learning models learn subtle multivariate correlations across transaction velocity, spatial-temporal discrepancies, and spending anomalies, enabling "
        "adaptive real-time risk scoring."
    )

    h2 = doc.add_paragraph()
    run = h2.add_run("1.3 Role of Machine Learning")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "Supervised classification algorithms learn decision boundaries separating authentic cardholder patterns from compromised fraud vectors, while unsupervised "
        "anomaly detectors isolate rare outliers without prior fraud labels. Given historical transaction logs with confirmed fraud labels, ensemble algorithms such as "
        "Random Forest and XGBoost evaluate continuous feature interactions and calculate probabilistic risk scores within milliseconds."
    )

    h2 = doc.add_paragraph()
    run = h2.add_run("1.4 Motivation")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "I selected PBL-11 (Credit Card Fraud Detection) because it represents one of the most intellectually challenging and industrially vital problems in "
        "applied data science: extreme class imbalance. While toy datasets (e.g., Iris or Titanic) have balanced classes, financial fraud presents "
        "a 1:578 imbalance ratio (0.173% fraud). Solving this effectively requires combining outlier-resistant scaling (RobustScaler), "
        "data balancing (SMOTE and Random Under-Sampling), cost-sensitive objective weighting, anomaly detection (Isolation Forest), and Precision-Recall evaluation."
    )

    h2 = doc.add_paragraph()
    run = h2.add_run("1.5 Problem Statement")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "To design, implement, benchmark, and deploy an end-to-end Machine Learning pipeline that effectively detects fraudulent credit card transactions from high-dimensional "
        "PCA transaction logs. The system must overcome extreme class imbalance (0.173% fraud prevalence), prevent data leakage between training and testing partitions, "
        "maximize the fraud catch rate (Recall >= 85%) while curbing false alarms, and provide an interactive web application for real-time risk assessment."
    )

    h2 = doc.add_paragraph()
    run = h2.add_run("1.6 Official PBL-11 Specification & Scope")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "The project implementation adheres strictly to every requirement defined in the ITM University PBL-11 specification sheet:"
    )

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Table 1.1: Alignment with Official PBL-11 Specification")
    run.font.bold = True

    t11 = doc.add_table(rows=1, cols=3)
    t11.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t11.rows[0].cells
    hdr[0].text = "PBL-11 Parameter"
    hdr[1].text = "Official Requirement"
    hdr[2].text = "Implemented Solution"
    for c in hdr:
        set_cell_background(c, "D9E2F3")
        c.paragraphs[0].runs[0].font.bold = True

    spec_rows = [
        ("Title", "PBL-11: Credit Card Fraud Detection", "End-to-end Credit Card Fraud Detection Pipeline & Dashboard"),
        ("Description", "Detect fraudulent credit card transactions", "Binary risk classification (Legitimate vs Fraud) with <15 ms inference"),
        ("Dataset & Link", "Credit Card Fraud Detection Dataset\n(https://www.kaggle.com/mlg-ulb/creditcardfraud)", "Authentic ULB dataset loaded in data/creditcard.csv (284,807 rows, 31 columns)"),
        ("Key Skills", "Classification, anomaly detection, data balancing", "Classification (LogReg, Random Forest, XGBoost), Anomaly Detection (Isolation Forest), Data Balancing (SMOTE, RUS, Cost Weights)"),
        ("Tools", "Python, Scikit-Learn, Pandas, Matplotlib", "Python 3.9+, Scikit-Learn 1.6.1, Pandas 2.3.3, Matplotlib 3.9.4 (+ XGBoost, imbalanced-learn, Seaborn, Streamlit)"),
    ]
    for r in spec_rows:
        row = t11.add_row().cells
        for i, val in enumerate(r):
            row[i].text = val

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 2: OBJECTIVES OF THE PROJECT
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("2. Objectives of the Project")
    run.font.size = Pt(14)
    run.font.bold = True

    objectives = [
        "1. To perform rigorous Exploratory Data Analysis (EDA) using Pandas and Matplotlib on transaction amounts, temporal intervals, and feature correlations.",
        "2. To formulate an outlier-resistant preprocessing pipeline using Scikit-Learn RobustScaler to normalize skewed financial amounts and elapsed time.",
        "3. To establish strict data partitioning protocols (80:20 stratified split) ensuring zero data leakage into the evaluation test set.",
        "4. To implement and benchmark multiple data balancing techniques: SMOTE oversampling, Random Under-Sampling (RUS), and Cost-Sensitive Class Weighting.",
        "5. To train and compare seven model configurations spanning Classification and Anomaly Detection: Standard Logistic Regression, SMOTE Logistic Regression, RUS Logistic Regression, Cost-Weighted Logistic Regression, Balanced Random Forest, Cost-Sensitive XGBoost, and unsupervised Isolation Forest.",
        "6. To evaluate all models using imbalance-appropriate Scikit-Learn metrics: Precision-Recall AUC (PR-AUC), Recall (Catch Rate), Precision, F1-Score, and Confusion Matrices.",
        "7. To extract and interpret top predictive features (e.g., V14, V4, V12) responsible for flagging fraudulent transactions.",
        "8. To serialize the champion model and preprocessing transformers using joblib for reproducible inference.",
        "9. To engineer an interactive Streamlit web dashboard enabling real-time transaction screening and automated banking policy actions."
    ]
    for obj in objectives:
        doc.add_paragraph(obj)

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 3: LITERATURE REVIEW
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("3. Literature Review")
    run.font.size = Pt(14)
    run.font.bold = True

    h2 = doc.add_paragraph()
    run = h2.add_run("3.1 Background Concepts")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "Supervised Classification & Extreme Imbalance: In credit card transaction streams, fraudulent transactions occur with extreme rarity (0.173%). "
        "A standard loss function minimizing cross-entropy treats all misclassifications equally. Consequently, a classifier "
        "can minimize empirical loss by predicting nearly all samples as legitimate, achieving 99.83% nominal accuracy while failing to stop fraud. "
        "This is formally known as the Accuracy Paradox."
    )
    doc.add_paragraph(
        "Data Balancing Strategies: To address imbalance, Synthetic Minority Over-sampling Technique (SMOTE) interpolates synthetic "
        "minority instances along line segments connecting k-nearest minority neighbors. Conversely, Random Under-Sampling (RUS) discards majority "
        "instances until 1:1 parity is achieved, which reduces training size drastically at the risk of discarding majority information."
    )
    doc.add_paragraph(
        "Anomaly Detection & Cost-Sensitive Learning: Unsupervised Anomaly Detection (Isolation Forest) isolates rare transactions via random feature "
        "partitioning without needing fraud labels. Meanwhile, Cost-Sensitive Learning modifies the training objective by penalizing "
        "false negatives (missed frauds) 577× more heavily than false positives using scale_pos_weight."
    )

    h2 = doc.add_paragraph()
    run = h2.add_run("3.2 Related Work")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "Dal Pozzolo et al. [1] conducted extensive studies on the ULB dataset, demonstrating that PR-AUC is superior to ROC-AUC under imbalance. "
        "Carcillo et al. [2] combined supervised and unsupervised models in streaming contexts. Chawla et al. [3] established SMOTE as a benchmark "
        "resampling method across imbalanced domains, while Chen & Guestrin [4] popularized regularized gradient boosting with native imbalance weights."
    )

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Table 3.1: Summary of related work on credit card fraud detection")
    run.font.bold = True

    t3 = doc.add_table(rows=1, cols=5)
    t3.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t3.rows[0].cells
    hdr[0].text = "Authors (Year)"
    hdr[1].text = "Method / Model"
    hdr[2].text = "Dataset"
    hdr[3].text = "Key Results"
    hdr[4].text = "Limitations"
    for c in hdr:
        set_cell_background(c, "D9E2F3")
        c.paragraphs[0].runs[0].font.bold = True

    lit_data = [
        ("Dal Pozzolo et al. (2015) [1]", "Under-sampling + Random Forest", "ULB Cardholders", "Showed PR-AUC superiority over ROC-AUC", "Heavy under-sampling discarded legal transaction variance"),
        ("Carcillo et al. (2018) [2]", "Hybrid Active Learning + Ensembles", "Streaming Card Data", "High recall on concept drift streams", "Complex multi-stage setup; higher latency"),
        ("Chawla et al. (2002) [3]", "SMOTE Resampling + Decision Trees", "Synthetic & Benchmark", "Substantial recall improvement across domains", "Can synthesize noisy fraud samples near class boundaries"),
        ("Chen & Guestrin (2016) [4]", "XGBoost with scale_pos_weight", "Kaggle & High-dim", "State-of-the-art tabular accuracy & fast training", "Requires careful regularization tuning"),
        ("This Project (Ravish Patel, 2026)", "Classification + Anomaly Detection + SMOTE/RUS + Cost-Sensitive XGBoost", "Kaggle / ULB (284k)", "Recall: 87.8%, PR-AUC: 0.8614, sub-15ms Live Web Demo", "PCA components V1-V28 anonymized at source"),
    ]
    for r in lit_data:
        row = t3.add_row().cells
        for i, val in enumerate(r):
            row[i].text = val

    h2 = doc.add_paragraph()
    run = h2.add_run("3.3 Research Gap")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "Many academic notebooks stop at printing Accuracy scores or applying SMOTE prior to train-test splitting, which introduces severe data leakage. "
        "This project solves those gaps by enforcing strict leakage-free preprocessing, comparing all three core techniques side-by-side (Classification, "
        "Anomaly Detection, and Data Balancing), evaluating honestly with PR-AUC, and deploying an interactive web UI."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 4: PROPOSED METHODOLOGY
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("4. Proposed Methodology")
    run.font.size = Pt(14)
    run.font.bold = True

    h2 = doc.add_paragraph()
    run = h2.add_run("4.1 Overview & System Architecture")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "The proposed architecture processes credit card transactions through eight systematic stages: data ingestion with Pandas, integrity verification, "
        "outlier-resilient scaling with Scikit-Learn RobustScaler, stratified 80:20 partitioning, data balancing (SMOTE and RUS), multi-paradigm model "
        "benchmarking (Classification and Anomaly Detection), PR-AUC evaluation with Matplotlib visualizations, and real-time Streamlit deployment."
    )

    add_figure(doc, "reports/figures/architecture_diagram.png", "Figure 1: Overall architecture and workflow of the proposed PBL-11 system", 5.5)

    h2 = doc.add_paragraph()
    run = h2.add_run("4.2 Step-by-Step Workflow")
    run.font.size = Pt(12)
    run.font.bold = True
    wf_steps = [
        "1. Data Ingestion: Load data/creditcard.csv containing 284,807 transactions using Pandas and verify schema and zero nulls.",
        "2. Exploratory Analysis: Inspect class imbalance (0.173% fraud), skewed Amount range, V14 distribution, and correlations via Matplotlib/Seaborn.",
        "3. Outlier-Resistant Preprocessing: Apply RobustScaler to Amount and Time after splitting so median/IQR statistics do not leak from test data.",
        "4. Stratified Partitioning: Split dataset into 80% Training (227,845 records) and 20% Holdout Testing (56,962 records) preserving the exact fraud rate.",
        "5. Data Balancing: Generate SMOTE (454,902 balanced rows) and Random Under-Sampling (788 balanced rows) exclusively from the training partition.",
        "6. Multi-Model Training: Benchmark Linear Classification (LogReg), Bagging (Random Forest), Gradient Boosting (Cost-Sensitive XGBoost), and Anomaly Detection (Isolation Forest).",
        "7. Metric Evaluation: Compute Accuracy, Precision, Recall, F1-Score, PR-AUC, ROC-AUC, and Confusion Matrices on the pristine test partition.",
        "8. Deployment: Serialize the winning model (XGBoost) and preprocessor with joblib and serve predictions via Streamlit."
    ]
    for s in wf_steps:
        doc.add_paragraph(s)

    h2 = doc.add_paragraph()
    run = h2.add_run("4.3 Why This Approach?")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "Benchmarking naive, oversampled (SMOTE), undersampled (RUS), unsupervised anomaly detection (Isolation Forest), and cost-sensitive gradient boosting "
        "on an identical untouched test set reveals the real operational trade-off between fraud catch rate (Recall) and customer friction (False Alarms)."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 5: DATASET DESCRIPTION AND PREPROCESSING
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("5. Dataset Description and Preprocessing")
    run.font.size = Pt(14)
    run.font.bold = True

    h2 = doc.add_paragraph()
    run = h2.add_run("5.1 Dataset Source and Origin")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "The dataset was collected by the Machine Learning Group at Université Libre de Bruxelles (ULB) and Worldline, hosted on Kaggle at "
        "https://www.kaggle.com/mlg-ulb/creditcardfraud. It contains 284,807 credit card transactions made by European cardholders in September 2013 over 48 hours."
    )

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Table 5.1: Attribute description of the Credit Card Fraud dataset")
    run.font.bold = True

    t5 = doc.add_table(rows=1, cols=4)
    t5.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t5.rows[0].cells
    hdr[0].text = "No."
    hdr[1].text = "Attribute"
    hdr[2].text = "Type"
    hdr[3].text = "Description & Observed Range"
    for c in hdr:
        set_cell_background(c, "D9E2F3")
        c.paragraphs[0].runs[0].font.bold = True

    attr_info = [
        ("1", "Time", "Numeric (Float/Int)", "Elapsed seconds from initial transaction (0 to 172,792 s over 48 hours)"),
        ("2–29", "V1 to V28", "Numeric (Float)", "28 orthogonal principal components obtained via PCA for cardholder privacy"),
        ("30", "Amount", "Numeric (Float)", "Transaction monetary value ($0.00 to $25,691.16, heavily right-skewed; median $22.00)"),
        ("31", "Class", "Binary Target", "Ground truth label: 0 = Legitimate (284,315), 1 = Fraudulent (492)")
    ]
    for r in attr_info:
        row = t5.add_row().cells
        for i, val in enumerate(r):
            row[i].text = val

    add_figure(doc, "reports/figures/class_distribution.png", "Figure 2: Transaction class distribution (0.173% fraud vs 99.827% legitimate)", 5.0)
    add_figure(doc, "reports/figures/amount_distribution.png", "Figure 3: Transaction amount distribution by class (showing skewness)", 5.0)
    add_figure(doc, "reports/figures/v14_distribution.png", "Figure 4: Distribution of latent feature V14 across legitimate and fraud classes", 5.0)
    add_figure(doc, "reports/figures/correlation_heatmap.png", "Figure 5: Correlation heatmap of key attributes with target fraud class", 5.2)

    h2 = doc.add_paragraph()
    run = h2.add_run("5.8 Preprocessing Pipeline (RobustScaler)")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "Why RobustScaler? Features V1 through V28 are already zero-centered orthogonal PCA components. "
        "However, Amount spans $0.00 to $25,691.16 with extreme upper outliers, and Time spans 0 to 172,792 seconds. "
        "StandardScaler uses mean and standard deviation, both of which distort under financial spikes. "
        "Scikit-Learn's RobustScaler centers around the Median and scales by the Interquartile Range (IQR = Q3 - Q1), making it immune to outliers."
    )

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Table 5.2: Stratified 80:20 train-test partition & resampled training sets")
    run.font.bold = True

    t_split = doc.add_table(rows=1, cols=5)
    t_split.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t_split.rows[0].cells
    hdr[0].text = "Partition / Variant"
    hdr[1].text = "Legitimate (0)"
    hdr[2].text = "Fraudulent (1)"
    hdr[3].text = "Total Records"
    hdr[4].text = "Purpose"
    for c in hdr:
        set_cell_background(c, "D9E2F3")
        c.paragraphs[0].runs[0].font.bold = True

    split_data = [
        ("Training Set (80%)", "227,451", "394", "227,845", "Imbalanced baseline, Random Forest, XGBoost, Isolation Forest"),
        ("Train Balanced (SMOTE)", "227,451", "227,451", "454,902", "Synthetic oversampling (50% / 50%) for Logistic Regression (SMOTE)"),
        ("Train Balanced (RUS)", "394", "394", "788", "Random Under-Sampling (50% / 50%) for Logistic Regression (RUS)"),
        ("Holdout Test Set (20%)", "56,864", "98", "56,962", "Pristine evaluation partition only (zero synthetic points)"),
        ("Full Dataset", "284,315", "492", "284,807", "Original Kaggle / ULB cardholder dataset"),
    ]
    for r in split_data:
        row = t_split.add_row().cells
        for i, val in enumerate(r):
            row[i].text = val

    h2 = doc.add_paragraph()
    run = h2.add_run("5.10 Data Leakage Prevention Check")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "A common flaw in imbalanced ML pipelines is applying SMOTE or fitting scalers before train-test splitting, which leaks validation statistics and synthetic "
        "neighbors into the test set. In this implementation (src/preprocess.py), train_test_split runs first; RobustScaler fits strictly on X_train; and SMOTE / RUS "
        "only touch X_train, preserving X_test as an honest simulation of live production banking traffic."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 6: MACHINE LEARNING MODELS
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("6. Machine Learning Models")
    run.font.size = Pt(14)
    run.font.bold = True

    doc.add_paragraph(
        "To thoroughly demonstrate all three PBL-11 skills—Classification, Anomaly Detection, and Data Balancing—seven distinct modeling "
        "configurations were trained and evaluated on the identical holdout test split:"
    )
    doc.add_paragraph(
        "6.1 Logistic Regression (Standard Baseline): Linear probability model trained on raw imbalanced training data (227,845 rows) using Scikit-Learn.\n"
        "6.2 Logistic Regression (SMOTE Oversampling): Linear classifier trained after synthesizing 227,057 minority fraud neighbors (454,902 rows).\n"
        "6.3 Logistic Regression (RUS Undersampling): Linear classifier trained on balanced majority-undersampled pairs (788 rows).\n"
        "6.4 Logistic Regression (Cost-Weighted): Linear classifier optimizing weighted cross-entropy with class_weight='balanced'.\n"
        "6.5 Random Forest (Balanced Subsample): Bagging ensemble of 100 decorrelated trees (max_depth=12) using per-tree bootstrap class balancing.\n"
        "6.6 XGBoost (Cost-Sensitive): Gradient boosted decision trees configured with scale_pos_weight = 577.3 (120 trees, max_depth=5, lr=0.08).\n"
        "6.7 Isolation Forest (Anomaly Detection): Unsupervised Scikit-Learn anomaly detector (100 iTrees, contamination=0.00173) requiring zero fraud labels during training."
    )

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Table 6.1: Summary of Classification, Anomaly Detection & Data Balancing Models")
    run.font.bold = True

    t61 = doc.add_table(rows=1, cols=4)
    t61.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t61.rows[0].cells
    hdr[0].text = "Model Configuration"
    hdr[1].text = "Skill / Paradigm"
    hdr[2].text = "Data Balancing Strategy"
    hdr[3].text = "Primary Advantage / Trade-Off"
    for c in hdr:
        set_cell_background(c, "D9E2F3")
        c.paragraphs[0].runs[0].font.bold = True

    m_data = [
        ("Logistic Regression (Standard)", "Classification (Linear)", "None (Unbalanced)", "High precision (82.9%) but misses 35 of 98 frauds"),
        ("Logistic Regression (SMOTE)", "Classification + Balancing", "SMOTE Oversampling (1:1)", "High recall (91.8%), elevated false alarms (1,439 FP)"),
        ("Logistic Regression (RUS)", "Classification + Balancing", "Random Under-Sampling (1:1)", "Fastest (0.00s), high recall (91.8%), 2,254 false alarms"),
        ("Logistic Regression (Cost-Weighted)", "Classification + Balancing", "class_weight='balanced'", "High recall without synthetic data overhead"),
        ("Random Forest (Balanced Subsample)", "Classification (Bagging)", "class_weight='balanced_subsample'", "Strong precision (84.0%) and F1 (0.8229), only 15 FP"),
        ("XGBoost (Cost-Sensitive)", "Classification (Boosting)", "scale_pos_weight = 577.3", "Highest PR-AUC (0.8614), catches 86/98 frauds, 62 FP"),
        ("Isolation Forest", "Anomaly Detection (Unsupervised)", "Contamination = 0.00173", "Detects unseen zero-day anomalies without class labels"),
    ]
    for r in m_data:
        row = t61.add_row().cells
        for i, val in enumerate(r):
            row[i].text = val

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 7: IMPLEMENTATION AND EXPERIMENTAL SETUP
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("7. Implementation and Experimental Setup")
    run.font.size = Pt(14)
    run.font.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Table 7.1: Hardware and software environment")
    run.font.bold = True

    t71 = doc.add_table(rows=1, cols=2)
    t71.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t71.rows[0].cells
    hdr[0].text = "Component"
    hdr[1].text = "Specification"
    for c in hdr:
        set_cell_background(c, "D9E2F3")
        c.paragraphs[0].runs[0].font.bold = True

    env_data = [
        ("Operating System", "macOS / Linux / Windows 11"),
        ("Processor / RAM", "Apple Silicon / Multi-core x86_64, 8GB+ RAM"),
        ("Programming Language", "Python 3.9+"),
        ("Core Libraries (Required Tools)", "scikit-learn 1.6.1, pandas 2.3.3, matplotlib 3.9.4"),
        ("Balancing & Boosting Extensions", "imbalanced-learn 0.12.4, xgboost 2.1.4, numpy 2.0.2, seaborn 0.13.2"),
        ("Web Deployment Framework", "Streamlit 1.50.0, joblib 1.5.3")
    ]
    for r in env_data:
        row = t71.add_row().cells
        row[0].text = r[0]
        row[1].text = r[1]

    doc.add_paragraph()
    h2 = doc.add_paragraph()
    run = h2.add_run("7.2 Project Repository Structure")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "• data/creditcard.csv — Official Kaggle ULB dataset (284,807 rows, 31 columns).\n"
        "• src/data_loader.py — Pandas CSV loader and dataset integrity profiler.\n"
        "• src/preprocess.py — FraudDataPreprocessor (RobustScaler) plus SMOTE and RUS balancing.\n"
        "• src/models.py — Classifier and anomaly detector factory.\n"
        "• src/evaluate.py — Scikit-Learn metric computation and Matplotlib confusion/PR/ROC plotting.\n"
        "• train_and_evaluate.py — End-to-end 5-step execution, serialization, and CSV/figure exporter.\n"
        "• generate_report_charts.py — Matplotlib/Seaborn EDA and benchmark chart generator.\n"
        "• app.py — Interactive Streamlit dashboard for live transaction risk scoring (<15 ms)."
    )

    h2 = doc.add_paragraph()
    run = h2.add_run("7.5 Evaluation Metrics Formulation")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "For imbalanced fraud detection, the confusion matrix breaks down into:\n"
        "• True Positive (TP): Fraudulent transaction correctly flagged as fraud.\n"
        "• True Negative (TN): Legitimate transaction correctly cleared.\n"
        "• False Positive (FP): Legitimate transaction wrongly flagged as fraud (False Alarm).\n"
        "• False Negative (FN): Fraudulent transaction missed by the model (Direct Financial Loss).\n\n"
        "Accuracy = (TP + TN) / (TP + TN + FP + FN)\n"
        "Precision = TP / (TP + FP)\n"
        "Recall (Catch Rate) = TP / (TP + FN)\n"
        "F1-Score = 2 × (Precision × Recall) / (Precision + Recall)\n"
        "PR-AUC = Average Precision across all decision thresholds (Gold Standard under extreme imbalance)"
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 8: RESULTS, EVALUATION AND DISCUSSION
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("8. Results, Evaluation and Discussion")
    run.font.size = Pt(14)
    run.font.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Table 8.1: Empirical performance of all 7 models on unseen test set (56,962 transactions, 98 frauds)")
    run.font.bold = True

    t81 = doc.add_table(rows=1, cols=8)
    t81.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t81.rows[0].cells
    hdr[0].text = "Model Name"
    hdr[1].text = "Acc."
    hdr[2].text = "Prec."
    hdr[3].text = "Recall"
    hdr[4].text = "F1"
    hdr[5].text = "PR-AUC"
    hdr[6].text = "Caught (TP/98)"
    hdr[7].text = "FP"
    for c in hdr:
        set_cell_background(c, "D9E2F3")
        c.paragraphs[0].runs[0].font.bold = True

    results_data = [
        ("Logistic Regression (Standard)", "0.9992", "0.8289", "0.6429", "0.7241", "0.7388", "63 / 98", "13"),
        ("Logistic Regression (SMOTE)", "0.9746", "0.0589", "0.9184", "0.1106", "0.7251", "90 / 98", "1,439"),
        ("Logistic Regression (RUS)", "0.9603", "0.0384", "0.9184", "0.0737", "0.6933", "90 / 98", "2,254"),
        ("Logistic Regression (Cost-Weighted)", "0.9755", "0.0609", "0.9184", "0.1142", "0.7175", "90 / 98", "1,388"),
        ("Random Forest (Balanced Subsample)", "0.9994", "0.8404", "0.8061", "0.8229", "0.8251", "79 / 98", "15"),
        ("XGBoost (Cost-Sensitive)", "0.9987", "0.5811", "0.8776", "0.6992", "0.8614", "86 / 98", "62"),
        ("Isolation Forest (Anomaly Detection)", "0.9976", "0.3048", "0.3265", "0.3153", "0.1916", "32 / 98", "73"),
    ]
    for r in results_data:
        row = t81.add_row().cells
        for i, val in enumerate(r):
            row[i].text = val
        if "XGBoost" in r[0]:
            for c in row:
                set_cell_background(c, "E2EFDA")

    doc.add_paragraph(
        "\nKey Empirical Findings: While SMOTE, RUS, and Cost-Weighted Logistic Regression all capture 90/98 frauds (91.84% Recall), "
        "random under-sampling discards 99.8% of normal transaction patterns and produces 2,254 false alarms (3.84% Precision). "
        "Cost-Sensitive XGBoost achieves the best overall ranking discrimination (PR-AUC = 0.8614, ROC-AUC = 0.9800), catching 86 of 98 frauds "
        "(87.76% Recall) while keeping false alarms down to 62 across 56,864 legitimate transactions."
    )

    add_figure(doc, "reports/figures/model_comparison_bar.png", "Figure 6: Comparison of all 7 models across Accuracy, Precision, and Recall", 5.5)
    add_figure(doc, "reports/figures/final_confusion_matrix.png", "Figure 7: Confusion matrix of champion model (Cost-Sensitive XGBoost) on holdout test set", 4.2)
    add_figure(doc, "reports/figures/feature_importance.png", "Figure 8: Top 15 predictive features by importance in Cost-Sensitive XGBoost", 5.2)
    add_figure(doc, "reports/figures/pr_curves.png", "Figure 9: Precision-Recall curves across all 7 benchmark models", 5.0)
    add_figure(doc, "reports/figures/roc_curves.png", "Figure 10: ROC curves comparing supervised classifiers and Isolation Forest anomaly detector", 5.0)
    add_figure(doc, "reports/figures/confusion_matrices.png", "Figure 11: Side-by-side confusion matrix comparison for all 7 benchmark experiments", 6.0)

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 9: CONCLUSION AND FUTURE SCOPE
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("9. Conclusion and Future Scope")
    run.font.size = Pt(14)
    run.font.bold = True

    h2 = doc.add_paragraph()
    run = h2.add_run("9.1 Conclusion")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "In this project (PBL-11), I designed, implemented, and empirically benchmarked an end-to-end Machine Learning pipeline for Credit Card Fraud Detection "
        "on 284,807 European transactions using Python, Scikit-Learn, Pandas, and Matplotlib. Demonstrating Classification, Anomaly Detection, and Data Balancing "
        "under strict leakage-free partitioning proved that naive accuracy hides missed fraud and aggressive undersampling (RUS) causes unacceptable false alarms."
    )
    doc.add_paragraph(
        "Cost-Sensitive XGBoost emerged as the optimal production model, catching 86 out of 98 fraud attempts (87.8% Recall) with a PR-AUC of 0.8614 "
        "and inference latency under 15 milliseconds inside the interactive Streamlit dashboard."
    )

    h2 = doc.add_paragraph()
    run = h2.add_run("9.2 Future Scope")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "• Graph Neural Networks (GNNs): Incorporating cardholder-merchant bipartite graph networks to detect coordinated fraud rings.\n"
        "• Distributed Streaming Architecture: Deploying the XGBoost model with Apache Kafka and Apache Flink for sub-millisecond payment gateway throughput.\n"
        "• Explainable AI (SHAP): Embedding per-transaction SHAP waterfall attribution plots for fraud analyst dispute triage."
    )

    h2 = doc.add_paragraph()
    run = h2.add_run("9.3 Practical Learnings & Takeaways")
    run.font.size = Pt(12)
    run.font.bold = True
    doc.add_paragraph(
        "Through this solo PBL project, I mastered diagnosing the Accuracy Paradox, implementing RobustScaler for skewed financial distributions, "
        "enforcing leakage-free train-test splits prior to SMOTE/RUS balancing, interpreting Precision-Recall curves, and deploying serialized Scikit-Learn/XGBoost artifacts."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 10: REFERENCES
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("10. References")
    run.font.size = Pt(14)
    run.font.bold = True

    refs = [
        "[1] A. Dal Pozzolo, O. Caelen, R. A. Johnson, and G. Bontempi, “Calibrating probability with undersampling for unbalanced classification,” in IEEE Symposium Series on Computational Intelligence, pp. 159–166, 2015.",
        "[2] F. Carcillo, Y. A. Le Borgne, O. Caelen, and G. Bontempi, “Streaming active learning, chickpea and credit card fraud detection,” Information Sciences, vol. 492, pp. 229–248, 2018.",
        "[3] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, “SMOTE: synthetic minority over-sampling technique,” Journal of Artificial Intelligence Research, vol. 16, pp. 321–357, 2002.",
        "[4] T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785–794, 2016.",
        "[5] F. T. Liu, K. M. Ting, and Z. H. Zhou, “Isolation forest,” in IEEE International Conference on Data Mining, pp. 413–422, 2008.",
        "[6] L. Breiman, “Random forests,” Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.",
        "[7] F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
        "[8] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, “Leakage in data mining: Formulation, detection, and avoidance,” ACM Transactions on Knowledge Discovery from Data, vol. 6, no. 4, pp. 1–21, 2012.",
        "[9] J. Davis and M. Goadrich, “The relationship between Precision-Recall and ROC curves,” in ACM International Conference on Machine Learning, pp. 233–240, 2006.",
        "[10] H. He and E. A. Garcia, “Learning from imbalanced data,” IEEE Transactions on Knowledge and Data Engineering, vol. 21, no. 9, pp. 1263–1284, 2009.",
        "[11] G. Lemaître, F. Nogueira, and C. K. Aridas, “Imbalanced-learn: A python toolbox to tackle the curse of imbalanced datasets in machine learning,” Journal of Machine Learning Research, vol. 18, no. 17, pp. 1–5, 2017.",
        "[12] J. H. Friedman, “Greedy function approximation: A gradient boosting machine,” Annals of Statistics, pp. 1189–1232, 2001.",
        "[13] W. McKinney, “Data structures for statistical computing in Python (Pandas),” in Proceedings of the 9th Python in Science Conference, pp. 56–61, 2010.",
        "[14] ULB Machine Learning Group, “Credit Card Fraud Detection Dataset,” Kaggle, https://www.kaggle.com/mlg-ulb/creditcardfraud."
    ]
    for rf in refs:
        doc.add_paragraph(rf)

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 11: RELEVANT SOURCE CODE AND OUTPUT SCREENSHOTS
    # =========================================================================
    h1 = doc.add_paragraph()
    run = h1.add_run("11. Relevant Source Code and Output Screenshots")
    run.font.size = Pt(14)
    run.font.bold = True

    def add_code_listing(title: str, code: str):
        h = doc.add_paragraph()
        r = h.add_run(title)
        r.font.bold = True
        p_code = doc.add_paragraph(code)
        p_code.runs[0].font.name = "Courier New"
        p_code.runs[0].font.size = Pt(9.0)

    add_code_listing(
        "Listing 1: Outlier-Resistant Preprocessing, Leakage Shield & Data Balancing (src/preprocess.py)",
        """class FraudDataPreprocessor:
    def __init__(self, time_col="Time", amount_col="Amount", target_col="Class"):
        self.time_col = time_col
        self.amount_col = amount_col
        self.target_col = target_col
        self.amount_scaler = RobustScaler()
        self.time_scaler = RobustScaler()

    def fit_transform_split(self, df, test_size=0.20, random_state=42):
        X = df.drop(columns=[self.target_col]).copy()
        y = df[self.target_col].copy()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        # Scalers fitted strictly on training partition to guarantee zero data leakage
        X_train_scaled, X_test_scaled = X_train.copy(), X_test.copy()
        X_train_scaled["Amount_scaled"] = self.amount_scaler.fit_transform(X_train[["Amount"]])
        X_train_scaled["Time_scaled"] = self.time_scaler.fit_transform(X_train[["Time"]])
        X_test_scaled["Amount_scaled"] = self.amount_scaler.transform(X_test[["Amount"]])
        X_test_scaled["Time_scaled"] = self.time_scaler.transform(X_test[["Time"]])
        X_train_scaled.drop(columns=["Amount", "Time"], inplace=True)
        X_test_scaled.drop(columns=["Amount", "Time"], inplace=True)
        return X_train_scaled, X_test_scaled, y_train, y_test"""
    )

    add_code_listing(
        "Listing 2: Classification & Anomaly Detection Model Factory (src/models.py)",
        """def get_models(scale_pos_weight: float = 578.0, random_state: int = 42):
    models = {
        "Logistic Regression (Baseline)": LogisticRegression(max_iter=1000, random_state=random_state),
        "Logistic Regression (Balanced)": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=100, max_depth=12, class_weight="balanced_subsample", random_state=random_state, n_jobs=-1
        ),
        "Isolation Forest (Anomaly Detection)": IsolationForest(
            contamination=0.00173, n_estimators=100, random_state=random_state, n_jobs=-1
        )
    }
    if HAS_XGBOOST:
        models["XGBoost (Cost-Sensitive)"] = XGBClassifier(
            n_estimators=120, max_depth=5, learning_rate=0.08,
            scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1
        )
    return models"""
    )

    add_code_listing(
        "Listing 3: SMOTE, RUS Balancing & Cost-Sensitive XGBoost Pipeline (train_and_evaluate.py)",
        """X_train_smote, y_train_smote = apply_smote(X_train, y_train, random_state=42)
X_train_rus, y_train_rus = apply_undersampling(X_train, y_train, random_state=42)
scale_pos = (len(y_train) - y_train.sum()) / y_train.sum()  # 577.3

for exp in experiments:
    model = exp["model"]
    if exp["is_anomaly"]:
        model.fit(exp["X_tr"])
    else:
        model.fit(exp["X_tr"], exp["y_tr"])
    res = evaluate_classifier(exp["name"], model, X_test, y_test, is_anomaly_detector=exp["is_anomaly"])"""
    )

    add_code_listing(
        "Listing 4: Interactive Risk Scoring & Card Freezing Policy (app.py)",
        """X_in = preprocessor.transform_single_transaction(row_dict)
fraud_score = float(model.predict_proba(X_in)[0, 1])

if fraud_score >= 0.70:
    st.markdown(f"HIGH RISK: FRAUD DETECTED ({fraud_score * 100:.1f}%) — DECLINE & FREEZE CARD")
elif fraud_score >= 0.30:
    st.markdown(f"MODERATE RISK: SUSPICIOUS ({fraud_score * 100:.1f}%) — STEP-UP 2FA / OTP REQUIRED")
else:
    st.markdown(f"LOW RISK: AUTHENTIC ({(1 - fraud_score) * 100:.1f}% Safe) — APPROVED (FRICTIONLESS)")"""
    )

    doc.add_page_break()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("System Execution, IDE & Live Dashboard Output Screenshots\n")
    run.font.size = Pt(13)
    run.font.bold = True

    add_figure(doc, "reports/figures/console_execution_clean.png", "Figure 12: Terminal Execution Output of train_and_evaluate.py showing all 7 Benchmark Models", 5.6)
    add_figure(doc, "reports/figures/ide_workspace_clean.png", "Figure 13: IDE Workspace showing Project Directory Structure, src/ Modules, and README", 5.5)
    add_figure(doc, "reports/figures/dashboard_benchmarks_clean.png", "Figure 14: Streamlit Dashboard – Model Benchmark Table and Matplotlib Evaluation Charts", 5.5)
    add_figure(doc, "reports/figures/dashboard_ready_clean.png", "Figure 15: Live Streamlit Web Dashboard – Ready to Scan State", 5.5)
    add_figure(doc, "reports/figures/dashboard_fraud_alert_clean.png", "Figure 16: Live Streamlit Web Dashboard – Real-Time Fraud Detected (99.5% Confidence, Card Freeze)", 5.5)

    output_path = "docs/Credit_Card_Fraud_Detection_PBL_Report.docx"
    doc.save(output_path)
    print(f"Report successfully generated at: {output_path}")


if __name__ == "__main__":
    create_report()

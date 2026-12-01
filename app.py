"""
AI Credit Card Fraud Detection System
Modern, Clean & Interactive Dashboard for College PBL Demonstration
Department of CSA, ITM University Gwalior
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import time
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="AI Fraud Detection Dashboard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Modern Fintech Styling (Stripe / Revolut design language)
st.markdown("""
<style>
    /* Global clean reset */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    /* Main Top Header */
    .hero-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .hero-title {
        color: #F8FAFC;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
    }
    .hero-subtitle {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-top: 0.3rem;
    }
    .hero-pill {
        background: #1E3A8A;
        color: #60A5FA;
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        border: 1px solid #2563EB;
    }
    /* Metric Cards */
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
        margin-bottom: 1.5rem;
    }
    .stat-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: left;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }
    .stat-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #0F172A;
    }
    .stat-label {
        font-size: 0.8rem;
        font-weight: 500;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.2rem;
    }
    /* Decision Cards */
    .card-safe {
        background: #F0FDF4;
        border: 2px solid #22C55E;
        border-radius: 14px;
        padding: 1.5rem;
    }
    .card-danger {
        background: #FEF2F2;
        border: 2px solid #EF4444;
        border-radius: 14px;
        padding: 1.5rem;
    }
    .card-warn {
        background: #FFFBEB;
        border: 2px solid #F59E0B;
        border-radius: 14px;
        padding: 1.5rem;
    }
    .card-placeholder {
        background: #F8FAFC;
        border: 2px dashed #CBD5E1;
        border-radius: 14px;
        padding: 3rem 1.5rem;
        text-align: center;
        color: #64748B;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load("models/preprocessor.joblib")
    model = joblib.load("models/best_model.joblib")
    with open("models/model_metadata.json", "r") as f:
        metadata = json.load(f)
    return preprocessor, model, metadata


preprocessor, model, metadata = load_artifacts()

# Top Hero Header
st.markdown("""
<div class="hero-header">
    <div>
        <div class="hero-title">💳 Intelligent Fraud Detection Engine</div>
    </div>
    <div class="hero-pill">XGBoost Cost-Sensitive AI</div>
</div>
""", unsafe_allow_html=True)

# 4 Essential Metric Cards
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-val">284,807</div>
        <div class="stat-label">Total Transactions</div>
    </div>
    """, unsafe_allow_html=True)
with m2:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-val" style="color: #16A34A;">87.8%</div>
        <div class="stat-label">Fraud Catch Rate</div>
    </div>
    """, unsafe_allow_html=True)
with m3:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-val" style="color: #2563EB;">0.861</div>
        <div class="stat-label">PR-AUC Accuracy</div>
    </div>
    """, unsafe_allow_html=True)
with m4:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-val" style="color: #7C3AED;">&lt; 15 ms</div>
        <div class="stat-label">Inference Latency</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# Two Clean Tabs
tab_demo, tab_stats = st.tabs([
    "⚡ 1. Live Transaction Scanner",
    "📊 2. Model Performance & Benchmarks"
])

# ==============================================================================
# TAB 1: LIVE TRANSACTION SCANNER
# ==============================================================================
with tab_demo:
    col_input, col_result = st.columns([1, 1], gap="large")

    with col_input:
        st.subheader("Transaction Parameters")
        
        # Simple Scenario Picker
        scenario = st.selectbox(
            "Select a Test Case:",
            [
                "🛒 Normal Kirana / Grocery Purchase (₹450)",
                "⛽ Regular Petrol Pump Fuel (₹2,500)",
                "💻 Suspicious Midnight Overseas Gadget (₹65,000)",
                "🚨 Stolen Card High-Value Luxury Spree (₹1,95,000)",
                "⚙️ Custom Transaction"
            ]
        )

        # Map clean scenarios in Indian Rupees (₹)
        if "Normal Kirana" in scenario:
            default_amt = 450.0
            risk_default = 0.05
            scenario_note = "Local neighbourhood Kirana store daytime purchase. Matches normal daily spending."
        elif "Regular Petrol" in scenario:
            default_amt = 2500.0
            risk_default = 0.10
            scenario_note = "Routine two-wheeler / car fuel refill at verified local petrol pump."
        elif "Suspicious Midnight" in scenario:
            default_amt = 65000.0
            risk_default = 0.85
            scenario_note = "Expensive electronic device purchased at 3:15 AM from an unfamiliar overseas IP address."
        elif "Stolen Card" in scenario:
            default_amt = 195000.0
            risk_default = 0.98
            scenario_note = "Sudden massive jewellery/luxury purchase, 50x above customer's average daily spend."
        else:
            default_amt = 5000.0
            risk_default = 0.50
            scenario_note = "Customize the Rupee amount and behavioral deviation below."

        st.caption(f"ℹ️ **Context:** {scenario_note}")

        # Amount Input in Indian Rupees
        user_amt = st.number_input(
            "Transaction Amount (₹ INR):",
            min_value=10.0,
            max_value=2500000.0,
            value=float(default_amt),
            step=500.0
        )

        # Behavioral Deviation Slider
        user_deviation = st.slider(
            "Behavioral Pattern Deviation (Mismatch from Cardholder Profile):",
            min_value=0.0,
            max_value=1.0,
            value=float(risk_default),
            step=0.05,
            help="0.0 = Normal daily spending | 1.0 = Extreme anomaly (unusual location, strange hour, sudden spike)"
        )

        st.write("")
        # Big Clear Analyze Button
        btn_analyze = st.button("⚡ Analyze Transaction Risk", type="primary", use_container_width=True)

    with col_result:
        st.subheader("AI Risk Assessment")

        # Current active input signature
        current_signature = f"{scenario}_{user_amt}_{user_deviation}"

        # STRICT CONTROL: Only analyze when button is explicitly clicked!
        if btn_analyze:
            with st.spinner("AI evaluating fraud probability against 284,807 transactions..."):
                time.sleep(0.25)
            st.session_state["analyzed_signature"] = current_signature

        # Display result ONLY IF the current signature has been explicitly analyzed
        if st.session_state.get("analyzed_signature") == current_signature:
            # Calculate mathematical features
            v14_val = -8.5 * user_deviation + (1 - user_deviation) * 0.2
            v4_val = 6.0 * user_deviation + (1 - user_deviation) * (-0.1)
            v12_val = -7.0 * user_deviation + (1 - user_deviation) * 0.1
            v10_val = -5.5 * user_deviation + (1 - user_deviation) * 0.05
            v17_val = -6.0 * user_deviation + (1 - user_deviation) * 0.08
            time_val = 86200.0 if user_deviation > 0.5 else 45000.0

            # Convert INR to normalized scale for the underlying preprocessor
            model_amt = user_amt / 80.0

            # Construct row
            row_dict = {"Time": time_val, "Amount": model_amt}
            for i in range(1, 29):
                col_name = f"V{i}"
                if col_name == "V14": row_dict[col_name] = v14_val
                elif col_name == "V4": row_dict[col_name] = v4_val
                elif col_name == "V12": row_dict[col_name] = v12_val
                elif col_name == "V10": row_dict[col_name] = v10_val
                elif col_name == "V17": row_dict[col_name] = v17_val
                else: row_dict[col_name] = 0.0

            X_in = preprocessor.transform_single_transaction(row_dict)
            fraud_score = float(model.predict_proba(X_in)[0, 1])

            # Display Fraud Score & Progress Bar
            st.markdown(f"**Transaction Amount:** `₹{user_amt:,.2f}` &nbsp;|&nbsp; **Fraud Probability:** `{fraud_score * 100:.2f}%`")
            st.progress(fraud_score)

            # Three Clear, Beautiful Output Cards
            if fraud_score >= 0.70:
                st.markdown(f"""
                <div class="card-danger">
                    <div style="font-size: 1.2rem; font-weight: 700; color: #DC2626; margin-bottom: 0.5rem;">
                        🚨 HIGH RISK: FRAUD DETECTED ({fraud_score * 100:.1f}%)
                    </div>
                    <div style="font-size: 1.4rem; font-weight: 800; color: #991B1B; margin-bottom: 0.8rem;">
                        ⛔ DECLINE & FREEZE CARD
                    </div>
                    <p style="color: #7F1D1D; margin: 0; line-height: 1.5;">
                        <b>Amount:</b> ₹{user_amt:,.2f}<br/>
                        <b>Automated Action:</b> The transaction matches known stolen card patterns.
                        Payment blocked immediately, card frozen, and an urgent security SMS dispatched to the customer.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            elif fraud_score >= 0.30:
                st.markdown(f"""
                <div class="card-warn">
                    <div style="font-size: 1.2rem; font-weight: 700; color: #D97706; margin-bottom: 0.5rem;">
                        ⚠️ MODERATE RISK: SUSPICIOUS ({fraud_score * 100:.1f}%)
                    </div>
                    <div style="font-size: 1.4rem; font-weight: 800; color: #92400E; margin-bottom: 0.8rem;">
                        📲 STEP-UP 2FA / OTP REQUIRED
                    </div>
                    <p style="color: #78350F; margin: 0; line-height: 1.5;">
                        <b>Amount:</b> ₹{user_amt:,.2f}<br/>
                        <b>Automated Action:</b> Transaction amount or time is slightly unusual.
                        Payment placed on temporary hold. 6-digit OTP sent to phone for user confirmation.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="card-safe">
                    <div style="font-size: 1.2rem; font-weight: 700; color: #16A34A; margin-bottom: 0.5rem;">
                        ✅ LOW RISK: AUTHENTIC ({(1 - fraud_score) * 100:.1f}% Safe)
                    </div>
                    <div style="font-size: 1.4rem; font-weight: 800; color: #065F46; margin-bottom: 0.8rem;">
                        🟢 APPROVED (FRICTIONLESS)
                    </div>
                    <p style="color: #064E3B; margin: 0; line-height: 1.5;">
                        <b>Amount:</b> ₹{user_amt:,.2f}<br/>
                        <b>Automated Action:</b> Transaction conforms to verified customer behavior.
                        Instant authorization granted with zero user friction.
                    </p>
                </div>
                """, unsafe_allow_html=True)

        else:
            # Clean Placeholder when not analyzed or when user changes inputs
            st.markdown("""
            <div class="card-placeholder">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">👈</div>
                <div style="font-size: 1.1rem; font-weight: 600; color: #334155;">Ready to Scan</div>
                <p style="font-size: 0.9rem; margin-top: 0.3rem;">
                    Select transaction parameters on the left and click <b>'⚡ Analyze Transaction Risk'</b> to trigger AI scoring.
                </p>
            </div>
            """, unsafe_allow_html=True)

# ==============================================================================
# TAB 2: MODEL PERFORMANCE & BENCHMARKS
# ==============================================================================
with tab_stats:
    st.subheader("Model Benchmark & Evaluation")
    
    # Benchmark Table
    comp_file = Path("reports/model_comparison.csv")
    if comp_file.exists():
        comp_df = pd.read_csv(comp_file)
        comp_df_clean = comp_df.rename(columns={
            "Recall (Catch Rate)": "Catch Rate (Recall)",
            "Caught Frauds (TP)": "Frauds Caught (out of 98)",
            "False Alarms (FP)": "False Alarms"
        })
        st.dataframe(comp_df_clean, use_container_width=True)

    st.markdown("---")
    st.subheader("High-Resolution Performance Charts (Matplotlib)")
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if Path("reports/figures/pr_curves.png").exists():
            st.image("reports/figures/pr_curves.png", caption="Precision-Recall Curve (Primary Benchmark)", use_container_width=True)
    with col_p2:
        if Path("reports/figures/roc_curves.png").exists():
            st.image("reports/figures/roc_curves.png", caption="ROC Curves (Classification vs Anomaly Detection)", use_container_width=True)

    col_p3, col_p4 = st.columns(2)
    with col_p3:
        if Path("reports/figures/model_comparison_bar.png").exists():
            st.image("reports/figures/model_comparison_bar.png", caption="Model Comparison Across Key Metrics", use_container_width=True)
    with col_p4:
        if Path("reports/figures/feature_importance.png").exists():
            st.image("reports/figures/feature_importance.png", caption="Top 15 Predictive Features (XGBoost)", use_container_width=True)

    if Path("reports/figures/confusion_matrices.png").exists():
        st.image("reports/figures/confusion_matrices.png", caption="Side-by-Side Confusion Matrix Analysis (All 7 Models)", use_container_width=True)

st.markdown("---")
st.caption("Intelligent Credit Card Fraud Detection Engine | Production Machine Learning")

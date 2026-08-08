import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import textwrap

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# LOAD CSS
# =========================================================
CSS_FILE = Path(__file__).with_name("style.css")

if CSS_FILE.exists():
    css = CSS_FILE.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL + ENCODERS
# =========================================================
@st.cache_resource
def load_artifacts():
    model_path = Path(__file__).with_name("model.pkl")
    encoder_path = Path(__file__).with_name("encoders.pkl")

    if not model_path.exists():
        raise FileNotFoundError("model.pkl not found. Put it in the same folder as app.py.")
    if not encoder_path.exists():
        raise FileNotFoundError("encoders.pkl not found. Put it in the same folder as app.py.")

    model = joblib.load(model_path)
    encoders = joblib.load(encoder_path)
    return model, encoders


try:
    model, encoders = load_artifacts()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# =========================================================
# SESSION STATE
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []

# =========================================================
# HEADER
# =========================================================
st.markdown(
    textwrap.dedent("""
    <div class="hero">
        <div class="hero-left">
            <div class="eyebrow">FINANCIAL SECURITY • AI ANALYTICS</div>
            <div class="hero-title">🛡️ Financial Fraud Detection</div>
            <div class="hero-subtitle">
                AI-powered transaction intelligence and real-time risk assessment
            </div>
            <div class="model-badge">● Random Forest • Binary Classification</div>
        </div>
        <div class="hero-right">
            <div class="status-dot"></div>
            <div>
                <div class="status-label">MODEL STATUS</div>
                <div class="status-value">ONLINE</div>
            </div>
        </div>
    </div>
    """),
    unsafe_allow_html=True,
)

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## ⚙️ Control Panel")
    st.markdown("---")

    st.markdown("### 🟢 Model Status")
    st.success("Model Loaded")

    st.markdown("### 🧠 Algorithm")
    st.write("Random Forest")

    st.markdown("### 🎯 Prediction")
    st.write("Binary Classification")

    st.markdown("---")
    st.markdown("### 📌 How it works")
    st.caption(
        "Enter the transaction details, analyze the transaction, "
        "and the trained model will estimate fraud probability."
    )

    if st.button("🗑️ Clear Prediction History", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# =========================================================
# INPUT SECTION
# =========================================================
st.markdown('<div class="section-title">💳 Transaction Information</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)

with c1:
    account_id = st.number_input(
        "Account ID",
        min_value=0,
        value=1001,
        step=1,
    )

with c2:
    transaction_amount = st.number_input(
        "Transaction Amount (₹)",
        min_value=0.0,
        value=5000.0,
        step=500.0,
    )

with c3:
    account_balance = st.number_input(
        "Account Balance (₹)",
        min_value=0.0,
        value=50000.0,
        step=1000.0,
    )

with c4:
    customer_age = st.number_input(
        "Customer Age",
        min_value=18,
        max_value=100,
        value=25,
        step=1,
    )

st.markdown('<div class="section-title">🔍 Transaction Characteristics</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    transaction_type = st.selectbox(
        "Transaction Type",
        list(encoders["TransactionType"].classes_),
    )

with c2:
    location = st.selectbox(
        "Location",
        list(encoders["Location"].classes_),
    )

with c3:
    device_type = st.selectbox(
        "Device Type",
        list(encoders["DeviceType"].classes_),
    )

c1, c2, c3 = st.columns(3)

with c1:
    merchant_category = st.selectbox(
        "Merchant Category",
        list(encoders["MerchantCategory"].classes_),
    )

with c2:
    transaction_status = st.selectbox(
        "Transaction Status",
        list(encoders["TransactionStatus"].classes_),
    )

with c3:
    login_attempts = st.number_input(
        "Login Attempts",
        min_value=0,
        max_value=20,
        value=1,
        step=1,
    )

# =========================================================
# QUICK TRANSACTION SUMMARY
# =========================================================
st.markdown('<div class="section-title">📋 Transaction Snapshot</div>', unsafe_allow_html=True)

q1, q2, q3, q4 = st.columns(4)

with q1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-value">₹{transaction_amount:,.0f}</div>'
        f'<div class="kpi-label">Transaction Amount</div></div>',
        unsafe_allow_html=True,
    )

with q2:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-value">₹{account_balance:,.0f}</div>'
        f'<div class="kpi-label">Account Balance</div></div>',
        unsafe_allow_html=True,
    )

with q3:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-value">{device_type}</div>'
        f'<div class="kpi-label">Device</div></div>',
        unsafe_allow_html=True,
    )

with q4:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-value">{location}</div>'
        f'<div class="kpi-label">Location</div></div>',
        unsafe_allow_html=True,
    )

# =========================================================
# ANALYZE BUTTON
# =========================================================
st.markdown("<br>", unsafe_allow_html=True)

b1, b2, b3 = st.columns([1, 2, 1])
with b2:
    analyze = st.button("🔍  ANALYZE TRANSACTION", use_container_width=True)

# =========================================================
# PREDICTION
# =========================================================
if analyze:
    try:
        # Raw input in the same feature names used during training.
        input_data = pd.DataFrame({
            "AccountID": [account_id],
            "TransactionAmount": [transaction_amount],
            "TransactionType": [transaction_type],
            "Location": [location],
            "DeviceType": [device_type],
            "MerchantCategory": [merchant_category],
            "TransactionStatus": [transaction_status],
            "LoginAttempts": [login_attempts],
            "AccountBalance": [account_balance],
            "CustomerAge": [customer_age],
        })

        categorical_columns = [
            "TransactionType",
            "Location",
            "DeviceType",
            "MerchantCategory",
            "TransactionStatus",
        ]

        for col in categorical_columns:
            encoder = encoders[col]
            value = str(input_data.at[0, col])

            if value not in encoder.classes_:
                st.error(f"Unknown value for {col}: {value}")
                st.stop()

            input_data[col] = encoder.transform([value])

        # Guarantee exact training feature order.
        if hasattr(model, "feature_names_in_"):
            expected_columns = list(model.feature_names_in_)
            missing = [c for c in expected_columns if c not in input_data.columns]
            if missing:
                st.error(f"Missing model features: {missing}")
                st.stop()
            input_data = input_data[expected_columns]

        prediction = int(model.predict(input_data)[0])

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            fraud_probability = float(probabilities[1] * 100)
            genuine_probability = float(probabilities[0] * 100)
        else:
            fraud_probability = 100.0 if prediction == 1 else 0.0
            genuine_probability = 100.0 - fraud_probability

        if fraud_probability >= 70:
            risk_level = "HIGH RISK"
            risk_class = "risk-high"
            risk_icon = "🔴"
        elif fraud_probability >= 40:
            risk_level = "MEDIUM RISK"
            risk_class = "risk-medium"
            risk_icon = "🟠"
        else:
            risk_level = "LOW RISK"
            risk_class = "risk-low"
            risk_icon = "🟢"

        label = "FRAUD" if prediction == 1 else "GENUINE"

        st.session_state.history.insert(
            0,
            {
                "Transaction": f"₹{transaction_amount:,.0f}",
                "Type": str(transaction_type),
                "Device": str(device_type),
                "Result": label,
                "Fraud Probability": f"{fraud_probability:.2f}%",
                "Risk": risk_level,
            },
        )
        st.session_state.history = st.session_state.history[:8]

        # =====================================================
        # RESULT
        # =====================================================
        st.markdown("---")
        st.markdown('<div class="section-title">🚨 Risk Assessment</div>', unsafe_allow_html=True)

        if prediction == 1:
            st.markdown(
                textwrap.dedent(f"""
                <div class="result-card fraud-result">
                    <div class="result-icon">🚨</div>
                    <div class="result-title">FRAUDULENT TRANSACTION</div>
                    <div class="result-subtitle">
                        The model has identified elevated fraud risk for this transaction.
                    </div>
                    <div class="risk-pill risk-high">{risk_icon} {risk_level}</div>
                </div>
                """),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                textwrap.dedent(f"""
                <div class="result-card safe-result">
                    <div class="result-icon">✅</div>
                    <div class="result-title">GENUINE TRANSACTION</div>
                    <div class="result-subtitle">
                        The model considers this transaction likely legitimate.
                    </div>
                    <div class="risk-pill risk-low">{risk_icon} {risk_level}</div>
                </div>
                """),
                unsafe_allow_html=True,
            )

        # =====================================================
        # RESULT KPIs
        # =====================================================
        st.markdown("<br>", unsafe_allow_html=True)

        r1, r2, r3, r4 = st.columns(4)

        with r1:
            st.markdown(
                f'<div class="result-kpi"><div class="result-kpi-value">{fraud_probability:.2f}%</div>'
                f'<div class="result-kpi-label">Fraud Probability</div></div>',
                unsafe_allow_html=True,
            )

        with r2:
            st.markdown(
                f'<div class="result-kpi"><div class="result-kpi-value">{genuine_probability:.2f}%</div>'
                f'<div class="result-kpi-label">Genuine Probability</div></div>',
                unsafe_allow_html=True,
            )

        with r3:
            st.markdown(
                f'<div class="result-kpi"><div class="result-kpi-value">{risk_level}</div>'
                f'<div class="result-kpi-label">Risk Level</div></div>',
                unsafe_allow_html=True,
            )

        with r4:
            st.markdown(
                f'<div class="result-kpi"><div class="result-kpi-value">RF</div>'
                f'<div class="result-kpi-label">Model</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-title">📊 Fraud Probability</div>', unsafe_allow_html=True)
        st.progress(max(0, min(100, int(round(fraud_probability)))))

        # =====================================================
        # RISK INDICATORS
        # =====================================================
        st.markdown('<div class="section-title">⚡ Risk Indicators</div>', unsafe_allow_html=True)

        i1, i2, i3 = st.columns(3)

        with i1:
            ratio = transaction_amount / account_balance if account_balance > 0 else np.inf
            if ratio >= 0.5:
                st.markdown(
                    '<div class="indicator warning">⚠️ High transaction-to-balance ratio</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="indicator safe">✅ Transaction amount within balance range</div>',
                    unsafe_allow_html=True,
                )

        with i2:
            if login_attempts >= 3:
                st.markdown(
                    '<div class="indicator warning">⚠️ Multiple login attempts</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="indicator safe">✅ Normal login attempts</div>',
                    unsafe_allow_html=True,
                )

        with i3:
            st.markdown(
                f'<div class="indicator info">📍 {location} • 📱 {device_type}</div>',
                unsafe_allow_html=True,
            )

    except Exception as e:
        st.error(f"Prediction Error: {e}")
        st.code(str(e))

# =========================================================
# HISTORY
# =========================================================
if st.session_state.history:
    st.markdown("---")
    st.markdown('<div class="section-title">🕘 Recent Predictions</div>', unsafe_allow_html=True)

    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, use_container_width=True, hide_index=True)

# =========================================================
# FOOTER
# =========================================================
st.markdown(
    textwrap.dedent("""
    <div class="footer">
        <b>Financial Fraud Detection & Anomaly Reporting</b><br>
        Machine Learning • Python • Pandas • Scikit-learn • Streamlit
    </div>
    """),
    unsafe_allow_html=True,
)

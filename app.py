import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# -------------------------------
# Page Config
# -------------------------------

st.set_page_config(
    page_title="Smart Loan AI",
    page_icon="💼",
    layout="wide"
)

# -------------------------------
# Custom CSS
# -------------------------------

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

.stButton>button {
    background-color: #00ADB5;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
}

.metric-card {
    background-color: #1E1E1E;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# Load Model
# -------------------------------

model = joblib.load("model/model.pkl")

encoders = joblib.load("model/encoders.pkl")

df = pd.read_csv("data/loan_data.csv")

# -------------------------------
# Header
# -------------------------------

st.title("💼 Smart Loan Approval AI System")

st.markdown(
    "Machine Learning powered loan approval prediction dashboard."
)

# -------------------------------
# Metrics Row
# -------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Dataset Size", len(df))

with col2:
    st.metric(
        "Approval Rate",
        f"{df['approved'].mean() * 100:.2f}%"
    )

with col3:
    st.metric(
        "Average Credit Score",
        int(df["credit_score"].mean())
    )

# -------------------------------
# Sidebar Inputs
# -------------------------------

st.sidebar.header("Applicant Details")

age = st.sidebar.slider("Age", 21, 60, 30)

income = st.sidebar.number_input(
    "Annual Income",
    20000,
    500000,
    80000
)

credit_score = st.sidebar.slider(
    "Credit Score",
    300,
    900,
    700
)

employment = st.sidebar.selectbox(
    "Employment Type",
    ["salaried", "self-employed", "business", "unemployed"]
)

loan_amount = st.sidebar.number_input(
    "Loan Amount",
    50000,
    1000000,
    200000
)

experience = st.sidebar.slider(
    "Work Experience",
    0,
    40,
    5
)

# -------------------------------
# Prediction
# -------------------------------

if st.sidebar.button("Predict Loan Approval"):

    employment_encoded = encoders["employment"].transform([employment])[0]

    input_data = np.array([[
        age,
        income,
        credit_score,
        employment_encoded,
        loan_amount,
        experience
    ]])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    st.metric(
        "Approval Confidence",
        f"{probability * 100:.2f}%"
    )

# -------------------------------
# Charts Section
# -------------------------------

st.header("📊 Analytics Dashboard")

col1, col2 = st.columns(2)

# Approval Pie Chart
with col1:

    st.subheader("Approval Distribution")

    approval_counts = df["approved"].value_counts()

    fig, ax = plt.subplots()

    ax.pie(
        approval_counts,
        labels=["Rejected", "Approved"],
        autopct="%1.1f%%"
    )

    st.pyplot(fig)

# Income Distribution
with col2:

    st.subheader("Income Distribution")

    fig, ax = plt.subplots()

    ax.hist(df["income"], bins=20)

    st.pyplot(fig)

# -------------------------------
# Feature Importance
# -------------------------------

st.header("📈 Feature Importance")

importance = model.coef_[0]

features = [
    "Age",
    "Income",
    "Credit Score",
    "Employment",
    "Loan Amount",
    "Experience"
]

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

fig, ax = plt.subplots(figsize=(8, 4))

ax.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

st.pyplot(fig)

# -------------------------------
# Dataset Preview
# -------------------------------

st.header("📄 Dataset Preview")

st.dataframe(df.head(20))
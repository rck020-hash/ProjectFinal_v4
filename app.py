# Streamlit ML web app demo: loan default prediction
# Loads a model saved with pickle (model.pkl) and predicts for one new customer.
# Deploy by uploading app.py, model.pkl and requirements.txt to GitHub,
# then creating an app on Streamlit Community Cloud.

import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ==========================================
# 1. Page Configuration and Styling
# ==========================================
st.set_page_config(
    page_title="Consumer Credit Risk Evaluator",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Consumer Credit Risk Assessment App")
st.write("""
This decision-support tool evaluates the credit risk of loan applicants using a tuned Logistic Regression classifier. 
The model has been optimized with a **custom financial cost scorer** (False Negatives cost $5,000; False Positives cost $1,000) 
to identify the optimal risk threshold for maximizing organizational profitability.
""")

# ==========================================
# 2. Model Loading Utility
# ==========================================
@st.cache_resource
def load_model_package():
    try:
        with open("model.pkl", "rb") as f:
            package = pickle.load(f)
        return package
    except FileNotFoundError:
        st.error("⚠️ Model file 'model.pkl' not found. Please ensure it is in the same directory as the app.")
        st.stop()

# Load the package elements
pkg = load_model_package()
model = pkg["model"]
threshold = pkg["threshold"]
predictors = pkg["predictors"]
encoded_columns = pkg["encoded_columns"]
categorical_features = pkg["categorical_features"]
dti_median = pkg["dti_median"]
employment_categories = pkg["employment_categories"]
homeownership_categories = pkg["homeownership_categories"]

# ==========================================
# 3. Form Input Widgets
# ==========================================
uploaded_file = st.file_uploader(
    "Upload applicant CSV", 
    type=["csv"]
)

st.header("Applicant Profile")
with st.form("credit_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        revenue = st.number_input(
            "Annual Income ($)", 
            min_value=1000, 
            max_value=10000000, 
            value=65000, 
            step=5000,
            help="The self-reported annual income provided by the borrower during registration."
        )
        
        loan_amnt = st.number_input(
            "Requested Loan Amount ($)", 
            min_value=500, 
            max_value=40000, 
            value=12000, 
            step=500,
            help="The total principal amount requested by the applicant."
        )
        
        emp_length = st.selectbox(
            "Employment Length", 
            options=employment_categories,
            index=employment_categories.index("10+ years") if "10+ years" in employment_categories else 0,
            help="The number of years the applicant has been employed at their current job."
        )

    with col2:
        fico_n = st.slider(
            "FICO Credit Score", 
            min_value=600, 
            max_value=850, 
            value=690, 
            step=5,
            help="The primary credit score retrieved from the credit bureaus."
        )
        
        dti_n = st.number_input(
            "Debt-to-Income (DTI) Ratio %", 
            min_value=0.0, 
            max_value=100.0, 
            value=17.7, 
            step=0.5,
            help="The ratio of the borrower's total monthly debt payments to their monthly income."
        )
        
        home_ownership = st.selectbox(
            "Home Ownership Status", 
            options=homeownership_categories,
            index=homeownership_categories.index("MORTGAGE") if "MORTGAGE" in homeownership_categories else 0,
            help="The current housing/homeownership status of the applicant."
        )
        
    submit_button = st.form_submit_button("Evaluate Loan Application", type="primary")

# ==========================================
# 4. Assessment and Inference Logic
# ==========================================
if submit_button:
    # Map user inputs into a structured dictionary
    raw_input = {
        "revenue": revenue,
        "dti_n": dti_n if not pd.isna(dti_n) else dti_median,
        "loan_amnt": loan_amnt,
        "fico_n": fico_n,
        "emp_length": emp_length,
        "home_ownership_n": home_ownership
    }
    
    # Convert dict to a single-row DataFrame
    input_df = pd.DataFrame([raw_input])
    
    # Convert categorical attributes using pandas one-hot encoding
    encoded_df = pd.get_dummies(input_df, columns=categorical_features, dtype=int)
    
    # Reindex columns to perfectly align with training schema (fill missing columns with 0)
    aligned_df = encoded_df.reindex(columns=encoded_columns, fill_value=0)
    
    # Calculate probability of default using the Logistic Regression pipeline
    prob_default = model.predict_proba(aligned_df)[0, 1]
    is_default_risk = prob_default >= threshold
    
    # Display Evaluation Header
    st.markdown("--- ")
    st.header("Underwriting Assessment Result")
    
    # Present decision banner
    if is_default_risk:
        st.error(f"🛑 **Credit Committee Action: REJECT APPLICATION**")
        st.warning(f"The estimated default probability ({prob_default:.1%}) exceeds our maximum risk tolerance threshold of {threshold:.1%}.")
    else:
        st.success(f"✅ **Credit Committee Action: APPROVE APPLICATION**")
        st.info(f"The estimated default probability ({prob_default:.1%}) is within our risk tolerance threshold of {threshold:.1%}.")
        
    # Dynamic visual reporting
    st.subheader("Risk Indicators")
    m1, m2, m3 = st.columns(3)
    m1.metric("Default Probability", f"{prob_default:.2%}")
    m2.metric("Acceptance Threshold", f"{threshold:.1%}")
    m3.metric("Decision Status", "REJECT" if is_default_risk else "APPROVE")
    
    st.progress(min(float(prob_default), 1.0))


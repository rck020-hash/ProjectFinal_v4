# Consumer credit risk: individual and batch assessment
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Consumer Credit Risk Evaluator", page_icon="💳", layout="wide")
st.title("💳 Consumer Credit Risk Assessment App")
st.write("This decision-support tool uses a tuned Logistic Regression classifier and a custom financial cost scorer to reduce estimated lending error costs.")
st.caption("Educational demonstration. Use synthetic applicant data only. Results support underwriting review, not automatic lending decisions.")

@st.cache_resource
def load_model_package():
    with open(Path(__file__).with_name("model.pkl"), "rb") as f:
        return pickle.load(f)

try:
    pkg = load_model_package()
except Exception as exc:
    st.error(f"Unable to load model.pkl: {exc}")
    st.stop()
model = pkg["model"]
threshold = float(pkg["threshold"])
predictors = pkg["predictors"]
encoded_columns = pkg["encoded_columns"]
categorical_features = pkg["categorical_features"]
dti_median = pkg["dti_median"]
employment_categories = list(pkg["employment_categories"])
homeownership_categories = list(pkg["homeownership_categories"])
st.write(f"**Model:** {pkg['model_name']} | **Risk threshold:** {threshold:.0%}")
st.caption(f"Assumed error costs: false negative ${pkg['fn_cost']:,}; false positive ${pkg['fp_cost']:,}.")

# Shared preprocessing and inference for both modes.
def assess(applicants):
    missing = [c for c in predictors if c not in applicants.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if applicants.empty:
        raise ValueError("The file contains no applicants.")
    prepared = applicants[predictors].copy()
    for col in ["revenue", "dti_n", "loan_amnt", "fico_n"]:
        raw = prepared[col].astype(str).str.strip()
        values = pd.to_numeric(raw, errors="coerce")
        if col == "dti_n":
            values = values.mask(values.eq(999) | raw.eq("") | prepared[col].isna(), dti_median)
        invalid = ~np.isfinite(values) | (values < 0)
        if col in ["revenue", "loan_amnt"]:
            invalid |= values <= 0
        if col == "fico_n":
            invalid |= ~values.between(300, 850)
        if invalid.any():
            rows = ", ".join(map(str, (np.flatnonzero(invalid) + 1)[:10]))
            raise ValueError(f"Invalid {col} in applicant rows: {rows}")
        prepared[col] = values
    for col, allowed in [("emp_length", employment_categories), ("home_ownership_n", homeownership_categories)]:
        prepared[col] = prepared[col].astype(str).str.strip()
        invalid = ~prepared[col].isin(allowed)
        if invalid.any():
            rows = ", ".join(map(str, (np.flatnonzero(invalid) + 1)[:10]))
            raise ValueError(f"Invalid {col} in applicant rows {rows}. Allowed values: {', '.join(allowed)}")
    encoded = pd.get_dummies(prepared, columns=categorical_features, dtype=int)
    aligned = encoded.reindex(columns=encoded_columns, fill_value=0)
    probabilities = model.predict_proba(aligned)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    results = applicants.copy()
    results["Default_Probability"] = probabilities
    results["Predicted_Default"] = predictions
    results["Prediction"] = np.where(predictions == 1, "Default", "Non-default")
    results["Recommendation"] = np.where(predictions == 1, "Flag for review", "Lower risk")
    return results

mode = st.radio("Assessment mode", ["Individual Applicant", "Batch CSV Upload"], horizontal=True)
if mode == "Individual Applicant":
    st.header("Applicant Profile")
    with st.form("credit_form"):
        col1, col2 = st.columns(2)
        with col1:
            revenue = st.number_input("Annual Income ($)", min_value=1000, max_value=10000000, value=65000, step=5000)
            loan_amnt = st.number_input("Requested Loan Amount ($)", min_value=500, max_value=40000, value=12000, step=500)
            emp_length = st.selectbox("Employment Length", employment_categories, index=employment_categories.index("10+ years") if "10+ years" in employment_categories else 0)
        with col2:
            fico_n = st.slider("FICO Credit Score", min_value=600, max_value=850, value=690, step=5)
            dti_n = st.number_input("Debt-to-Income (DTI) Ratio %", min_value=0.0, max_value=100.0, value=17.7, step=0.5)
            home_ownership = st.selectbox("Home Ownership Status", homeownership_categories, index=homeownership_categories.index("MORTGAGE") if "MORTGAGE" in homeownership_categories else 0)
        submitted = st.form_submit_button("Evaluate Loan Application", type="primary")
    if submitted:
        try:
            result = assess(pd.DataFrame([{"revenue": revenue, "dti_n": dti_n, "loan_amnt": loan_amnt, "fico_n": fico_n, "emp_length": emp_length, "home_ownership_n": home_ownership}])).iloc[0]
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        probability = float(result["Default_Probability"])
        flagged = bool(result["Predicted_Default"])
        st.header("Underwriting Assessment Result")
        if flagged:
            st.warning("Credit Committee Recommendation: FLAG FOR REVIEW")
        else:
            st.success("Credit Committee Recommendation: LOWER RISK")
        m1, m2, m3 = st.columns(3)
        m1.metric("Default Probability", f"{probability:.2%}")
        m2.metric("Risk Threshold", f"{threshold:.1%}")
        m3.metric("Predicted Outcome", result["Prediction"])
        st.progress(probability)
else:
    st.header("Batch Applicant Assessment")
    st.write("Upload a CSV with one applicant per row. All six predictor columns are required; an applicant ID is optional.")
    template = pd.DataFrame([{"revenue": 85000, "dti_n": 15.2, "loan_amnt": 12000, "fico_n": 740, "emp_length": "10+ years", "home_ownership_n": "MORTGAGE"}])[predictors]
    st.download_button("Download CSV template", template.to_csv(index=False), "applicant_template.csv", "text/csv")
    uploaded = st.file_uploader("Upload applicant CSV", type=["csv"])
    if uploaded is not None:
        try:
            applicants = pd.read_csv(uploaded, keep_default_na=False)
            results = assess(applicants)
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(str(exc))
            st.stop()
        flagged = int(results["Predicted_Default"].sum())
        a, b, c = st.columns(3)
        a.metric("Applicants assessed", len(results))
        b.metric("Predicted non-default", len(results) - flagged)
        c.metric("Predicted default / flagged", flagged)
        st.subheader("Individual applicant results")
        st.dataframe(results, hide_index=True, use_container_width=True, column_config={"Default_Probability": st.column_config.NumberColumn("Default probability (0–1)", format="%.4f")})
        st.download_button("Download prediction results", results.to_csv(index=False), "credit_risk_predictions.csv", "text/csv")
        st.caption("Predicted default means the estimated probability meets or exceeds the threshold; it is not a known outcome.")

# -*- coding: utf-8 -*-
"""
Diabetes Prediction Model & Patient Scoring (with extended LIMS-style metadata + Q&A Assistant)

This script builds a Random Forest model to predict diabetes outcomes,
performs hyperparameter tuning, evaluates performance, and provides
a Streamlit dashboard for patient risk analysis. It enriches the dataset
with dummy LIMS-style fields such as patient name, doctor identifiers,
collection metadata, test details, billing, and QC info.
"""

# === Imports ===
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
import joblib
import streamlit as st
import altair as alt

# === Data Loading ===
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
column_names = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness', 'insulin',
                'bmi', 'diabetes_pedigree_function', 'age', 'outcome']
df = pd.read_csv(url, names=column_names)

# === Model Training ===
X = df.drop('outcome', axis=1)
y = df['outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(random_state=42)
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [None, 10, 20],
}
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, scoring='recall', n_jobs=-1)
grid_search.fit(X_train, y_train)
best_rf = grid_search.best_estimator_

# === Risk Flag Function ===
def risk_flag(row):
    if row['Predicted'] == 1 or row['Prob_No_Diabetes'] < 0.2:
        return 'High Risk'
    return 'Low Risk'

# === Predictions & Metadata ===
pred_all = best_rf.predict(X)
probs_all = best_rf.predict_proba(X)
full_results_df = df.copy()
full_results_df['Predicted'] = pred_all
full_results_df['Prob_No_Diabetes'] = probs_all[:, 0]
full_results_df['Prob_Diabetes'] = probs_all[:, 1]
full_results_df['Risk_Flag'] = full_results_df.apply(risk_flag, axis=1)

# Add Dummy Metadata
locations = ["KwaZulu-Natal", "Gauteng", "Western Cape", "Eastern Cape",
             "Limpopo", "Mpumalanga", "North West", "Free State", "Northern Cape"]
sample_types = ["Blood", "Urine", "Plasma", "Tissue"]
test_orders = ["Glucose Test", "HbA1c", "Lipid Panel", "Insulin Sensitivity"]
payment_statuses = ["Paid", "Pending", "Rejected"]

n = len(full_results_df)
full_results_df['Patient_Name'] = ["Patient_" + str(i) for i in range(1, n+1)]
full_results_df['Collection_Date'] = [datetime.today() - timedelta(days=random.randint(0, 365)) for _ in range(n)]
full_results_df['Sample_Type'] = np.random.choice(sample_types, n)
full_results_df['Test_Ordered'] = np.random.choice(test_orders, n)
full_results_df['Payment_Status'] = np.random.choice(payment_statuses, n)
full_results_df['Doctor_ID'] = np.random.randint(1000, 2000, size=n)
full_results_df['Doctor_Work_ID'] = ["DOC-WORK-" + str(x) for x in np.random.randint(10000, 99999, size=n)]
full_results_df['Location'] = np.random.choice(locations, size=n)

# Save dataset & model
full_results_df.to_csv('full_patient_predictions.csv', index=False)
joblib.dump(best_rf, 'diabetes_model.pkl')

# === Streamlit Dashboard ===
st.title("Fastlane LIMS-Integrated Risk Dashboard")

@st.cache_data
def load_base_data():
    return pd.read_csv('full_patient_predictions.csv')

@st.cache_resource
def load_model():
    return joblib.load('diabetes_model.pkl')

df = load_base_data()
model = load_model()
df['Collection_Date'] = pd.to_datetime(df['Collection_Date'])

# Sidebar Filters
with st.sidebar.expander("Filter by Doctor Work ID", expanded=True):
    doc_work_ids = df['Doctor_Work_ID'].unique().tolist()
    selected_doc_work_ids = [d for d in doc_work_ids if st.checkbox(d, value=True)]

with st.sidebar.expander("Filter by Patient Name", expanded=True):
    patient_names = df['Patient_Name'].unique().tolist()
    selected_patients = [p for p in patient_names if st.checkbox(p, value=True)]

with st.sidebar.expander("Filter by Location", expanded=True):
    location_opts = df['Location'].unique().tolist()
    selected_locations = [loc for loc in location_opts if st.checkbox(loc, value=True)]

with st.sidebar.expander("Filter by Collection Date", expanded=True):
    min_date = df['Collection_Date'].min().date()
    max_date = df['Collection_Date'].max().date()
    start_date = st.date_input("Start Date", min_date)
    end_date = st.date_input("End Date", max_date)

with st.sidebar.expander("Filter by Test Ordered", expanded=True):
    test_opts = df['Test_Ordered'].unique().tolist()
    selected_tests = [t for t in test_opts if st.checkbox(t, value=True)]

with st.sidebar.expander("Filter by Payment Status", expanded=True):
    pay_opts = df['Payment_Status'].unique().tolist()
    selected_payments = [p for p in pay_opts if st.checkbox(p, value=True)]

with st.sidebar.expander("Filter by Age Group", expanded=True):
    age_bins = [20, 30, 40, 50, 60, 70, 80, 90]
    age_labels = [f"{age_bins[i]}-{age_bins[i+1]-1}" for i in range(len(age_bins)-1)]
    df['age_group'] = pd.cut(df['age'], bins=age_bins, labels=age_labels, right=False).astype(str)
    age_opts = df['age_group'].dropna().unique().tolist()
    selected_age_groups = [a for a in age_opts if st.checkbox(a, value=True)]

with st.sidebar.expander("Filter by Risk Level", expanded=True):
    risk_opts = df['Risk_Flag'].dropna().unique().tolist()
    selected_risk_levels = [r for r in risk_opts if st.checkbox(r, value=True)]

# Apply Filters
filtered_df = df[
    (df['Doctor_Work_ID'].isin(selected_doc_work_ids)) &
    (df['Patient_Name'].isin(selected_patients)) &
    (df['Location'].isin(selected_locations)) &
    (df['Collection_Date'].between(pd.to_datetime(start_date), pd.to_datetime(end_date))) &
    (df['Test_Ordered'].isin(selected_tests)) &
    (df['Payment_Status'].isin(selected_payments)) &
    (df['age_group'].isin(selected_age_groups)) &
    (df['Risk_Flag'].isin(selected_risk_levels))
]

# Show Results
st.markdown(f"### Displaying {len(filtered_df)} records")
st.dataframe(filtered_df, use_container_width=True)

# Charts
st.altair_chart(
    alt.Chart(filtered_df).mark_bar().encode(x='Risk_Flag:N', y='count()').properties(title='Risk Level Distribution'),
    use_container_width=True
)
st.altair_chart(
    alt.Chart(filtered_df).mark_bar().encode(x='Predicted:N', y='count()').properties(title='Predicted Class Distribution'),
    use_container_width=True
)

# Download Button
csv = filtered_df.to_csv(index=False)
st.download_button(
    label="Download Filtered Results as CSV",
    data=csv,
    file_name="filtered_patients.csv",
    mime="text/csv"
)

# === Patient Q&A Assistant ===
st.header("🧑‍⚕️ Diabetes Patient Q&A Assistant")

qa_knowledge = {
    "foods": """
    For diabetes management, focus on:
    - High-fiber foods (vegetables, beans, whole grains)
    - Lean proteins (chicken, fish, tofu)
    - Low-glycemic fruits (berries, apples, pears)
    - Avoid: sugary drinks, white bread, fried foods.
    """,
    "exercise": """
    Recommended exercises for diabetes:
    - Brisk walking (30 mins/day)
    - Swimming or cycling
    - Light strength training
    - Yoga or stretching
    Aim for at least 150 minutes of moderate activity weekly.
    """,
    "lifestyle": """
    Lifestyle tips for diabetes management:
    - Monitor blood sugar regularly
    - Eat smaller, frequent meals
    - Get 7–8 hours of sleep
    - Reduce stress (meditation, breathing exercises)
    - Quit smoking & limit alcohol
    """,
    "medication": """
    Always follow your doctor's instructions.
    Common meds: Metformin, insulin therapy, SGLT2 inhibitors, GLP-1 agonists.
    Never self-adjust your dose.
    """
}

patient_question = st.text_input("Ask me a question about diabetes (e.g., foods, exercise, lifestyle, medication):")

if patient_question:
    q = patient_question.lower()
    if "food" in q or "diet" in q:
        response = qa_knowledge["foods"]
    elif "exercise" in q or "workout" in q:
        response = qa_knowledge["exercise"]
    elif "lifestyle" in q or "sleep" in q or "stress" in q:
        response = qa_knowledge["lifestyle"]
    elif "medication" in q or "insulin" in q or "metformin" in q:
        response = qa_knowledge["medication"]
    else:
        response = "I'm not sure about that. Please consult your healthcare provider."
    
    st.markdown(f"**Answer:** {response}")

# -*- coding: utf-8 -*-
"""
Diabetes Prediction Model & Patient Scoring (with LIMS-style metadata)

This script builds a Random Forest model to predict diabetes outcomes,
performs hyperparameter tuning, evaluates performance, and provides
a Streamlit dashboard for patient risk analysis. It also enriches the
dataset with dummy LIMS-style fields such as doctor identifiers, location,
and invoice amounts.
"""

# === Imports ===
import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import streamlit as st
import altair as alt

# === Data Loading ===
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
column_names = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness', 'insulin',
                'bmi', 'diabetes_pedigree_function', 'age', 'outcome']
df = pd.read_csv(url, names=column_names)

print("First few rows of the dataset:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nDescriptive Statistics:")
print(df.describe())

# === Model Training and Evaluation ===
X = df.drop('outcome', axis=1)
y = df['outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nBasic Model Evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

# === Hyperparameter Tuning ===
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'class_weight': [None, 'balanced']
}
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, 
                          scoring='recall', n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train)

print("\nBest Parameters from GridSearchCV:")
print(grid_search.best_params_)

best_rf = grid_search.best_estimator_
y_pred_best = best_rf.predict(X_test)

print("\nBest Model Evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_best):.4f}")
print(classification_report(y_test, y_pred_best))
print(confusion_matrix(y_test, y_pred_best))

# === Performance on Unseen Data ===
X_full = df.drop('outcome', axis=1)
y_full = df['outcome']
X_train_val, X_test, y_train_val, y_test = train_test_split(X_full, y_full, 
                                                            test_size=0.2, 
                                                            random_state=42, 
                                                            stratify=y_full)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, 
                                                 test_size=0.25, 
                                                 random_state=42, 
                                                 stratify=y_train_val)

best_rf.fit(X_train, y_train)

y_val_pred = best_rf.predict(X_val)
print("\nValidation Set Performance:")
print(classification_report(y_val, y_val_pred))

y_test_pred = best_rf.predict(X_test)
print("\nTest Set (Unseen Data) Performance:")
print(f"Accuracy: {accuracy_score(y_test, y_test_pred):.4f}")
print(classification_report(y_test, y_test_pred))
print(confusion_matrix(y_test, y_test_pred))

# === Risk Scoring Helpers ===
def risk_flag(row):
    if row['Predicted'] == 1 or row['Prob_No_Diabetes'] < 0.2:
        return 'High Risk'
    return 'Low Risk'

# === Predictions on Full Dataset ===
X_all = df.drop('outcome', axis=1)
pred_all = best_rf.predict(X_all)
probs_all = best_rf.predict_proba(X_all)
full_results_df = df.copy()
full_results_df['Predicted'] = pred_all
full_results_df['Prob_No_Diabetes'] = probs_all[:, 0]
full_results_df['Prob_Diabetes'] = probs_all[:, 1]
full_results_df['Risk_Flag'] = full_results_df.apply(risk_flag, axis=1)

# === Add Dummy LIMS Metadata ===
locations = [
    "KwaZulu-Natal", "Gauteng", "Western Cape", "Eastern Cape",
    "Limpopo", "Mpumalanga", "North West", "Free State", "Northern Cape"
]

full_results_df['Doctor_ID'] = np.random.randint(1000, 2000, size=len(full_results_df))
full_results_df['Doctor_Work_ID'] = ["DOC-WORK-" + str(x) for x in np.random.randint(10000, 99999, size=len(full_results_df))]
full_results_df['Location'] = np.random.choice(locations, size=len(full_results_df))
full_results_df['Invoice_Amount'] = np.round(np.random.uniform(500, 5000, size=len(full_results_df)), 2)

# Reorder columns
ordered_cols = [
    'Doctor_ID', 'Doctor_Work_ID', 'Location', 'Invoice_Amount',
    'pregnancies', 'glucose', 'blood_pressure', 'skin_thickness', 'insulin',
    'bmi', 'diabetes_pedigree_function', 'age',
    'outcome', 'Predicted', 'Prob_No_Diabetes', 'Prob_Diabetes', 'Risk_Flag'
]
final_cols = [c for c in ordered_cols if c in full_results_df.columns]
full_results_df = full_results_df[final_cols]

print("\nFinal dataset with predictions and LIMS-style metadata:")
print(full_results_df.head())

# Save enriched dataset
full_results_df.to_csv('full_patient_predictions.csv', index=False)

# Save best model
joblib.dump(best_rf, 'diabetes_model.pkl')
print("\nBest model saved to 'diabetes_model.pkl'")

# === Streamlit Dashboard ===
st.title("Fastlane Patient Risk Dashboard")

@st.cache_data
def load_base_data():
    return pd.read_csv('full_patient_predictions.csv')

@st.cache_resource
def load_model():
    return joblib.load('diabetes_model.pkl')

df = load_base_data()
model = load_model()

# Sidebar: Upload new patient data
uploaded_file = st.sidebar.file_uploader("Upload New Patient Data (CSV)", type=["csv"])
if uploaded_file:
    new_data = pd.read_csv(uploaded_file)
    new_data['Predicted'] = model.predict(new_data)
    probs = model.predict_proba(new_data)
    new_data['Prob_No_Diabetes'] = probs[:, 0]
    new_data['Prob_Diabetes'] = probs[:, 1]
    new_data['Risk_Flag'] = new_data.apply(risk_flag, axis=1)
    
    # Enrich uploaded data with dummy metadata
    new_data['Doctor_ID'] = np.random.randint(1000, 2000, size=len(new_data))
    new_data['Doctor_Work_ID'] = ["DOC-WORK-" + str(x) for x in np.random.randint(10000, 99999, size=len(new_data))]
    new_data['Location'] = np.random.choice(locations, size=len(new_data))
    new_data['Invoice_Amount'] = np.round(np.random.uniform(500, 5000, size=len(new_data)), 2)

    df = new_data
    st.sidebar.success("New patient data loaded, enriched, and predictions applied.")

# Age groups
age_bins = [20, 30, 40, 50, 60, 70, 80, 90]
age_labels = [f"{age_bins[i]}-{age_bins[i+1]-1}" for i in range(len(age_bins)-1)]
df['age_group'] = pd.cut(df['age'], bins=age_bins, labels=age_labels, right=False).astype(str)

# Sidebar filters
with st.sidebar.expander("Filter by Age Group", expanded=True):
    age_group_options = df['age_group'].dropna().unique().tolist()
    selected_age_groups = [age for age in age_group_options if st.checkbox(age, value=True)]

with st.sidebar.expander("Filter by Risk Level", expanded=True):
    risk_options = df['Risk_Flag'].dropna().unique().tolist()
    selected_risk_levels = [risk for risk in risk_options if st.checkbox(risk, value=True)]

# Filter dataframe
filtered_df = df[
    (df['age_group'].isin(selected_age_groups)) &
    (df['Risk_Flag'].isin(selected_risk_levels))
]

st.markdown(f"### Displaying {len(filtered_df)} patients")
st.dataframe(filtered_df, use_container_width=True)

# Charts
risk_chart = alt.Chart(filtered_df).mark_bar().encode(
    x='Risk_Flag:N',
    y='count()'
).properties(title='Risk Level Distribution')
st.altair_chart(risk_chart, use_container_width=True)

if 'outcome' in filtered_df.columns:
    outcome_chart = alt.Chart(filtered_df).mark_bar().encode(
        x='outcome:N',
        y='count()'
    ).properties(title='Outcome Distribution')
    st.altair_chart(outcome_chart, use_container_width=True)

predicted_chart = alt.Chart(filtered_df).mark_bar().encode(
    x='Predicted:N',
    y='count()'
).properties(title='Predicted Class Distribution')
st.altair_chart(predicted_chart, use_container_width=True)

# Download filtered data
csv = filtered_df.to_csv(index=False)
st.download_button(
    label='Download Filtered Results as CSV',
    data=csv,
    file_name='filtered_patients.csv',
    mime='text/csv'
)

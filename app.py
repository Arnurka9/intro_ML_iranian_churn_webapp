"""Streamlit web app for Telecom Customer Churn Prediction (Team 69)."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Telecom Customer Churn Predictor",
    layout="centered",
)

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

USAGE_COLS = [
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Customer Value",
    "Distinct Called Numbers",
]

FEATURE_COLUMNS = [
    "Call Failure",
    "Complains",
    "Subscription Length",
    "Charge Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Tariff Plan",
    "Status",
    "Customer Value",
    "Failure Rate",
    "AgeGroup_2",
    "AgeGroup_3",
    "AgeGroup_4",
    "AgeGroup_5",
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def prepare_features(
    call_failure: int,
    complains: int,
    subscription_length: int,
    charge_amount: int,
    seconds_of_use: int,
    frequency_of_use: int,
    frequency_of_sms: int,
    distinct_called_numbers: int,
    age_group: int,
    tariff_plan: int,
    status: int,
    customer_value: float,
) -> pd.DataFrame:
    failure_rate = call_failure / frequency_of_use if frequency_of_use > 0 else 0.0

    row = {
        "Call Failure": call_failure,
        "Complains": complains,
        "Subscription Length": subscription_length,
        "Charge Amount": charge_amount,
        "Seconds of Use": float(seconds_of_use),
        "Frequency of use": float(frequency_of_use),
        "Frequency of SMS": float(frequency_of_sms),
        "Distinct Called Numbers": float(distinct_called_numbers),
        "Tariff Plan": tariff_plan - 1,  # 1/2 -> 0/1
        "Status": status - 1,            # 1/2 -> 0/1
        "Customer Value": float(customer_value),
        "Failure Rate": failure_rate,
        "AgeGroup_2": int(age_group == 2),
        "AgeGroup_3": int(age_group == 3),
        "AgeGroup_4": int(age_group == 4),
        "AgeGroup_5": int(age_group == 5),
    }

    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    df[USAGE_COLS] = np.sqrt(df[USAGE_COLS])
    return df


model = load_model()

st.title("Telecom Customer Churn Predictor")
st.write(
    "Enter a telecom subscriber's account and usage details to predict whether "
    "the customer is likely to stay or churn (leave the company). "
    "Predictions are made by our trained K-Nearest Neighbours (KNN, k = 5) model "
    "from the UCI Iranian Churn project."
)

complains_label = st.selectbox("Complains", ["No (0)", "Yes (1)"], index=0)
complains = 1 if complains_label == "Yes (1)" else 0

status_label = st.selectbox("Account Status", ["Active (1)", "Non-active (2)"], index=0)
status = 1 if status_label == "Active (1)" else 2

tariff_label = st.selectbox(
    "Tariff Plan", ["Pay-as-you-go (1)", "Contractual (2)"], index=0
)
tariff_plan = 1 if tariff_label == "Pay-as-you-go (1)" else 2

age_group_options = {
    "Group 1 (Age 15)": 1,
    "Group 2 (Age 25)": 2,
    "Group 3 (Age 30)": 3,
    "Group 4 (Age 45)": 4,
    "Group 5 (Age 55)": 5,
}
age_group_label = st.selectbox(
    "Age Group", list(age_group_options.keys()), index=2
)
age_group = age_group_options[age_group_label]

subscription_length = st.slider(
    "Subscription Length (months)", min_value=1, max_value=60, value=35
)
charge_amount = st.slider(
    "Charge Amount (0 = lowest, 10 = highest)", min_value=0, max_value=10, value=0
)

seconds_of_use = st.number_input(
    "Seconds of Use (total call duration in seconds)",
    min_value=0,
    max_value=50000,
    value=3041,
    step=10,
)
frequency_of_use = st.number_input(
    "Frequency of Use (total number of calls)",
    min_value=0,
    max_value=1000,
    value=55,
    step=1,
)
call_failure = st.number_input(
    "Call Failure (number of failed calls)",
    min_value=0,
    max_value=200,
    value=6,
    step=1,
)
frequency_of_sms = st.number_input(
    "Frequency of SMS (total text messages)",
    min_value=0,
    max_value=2000,
    value=22,
    step=1,
)
distinct_called_numbers = st.number_input(
    "Distinct Called Numbers",
    min_value=0,
    max_value=500,
    value=21,
    step=1,
)
customer_value = st.number_input(
    "Customer Value",
    min_value=0.0,
    max_value=10000.0,
    value=232.52,
    step=10.0,
    format="%.2f",
)

if st.button("Predict"):
    X_input = prepare_features(
        call_failure=int(call_failure),
        complains=complains,
        subscription_length=int(subscription_length),
        charge_amount=int(charge_amount),
        seconds_of_use=int(seconds_of_use),
        frequency_of_use=int(frequency_of_use),
        frequency_of_sms=int(frequency_of_sms),
        distinct_called_numbers=int(distinct_called_numbers),
        age_group=age_group,
        tariff_plan=tariff_plan,
        status=status,
        customer_value=float(customer_value),
    )

    prediction = int(model.predict(X_input)[0])
    churn_prob = float(model.predict_proba(X_input)[0, 1])
    churn_votes = int(round(churn_prob * 5))

    if prediction == 1:
        st.error(
            f"Prediction: Churn (Likely to leave) — "
            f"Churn probability: {churn_prob:.0%} ({churn_votes}/5 nearest neighbours churned)"
        )
    else:
        st.success(
            f"Prediction: Stay (Likely to remain) — "
            f"Churn probability: {churn_prob:.0%} ({churn_votes}/5 nearest neighbours churned)"
        )

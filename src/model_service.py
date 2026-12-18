"""Model loading, feature engineering, and inference service."""

from dataclasses import dataclass
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import FEATURE_COLUMNS, MODEL_PATH, USAGE_COLS


@dataclass(frozen=True)
class SubscriberInput:
    call_failure: int
    complains: int
    subscription_length: int
    charge_amount: int
    seconds_of_use: int
    frequency_of_use: int
    frequency_of_sms: int
    distinct_called_numbers: int
    age_group: int
    tariff_plan: int
    status: int
    customer_value: float


@dataclass(frozen=True)
class PredictionResult:
    prediction: int
    churn_prob: float
    churn_votes: int
    stay_votes: int
    failure_rate: float


@st.cache_resource
def load_model():
    """Load the serialized scikit-learn pipeline once per session."""
    return joblib.load(MODEL_PATH)


def compute_failure_rate(call_failure: int, frequency_of_use: int) -> float:
    """Safely compute Call Failure / Frequency of Use without zero division."""
    return call_failure / frequency_of_use if frequency_of_use > 0 else 0.0


def prepare_features(subscriber: SubscriberInput) -> pd.DataFrame:
    """Transform raw subscriber inputs to match the training feature schema."""
    failure_rate = compute_failure_rate(
        subscriber.call_failure, subscriber.frequency_of_use
    )

    row = {
        "Call Failure": subscriber.call_failure,
        "Complains": subscriber.complains,
        "Subscription Length": subscriber.subscription_length,
        "Charge Amount": subscriber.charge_amount,
        "Seconds of Use": float(subscriber.seconds_of_use),
        "Frequency of use": float(subscriber.frequency_of_use),
        "Frequency of SMS": float(subscriber.frequency_of_sms),
        "Distinct Called Numbers": float(subscriber.distinct_called_numbers),
        "Tariff Plan": subscriber.tariff_plan - 1,  # 1/2 -> 0/1
        "Status": subscriber.status - 1,            # 1/2 -> 0/1
        "Customer Value": float(subscriber.customer_value),
        "Failure Rate": failure_rate,
        "AgeGroup_2": int(subscriber.age_group == 2),
        "AgeGroup_3": int(subscriber.age_group == 3),
        "AgeGroup_4": int(subscriber.age_group == 4),
        "AgeGroup_5": int(subscriber.age_group == 5),
    }

    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    df[USAGE_COLS] = np.sqrt(df[USAGE_COLS])
    return df


def predict_subscriber(model, subscriber: SubscriberInput) -> PredictionResult:
    """Run inference on a single subscriber profile."""
    features = prepare_features(subscriber)
    prediction = int(model.predict(features)[0])
    churn_prob = float(model.predict_proba(features)[0, 1])
    churn_votes = int(round(churn_prob * 5))
    return PredictionResult(
        prediction=prediction,
        churn_prob=churn_prob,
        churn_votes=churn_votes,
        stay_votes=5 - churn_votes,
        failure_rate=float(features["Failure Rate"].iloc[0]),
    )

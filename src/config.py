"""Paths, feature schema, input options, model metadata, and demo presets."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "model.joblib"
STYLE_PATH = ROOT_DIR / "assets" / "style.css"
HANDSET_BG_PATH = ROOT_DIR / "assets" / "handset_bg.png"
HANDSET_MOBILE_BG_PATH = ROOT_DIR / "assets" / "handset_bg_mobile.png"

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

COMPLAINS_OPTIONS = ["No (0)", "Yes (1)"]
STATUS_OPTIONS = ["Active (1)", "Non-active (2)"]
TARIFF_OPTIONS = ["Pay-as-you-go (1)", "Contractual (2)"]

AGE_GROUP_OPTIONS = {
    "Group 1 (Age 15)": 1,
    "Group 2 (Age 25)": 2,
    "Group 3 (Age 30)": 3,
    "Group 4 (Age 45)": 4,
    "Group 5 (Age 55)": 5,
}
AGE_GROUP_LABELS = list(AGE_GROUP_OPTIONS.keys())

MODEL_KPIS = [
    ("Accuracy", "94.9%"),
    ("Churn F1", "0.832"),
    ("Recall", "80.9%"),
    ("Dataset", "2,850"),
]

PRESETS = {
    "default": {
        "complains_label": "No (0)",
        "status_label": "Active (1)",
        "tariff_label": "Pay-as-you-go (1)",
        "age_group_label": "Group 3 (Age 30)",
        "subscription_length": 35,
        "charge_amount": 0,
        "seconds_of_use": 3041,
        "frequency_of_use": 55,
        "call_failure": 6,
        "frequency_of_sms": 22,
        "distinct_called_numbers": 21,
        "customer_value": 232.52,
    },
    "stay_demo": {
        "complains_label": "No (0)",
        "status_label": "Active (1)",
        "tariff_label": "Pay-as-you-go (1)",
        "age_group_label": "Group 3 (Age 30)",
        "subscription_length": 21,
        "charge_amount": 4,
        "seconds_of_use": 3338,
        "frequency_of_use": 59,
        "call_failure": 15,
        "frequency_of_sms": 49,
        "distinct_called_numbers": 26,
        "customer_value": 331.88,
    },
    "churn_demo": {
        "complains_label": "Yes (1)",
        "status_label": "Non-active (2)",
        "tariff_label": "Pay-as-you-go (1)",
        "age_group_label": "Group 3 (Age 30)",
        "subscription_length": 38,
        "charge_amount": 0,
        "seconds_of_use": 955,
        "frequency_of_use": 53,
        "call_failure": 25,
        "frequency_of_sms": 24,
        "distinct_called_numbers": 18,
        "customer_value": 136.32,
    },
}

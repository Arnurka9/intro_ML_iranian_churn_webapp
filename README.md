# Telecom Customer Churn Predictor

An interactive Streamlit web application that predicts whether a telecom subscriber is likely to **stay** or **churn** (cancel their service), powered by a pre-trained **K-Nearest Neighbours (`k = 5`)** classification pipeline trained on the [UCI Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset).

## About the Web App

The application provides a simple, browser-based interface for testing subscriber profiles and inspecting churn risk in real time:

- **Pre-trained model loading:** Loads the saved scikit-learn pipeline from `model.joblib` once via `@st.cache_resource`—the model is never retrained on page load or prediction.
- **12 subscriber inputs:** Collects account and usage details using dropdowns (`Complains`, `Account Status`, `Tariff Plan`, `Age Group`), sliders (`Subscription Length`, `Charge Amount`), and numeric fields (`Seconds of Use`, `Frequency of Use`, `Call Failure`, `Frequency of SMS`, `Distinct Called Numbers`, `Customer Value`).
- **Automatic feature processing:** Computes `Failure Rate` (`Call Failure / Frequency of Use`, defaulting safely to `0.0` when `Frequency of Use` is `0`) and applies the same categorical encoding and square-root scaling used during training.
- **Clear prediction output:** Clicking **Predict** returns a clear **Stay** or **Churn** classification along with the churn probability and the vote breakdown across the 5 nearest neighbours (`X/5 nearest neighbours churned`).

## Dataset & Preprocessing

- **Source:** UCI Machine Learning Repository — Iranian Churn (`3,150` raw records, `13` input features + `1` binary target `Churn`, `0` missing values).
- **Deduplication:** Removed `300` exact duplicate rows prior to splitting to prevent train/test leakage, leaving `2,850` unique subscribers (`84.4%` stayed, `15.6%` churned).
- **Feature engineering & transformations:**
  - Added `Failure Rate = Call Failure / Frequency of use` (filled with `0` for zero-call records).
  - Mapped binary attributes (`Tariff Plan`, `Status`) from `1/2` to `0/1`.
  - Dropped `Age` (redundant with `Age Group`, `r = 0.96`) and one-hot encoded `Age Group` (`drop_first=True`).
  - Applied `np.sqrt` to five right-skewed usage features (`Seconds of Use`, `Frequency of use`, `Frequency of SMS`, `Customer Value`, `Distinct Called Numbers`).
  - Scaled the 9 continuous features inside a scikit-learn `ColumnTransformer` + `StandardScaler` pipeline fitted exclusively on the training split (stratified 80/20 split, `random_state=42`).

## Model Performance

Evaluated on the held-out test set (`n = 570`, `89` churners) and 5-fold stratified cross-validation on the training set (`n = 2,280`):

| Model | Precision | Recall | Test F1 | Accuracy | 5-Fold CV F1 (mean ± sd) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (Baseline) | 0.762 | 0.539 | 0.632 | 0.902 | 0.646 ± 0.033 |
| Decision Tree (`depth=5`, `leaf=10`) | 0.730 | 0.607 | 0.663 | 0.904 | 0.748 ± 0.034 |
| **KNN (`k = 5`) — Deployed Model** | **0.857** | **0.809** | **0.832** | **0.949** | **0.806 ± 0.024** |

> **Known limitation:** The dataset aggregates 9 months of subscriber activity into static totals without monthly timestamps, so sudden recent usage drops ("silent churners") and dormant backup SIM cards can be difficult to distinguish.

## Repository Structure

- `app.py` — Streamlit web application and feature preparation logic.
- `model.joblib` — Serialized scikit-learn `Pipeline` (`ColumnTransformer` + `StandardScaler` + `KNeighborsClassifier(n_neighbors=5)`).
- `requirements.txt` — Pinned Python dependencies matching the environment used to serialize the model.
- `README.md` — Project and application documentation.

## Running Locally

Install the pinned dependencies and launch Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment

The repository is structured for direct deployment on **Streamlit Community Cloud** using `app.py` as the main entry point, with all required runtime artifacts (`model.joblib` and `requirements.txt`) in the repository root.

# Telecom Customer Churn Predictor

An interactive Streamlit web application that predicts whether a telecom subscriber is likely to **stay** or **churn** (cancel their service), powered by a pre-trained **K-Nearest Neighbours (`k = 5`)** classification pipeline trained on the [UCI Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset).

## About the Web App

The interface is designed as a clean, light-mode monochrome SaaS analytics dashboard (**ParsTel Retention Analytics**), pairing cool off-white frosted cards with jet-black and charcoal accents (`#09090B` / `#18181B` / `#3F3F46`), `Inter` + `JetBrains Mono` typography, and a centered studio backdrop of a black vintage telephone handset suspended on a coiled spring cord:

- **Pre-trained model loading:** Loads the saved scikit-learn pipeline from `model.joblib` once via `@st.cache_resource`—the model is never retrained on page load or prediction.
- **Header card & KPIs:** Displays the app title, concise prediction summary, and four minimal tabular-monospace KPI tiles (`Accuracy: 94.9%`, `Churn F1: 0.832`, `Recall: 80.9%`, `Dataset: 2,850`).
- **Equal-height three-column grid:** Uses Streamlit `height="stretch"` containers and flexbox alignment inside a proportionally scaled `82rem` centered layout (stacking cleanly on mobile):
  - *Account & Tariff:* Click-to-toggle dropdowns (`filter_mode=None`) for `Complains`, `Account Status`, `Tariff Plan`, and `Age Group`, plus charcoal sliders for `Subscription Length` and `Charge Amount`.
  - *Usage & Billing:* Six single-frame numeric steppers (`Seconds of Use`, `Frequency of Use`, `Call Failure`, `Frequency of SMS`, `Distinct Called Numbers`, `Customer Value`), a monochrome `Auto-Computed Failure Rate` readout (`Call Failure / Frequency of Use`, safely `0.00` when `Frequency of Use` is `0`), and a bottom-pinned preprocessing status line.
  - *Prediction Desk:* Light-outlined quick sample buttons (`Sample: Stay`, `Sample: Churn`, `Reset Defaults`), the full-width Jet Black **Predict** button, and a clean borderless verdict panel that switches from a calm dashed ready state to crisp Jet Black (`#111827`, **Stay**) or Crimson (`#DC2626`, **Churn**) badges, probability bars, 5-nearest-neighbour votes (`X/5 churned`), and neutral slate subscriber signals.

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

- `app.py` — Minimal Streamlit entrypoint coordinating the header card, equal-height three-column layout, and prediction service.
- `src/config.py` — File paths, feature schema, input options, model KPIs, and demo presets.
- `src/model_service.py` — Cached `model.joblib` loader, feature engineering (`Failure Rate`, encoding, `np.sqrt`), and inference pipeline.
- `src/ui_components.py` — Modular SaaS dashboard sections, cached PNG asset loader, click-to-toggle dropdowns, and verdict card renderers.
- `assets/style.css` — External light-mode monochrome stylesheet (`#F4F6F9` canvas, frosted white cards, `#18181B` obsidian accents).
- `assets/handset_bg.png` — Centered transparent studio cutout of a horizontal upward-curved black vintage telephone handset suspended on a coiled cord (desktop).
- `assets/handset_bg_mobile.png` — Extended-cord vertical variant of the hanging handset backdrop tailored for portrait mobile screens.
- `.streamlit/config.toml` — Native Streamlit monochrome light theme palette and `toolbarMode = "viewer"` client configuration.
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

The repository is structured for direct deployment on **Streamlit Community Cloud** using `app.py` as the main entry point, with all required runtime artifacts (`model.joblib`, `requirements.txt`, `src/`, `assets/`, and `.streamlit/config.toml`) included in the repository.

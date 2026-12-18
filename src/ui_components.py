"""Reusable Streamlit UI sections and monochrome SaaS analytics components."""

import base64
import html
from pathlib import Path
import streamlit as st

from src.config import (
    AGE_GROUP_LABELS,
    AGE_GROUP_OPTIONS,
    COMPLAINS_OPTIONS,
    HANDSET_BG_PATH,
    HANDSET_MOBILE_BG_PATH,
    MODEL_KPIS,
    PRESETS,
    STATUS_OPTIONS,
    STYLE_PATH,
    TARIFF_OPTIONS,
)
from src.model_service import (
    PredictionResult,
    SubscriberInput,
    compute_failure_rate,
)

ACCOUNT_ICON_SVG = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<circle cx="12" cy="8" r="3.5" stroke="#18181B" stroke-width="1.8"/>'
    '<path d="M5 19.5C5.8 16.3 8.5 14.5 12 14.5C15.5 14.5 18.2 16.3 19 19.5" '
    'stroke="#18181B" stroke-width="1.8" stroke-linecap="round"/>'
    "</svg>"
)

USAGE_ICON_SVG = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M3 13H7L10 6L14 18L17 13H21" stroke="#18181B" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

DESK_ICON_SVG = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M12 3L19 7V17L12 21L5 17V7L12 3Z" stroke="#18181B" stroke-width="1.8" '
    'stroke-linejoin="round"/>'
    '<circle cx="12" cy="12" r="2.2" fill="#18181B"/>'
    "</svg>"
)

IDLE_ICON_SVG = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<circle cx="12" cy="12" r="8.5" stroke="#71717A" stroke-width="1.6"/>'
    '<path d="M12 8V12L14.8 13.8" stroke="#18181B" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)


@st.cache_data
def _load_png_data_uri(image_path: str, mtime_ns: int) -> str:
    """Encode a local transparent PNG asset as a CSS data URI (cache-busted by mtime)."""
    del mtime_ns
    raw_bytes = Path(image_path).read_bytes()
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return f"url('data:image/png;base64,{encoded}')"


def init_session_state() -> None:
    """Populate default widget values on first render."""
    for key, val in PRESETS["default"].items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_name: str) -> None:
    """Apply a named sample profile to session state."""
    for key, val in PRESETS[preset_name].items():
        st.session_state[key] = val


def inject_styles() -> None:
    """Load the external monochrome SaaS stylesheet with cached desktop & mobile backdrops."""
    handset_uri = _load_png_data_uri(
        str(HANDSET_BG_PATH), HANDSET_BG_PATH.stat().st_mtime_ns
    )
    handset_mobile_uri = _load_png_data_uri(
        str(HANDSET_MOBILE_BG_PATH), HANDSET_MOBILE_BG_PATH.stat().st_mtime_ns
    )
    css = STYLE_PATH.read_text(encoding="utf-8")
    asset_vars = (
        ":root {\n"
        f"    --handset-bg-url: {handset_uri};\n"
        f"    --handset-mobile-bg-url: {handset_mobile_uri};\n"
        "}\n"
    )
    st.markdown(f"<style>{asset_vars}{css}</style>", unsafe_allow_html=True)


def render_header() -> None:
    """Render the crisp monochrome full-width header card with 4 minimal KPI tiles."""
    kpi_tiles = "".join(
        f'<div class="kpi-tile">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f"</div>"
        for label, value in MODEL_KPIS
    )

    st.markdown(
        f"""
        <header class="saas-header">
            <div class="saas-header-grid">
                <div>
                    <div class="brand-pill">
                        <span class="brand-dot"></span>
                        ParsTel Retention Analytics
                    </div>
                    <div class="header-title" role="heading" aria-level="1">Telecom Customer Churn Predictor</div>
                    <p class="header-subtitle">
                        Predict whether a telecom subscriber is likely to stay or churn using our
                        pre-trained K-Nearest Neighbours (KNN, k = 5) model on the UCI Iranian Churn dataset.
                    </p>
                </div>
                <div class="kpi-grid">{kpi_tiles}</div>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def _render_card_head(
    icon_svg: str, title: str, meta: str, accent_dark: bool = False
) -> None:
    pill_cls = "card-meta-pill dark" if accent_dark else "card-meta-pill"
    st.markdown(
        f"""
        <div class="card-head">
            <div class="card-head-left">
                <span class="card-head-icon">{icon_svg}</span>
                <div class="card-head-title" role="heading" aria-level="2">{html.escape(title)}</div>
            </div>
            <span class="{pill_cls}">{html.escape(meta)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_account_card() -> dict:
    """Render Column 1 (Account & Tariff) with click-to-toggle dropdowns."""
    with st.container(border=True, height="stretch", key="card_account"):
        _render_card_head(ACCOUNT_ICON_SVG, "Account & Tariff", "6 fields")

        complains_label = st.selectbox(
            "Complains",
            COMPLAINS_OPTIONS,
            key="complains_label",
            filter_mode=None,
        )
        status_label = st.selectbox(
            "Account Status",
            STATUS_OPTIONS,
            key="status_label",
            filter_mode=None,
        )
        tariff_label = st.selectbox(
            "Tariff Plan",
            TARIFF_OPTIONS,
            key="tariff_label",
            filter_mode=None,
        )
        age_group_label = st.selectbox(
            "Age Group",
            AGE_GROUP_LABELS,
            key="age_group_label",
            filter_mode=None,
        )
        subscription_length = st.slider(
            "Subscription Length (months)",
            min_value=1,
            max_value=60,
            key="subscription_length",
        )
        charge_amount = st.slider(
            "Charge Amount (0 = lowest, 10 = highest)",
            min_value=0,
            max_value=10,
            key="charge_amount",
        )

    return {
        "complains": 1 if complains_label == "Yes (1)" else 0,
        "status": 1 if status_label == "Active (1)" else 2,
        "tariff_plan": 1 if tariff_label == "Pay-as-you-go (1)" else 2,
        "age_group": AGE_GROUP_OPTIONS[age_group_label],
        "subscription_length": int(subscription_length),
        "charge_amount": int(charge_amount),
    }


def render_usage_card() -> dict:
    """Render Column 2 (Usage & Billing) and return raw numeric values."""
    with st.container(border=True, height="stretch", key="card_usage"):
        _render_card_head(USAGE_ICON_SVG, "Usage & Billing", "6 fields + ratio")

        r1_a, r1_b = st.columns(2, gap="small")
        with r1_a:
            seconds_of_use = st.number_input(
                "Seconds of Use",
                min_value=0,
                max_value=50000,
                step=10,
                key="seconds_of_use",
            )
        with r1_b:
            frequency_of_use = st.number_input(
                "Frequency of Use (calls)",
                min_value=0,
                max_value=1000,
                step=1,
                key="frequency_of_use",
            )

        r2_a, r2_b = st.columns(2, gap="small")
        with r2_a:
            call_failure = st.number_input(
                "Call Failure",
                min_value=0,
                max_value=200,
                step=1,
                key="call_failure",
            )
        with r2_b:
            frequency_of_sms = st.number_input(
                "Frequency of SMS",
                min_value=0,
                max_value=2000,
                step=1,
                key="frequency_of_sms",
            )

        r3_a, r3_b = st.columns(2, gap="small")
        with r3_a:
            distinct_called_numbers = st.number_input(
                "Distinct Called Numbers",
                min_value=0,
                max_value=500,
                step=1,
                key="distinct_called_numbers",
            )
        with r3_b:
            customer_value = st.number_input(
                "Customer Value",
                min_value=0.0,
                max_value=10000.0,
                step=10.0,
                format="%.2f",
                key="customer_value",
            )

        live_failure_rate = compute_failure_rate(
            int(call_failure), int(frequency_of_use)
        )
        st.markdown(
            f"""
            <div class="failure-rate-card">
                <div>
                    <div class="failure-rate-label">Auto-Computed Failure Rate</div>
                    <div class="failure-rate-formula">Call Failure / Frequency of Use</div>
                </div>
                <div class="failure-rate-pill">{live_failure_rate:.2f} ({live_failure_rate:.1%})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="pipeline-caption">
                <span><strong>TRANSFORMS:</strong> sqrt(5 usage cols) + StandardScaler(9 cols)</span>
                <span><strong>STATUS:</strong> READY</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return {
        "seconds_of_use": int(seconds_of_use),
        "frequency_of_use": int(frequency_of_use),
        "call_failure": int(call_failure),
        "frequency_of_sms": int(frequency_of_sms),
        "distinct_called_numbers": int(distinct_called_numbers),
        "customer_value": float(customer_value),
    }


def build_subscriber_input(account: dict, usage: dict) -> SubscriberInput:
    """Combine account and usage dictionaries into a typed SubscriberInput."""
    return SubscriberInput(**account, **usage)


def render_desk_header() -> None:
    """Render header for Column 3 (Prediction Desk)."""
    _render_card_head(DESK_ICON_SVG, "Prediction Desk", "KNN k = 5", accent_dark=True)


def render_preset_controls() -> None:
    """Render clean light-outlined sample profile buttons."""
    st.markdown(
        '<div class="preset-heading">Quick sample profiles</div>',
        unsafe_allow_html=True,
    )
    b1, b2 = st.columns(2, gap="small")
    with b1:
        st.button(
            "Sample: Stay",
            on_click=apply_preset,
            args=("stay_demo",),
            use_container_width=True,
        )
    with b2:
        st.button(
            "Sample: Churn",
            on_click=apply_preset,
            args=("churn_demo",),
            use_container_width=True,
        )
    st.button(
        "Reset Defaults",
        on_click=apply_preset,
        args=("default",),
        use_container_width=True,
    )


def render_predict_button() -> bool:
    """Render full-width Jet Black Predict CTA button."""
    return st.button("Predict", type="primary", use_container_width=True)


def render_verdict_idle(subscriber: SubscriberInput) -> None:
    """Render calm light dashed idle box filling remaining card height."""
    complaint_val = "Yes" if subscriber.complains == 1 else "No"
    status_val = "Non-active" if subscriber.status == 2 else "Active"
    st.markdown(
        f"""
        <div class="verdict-idle">
            <div class="idle-icon">{IDLE_ICON_SVG}</div>
            <div class="idle-title">Ready to Predict</div>
            <p class="idle-desc">
                Adjust subscriber inputs or load a sample profile above, then click
                <strong>Predict</strong> to evaluate churn risk with the saved model.
            </p>
            <div class="tag-list">
                <span class="neutral-tag">Complaint: <span class="mono-num">{complaint_val}</span></span>
                <span class="neutral-tag">Status: <span class="mono-num">{status_val}</span></span>
                <span class="neutral-tag">Calls: <span class="mono-num">{subscriber.frequency_of_use}</span></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(
    result: PredictionResult, subscriber: SubscriberInput
) -> None:
    """Render Monochrome Obsidian (Stay) or Crimson (Churn) alert verdict panel."""
    is_churn = result.prediction == 1
    state_class = "churn" if is_churn else "stay"
    risk_label = "High Risk · Churn Alert" if is_churn else "Low Risk · Retained"
    headline = (
        "Prediction: Churn (Likely to leave)"
        if is_churn
        else "Prediction: Stay (Likely to remain)"
    )
    subtitle = (
        "Subscriber matches historical churn neighbours — recommended for proactive outreach."
        if is_churn
        else "Subscriber profile aligns closely with retained customers in the base."
    )

    votes_html = "".join(
        ['<span class="vote-cell churn" title="Churned neighbour">C</span>']
        * result.churn_votes
        + ['<span class="vote-cell stay" title="Retained neighbour">S</span>']
        * result.stay_votes
    )

    complaint_val = "Yes" if subscriber.complains == 1 else "No"
    status_val = "Non-active" if subscriber.status == 2 else "Active"
    plan_val = "Pay-as-you-go" if subscriber.tariff_plan == 1 else "Contractual"

    signals = [
        ("Complaint", complaint_val, subscriber.complains == 1),
        ("Status", status_val, subscriber.status == 2),
        ("Plan", plan_val, False),
        ("Failure Rate", f"{result.failure_rate:.1%}", result.failure_rate >= 0.25),
    ]
    signals_html = "".join(
        f'<span class="neutral-tag{" alert" if is_alert else ""}">'
        f'{html.escape(k)}: <span class="mono-num">{html.escape(v)}</span>'
        f"</span>"
        for k, v, is_alert in signals
    )

    bar_width = max(4, int(round(result.churn_prob * 100)))

    st.markdown(
        f"""
        <div class="verdict-card {state_class}">
            <div>
                <div class="verdict-pill">{risk_label}</div>
                <div class="verdict-headline">{headline}</div>
                <p class="verdict-sub">{subtitle}</p>
                <div class="prob-header">
                    <span class="prob-label">Churn Probability</span>
                    <span class="prob-value">{result.churn_prob:.0%}</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill {state_class}" style="width: {bar_width}%;"></div>
                </div>
            </div>
            <div>
                <div class="vote-section">
                    <div class="section-micro-label">5 Nearest Neighbours (C = Churn, S = Stay)</div>
                    <div class="vote-row">
                        {votes_html}
                        <span class="vote-summary">{result.churn_votes}/5 churned</span>
                    </div>
                </div>
                <div class="section-micro-label">Key subscriber signals</div>
                <div class="tag-list left">{signals_html}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render minimal light footer with pipeline and dataset metadata."""
    st.markdown(
        """
        <footer class="saas-footer">
            <span>Loaded once from <code>model.joblib</code> (ColumnTransformer + StandardScaler + KNN k=5)</span>
            <span>UCI Iranian Churn Dataset &middot; <code>80/20</code> stratified split (<code>n = 2,850</code>)</span>
        </footer>
        """,
        unsafe_allow_html=True,
    )

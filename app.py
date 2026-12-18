"""Streamlit entrypoint for the Telecom Customer Churn Predictor."""

import streamlit as st

from src.model_service import load_model, predict_subscriber
from src.ui_components import (
    build_subscriber_input,
    init_session_state,
    inject_styles,
    render_account_card,
    render_desk_header,
    render_footer,
    render_header,
    render_predict_button,
    render_prediction_card,
    render_preset_controls,
    render_usage_card,
    render_verdict_idle,
)

st.set_page_config(
    page_title="ParsTel Retention Analytics | Churn Predictor",
    page_icon="🇮🇷",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def main() -> None:
    inject_styles()
    init_session_state()
    model = load_model()

    render_header()

    col_account, col_usage, col_desk = st.columns([1.0, 1.18, 1.02], gap="medium")

    with col_account:
        account = render_account_card()

    with col_usage:
        usage = render_usage_card()

    subscriber = build_subscriber_input(account, usage)

    with col_desk:
        with st.container(border=True, height="stretch", key="card_desk"):
            render_desk_header()
            render_preset_controls()
            if render_predict_button():
                result = predict_subscriber(model, subscriber)
                render_prediction_card(result, subscriber)
            else:
                render_verdict_idle(subscriber)

    render_footer()


if __name__ == "__main__":
    main()

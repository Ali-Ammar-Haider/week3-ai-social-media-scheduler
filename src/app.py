"""SocialPulse AI – Intelligent Social Media Analytics & Marketing Optimization Platform.

Standalone Streamlit entrypoint. Run with:
    streamlit run src/app.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.analytics.dashboard import (  # noqa: E402
    render_best_time_tab,
    render_content_performance_tab,
    render_dataset_banner,
    render_ml_predictor_tab,
    render_overview_tab,
    render_recommendations_tab,
    render_schema_and_template_expander,
)
from src.analytics.data_pipeline import (  # noqa: E402
    LEARNHUB_SIMULATED_CSV_PATH,
    UCI_CSV_PATH,
    build_upload_template_df,
    ensure_default_datasets_exist,
    load_and_validate_dataset,
    read_uploaded_csv_bytes,
)
from src.analytics.models import ModelSuite, train_or_load_models  # noqa: E402
from src.social_media_scheduler.ui import render_ui  # noqa: E402


def inject_custom_css() -> None:
    """Inject clean styling for hero headers, badges, and metric cards."""
    st.markdown(
        """
        <style>
        .hero-wrap {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 16px;
            padding: 1.6rem 2rem;
            margin-bottom: 1.25rem;
            color: #f8fafc;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.18);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(56, 189, 248, 0.18);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.65rem;
        }
        .hero-title {
            font-size: 1.9rem;
            font-weight: 800;
            line-height: 1.2;
            margin-bottom: 0.45rem;
            color: #ffffff;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            line-height: 1.55;
            color: #cbd5e1;
            max-width: 960px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_builtin_dataset(mode: str):
    ensure_default_datasets_exist()
    if mode == "UCI Facebook Metrics (Real Public Dataset)":
        return load_and_validate_dataset(UCI_CSV_PATH, dataset_name="UCI Facebook Metrics (Moro et al., 2016)")
    return load_and_validate_dataset(
        LEARNHUB_SIMULATED_CSV_PATH,
        dataset_name="LearnHub Academy (Simulated Prototype)",
    )


@st.cache_resource(show_spinner="Training / loading chronological ML models...")
def _get_cached_model_suite(df: pd.DataFrame, dataset_key: str, retrain_nonce: int) -> ModelSuite:
    return train_or_load_models(df, dataset_key=dataset_key, force_retrain=(retrain_nonce > 0))


def main() -> None:
    """Configure page, manage dataset/model state, and render the SocialPulse AI platform."""
    st.set_page_config(
        page_title="SocialPulse AI – Social Media Analytics & Marketing Optimization",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    ensure_default_datasets_exist()

    st.markdown(
        """
        <div class="hero-wrap">
            <div class="hero-badge">SocialPulse AI • Data Science &amp; Marketing ML Platform</div>
            <div class="hero-title">📊 SocialPulse AI – Social Media Analytics &amp; Marketing Optimization</div>
            <div class="hero-subtitle">
                End-to-end engagement analytics, leakage-free Machine Learning engagement prediction,
                data-driven posting time optimization, content archetype clustering, AI marketing recommendations,
                and an upgraded 7-day AI campaign scheduler originally built for LearnHub Academy.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "retrain_counts" not in st.session_state:
        st.session_state.retrain_counts = {}

    with st.sidebar:
        st.header("Data & Model Controls")
        source_mode = st.radio(
            "Select Active Dataset",
            [
                "LearnHub Academy (Simulated Prototype)",
                "UCI Facebook Metrics (Real Public Dataset)",
                "Upload Custom CSV",
            ],
            index=0,
        )

        uploaded_file = None
        if source_mode == "Upload Custom CSV":
            uploaded_file = st.file_uploader("Upload Post Analytics CSV", type=["csv"])

        template_bytes = build_upload_template_df().to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV Template",
            data=template_bytes,
            file_name="socialpulse_upload_template.csv",
            mime="text/csv",
            use_container_width=True,
        )

        retrain_clicked = st.button("Retrain ML Models", use_container_width=True)

        st.divider()
        st.caption(
            "**Developer:** Ali Ammar Haider\n\n"
            "**Origin:** SafeX Internship Week 3 -> Upgraded University Data Science Project"
        )

    # Load active dataset with delimiter/UCI detection and validation feedback
    try:
        if source_mode == "Upload Custom CSV" and uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            file_hash = hashlib.md5(raw_bytes).hexdigest()[:10]
            parsed_df, is_uci = read_uploaded_csv_bytes(raw_bytes)
            ds_label = f"{uploaded_file.name} (UCI Format)" if is_uci else uploaded_file.name
            df, report = load_and_validate_dataset(parsed_df, dataset_name=ds_label)
            dataset_key = f"upload_{file_hash}"
        elif source_mode == "Upload Custom CSV":
            st.info("Upload a CSV in the sidebar (or download the CSV template) to analyze your own data. Showing Simulated Prototype dataset meanwhile.")
            df, report = _load_builtin_dataset("LearnHub Academy (Simulated Prototype)")
            dataset_key = "learnhub_sim"
        else:
            df, report = _load_builtin_dataset(source_mode)
            dataset_key = "uci_facebook" if "UCI" in source_mode else "learnhub_sim"
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        render_schema_and_template_expander(template_bytes)
        return

    if retrain_clicked:
        st.session_state.retrain_counts[dataset_key] = st.session_state.retrain_counts.get(dataset_key, 0) + 1

    render_dataset_banner(report)
    render_schema_and_template_expander(template_bytes)

    valid_ml_rows = int(df["engagement_rate"].notna().sum()) if "engagement_rate" in df.columns else len(df)
    model_suite: Optional[ModelSuite] = None
    if valid_ml_rows < 40:
        st.warning(
            f"**Analytics-Only Mode ({valid_ml_rows} valid post(s) with positive impressions):** "
            "At least **40 valid posts** are required to train and chronologically evaluate ML models. "
            "Descriptive analytics, posting heatmaps, and the 7-day scheduler remain available; "
            "ML engagement prediction, model evaluation, and ML recommendations are disabled."
        )
    else:
        try:
            ds_nonce = st.session_state.retrain_counts.get(dataset_key, 0)
            model_suite = _get_cached_model_suite(df, dataset_key, ds_nonce)
        except Exception as exc:
            st.warning(f"ML model training skipped ({exc}). Descriptive analytics and scheduler remain available.")
            model_suite = None

    tabs = st.tabs(
        [
            "📊 Overview & Analytics",
            "📝 Content Performance",
            "⏰ Best Posting Time",
            "🤖 ML Predictor & Evaluation",
            "💡 AI Recommendations",
            "📅 7-Day AI Scheduler",
        ]
    )

    with tabs[0]:
        render_overview_tab(df)
    with tabs[1]:
        render_content_performance_tab(df, report)
    with tabs[2]:
        render_best_time_tab(df, model_suite)
    with tabs[3]:
        render_ml_predictor_tab(df, model_suite)
    with tabs[4]:
        render_recommendations_tab(df, model_suite)
    with tabs[5]:
        render_ui(active_df=df, model_suite=model_suite, show_hero=False)

    st.divider()
    st.caption(
        "**SocialPulse AI** | Built with Python, Pandas, NumPy, Scikit-learn, Plotly & Streamlit | "
        "Predictions are statistical estimates based on the active dataset."
    )


if __name__ == "__main__":
    main()

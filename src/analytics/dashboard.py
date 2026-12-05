"""Interactive Plotly & Streamlit Analytics Dashboard Tabs for SocialPulse AI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics.data_pipeline import (
    DAY_NAMES,
    REQUIRED_COLUMN_DOCS,
    DatasetReport,
)
from src.analytics.eda import (
    analyze_content_signals,
    cluster_post_archetypes,
    compute_day_hour_heatmap,
    compute_engagement_trends,
    compute_kpis,
    summarize_by_dimension,
)
from src.analytics.models import ModelSuite, predict_posts_batch
from src.analytics.recommender import (
    format_hour_12h,
    generate_weekly_strategy_mix,
    recommend_best_posting_times,
    run_what_if_recommendations,
)


def render_dataset_banner(report: DatasetReport) -> None:
    """Display an unambiguous transparency badge indicating real vs. simulated data."""
    if report.is_simulated:
        st.warning(
            f"**Dataset Active:** `{report.dataset_name}` | "
            f"**Origin:** `SIMULATED PROTOTYPE DATA` (`{report.row_count:,}` rows, `{report.date_min}` to `{report.date_max}`). "
            "All records in this mode are **synthetic benchmark data** created for multi-platform EdTech prototyping—**not** actual LearnHub Academy historical metrics."
        )
    elif report.data_origin == "REAL_PUBLIC_UCI_FACEBOOK":
        st.info(
            f"**Dataset Active:** `{report.dataset_name}` | "
            f"**Origin:** `REAL PUBLIC BENCHMARK` (`{report.row_count:,}` Facebook posts from 2014, Moro et al., 2016, UCI ML Repository). "
            "Note: This public dataset covers Facebook only and omits caption text/hashtags."
        )
    else:
        st.success(
            f"**Dataset Active:** `{report.dataset_name}` | "
            f"**Origin:** `{report.data_origin}` (`{report.row_count:,}` rows, `{report.date_min}` to `{report.date_max}`)."
        )

    if report.warnings:
        with st.expander("Dataset Validation Notes", expanded=False):
            for w in report.warnings:
                st.caption(f"- {w}")


def render_schema_and_template_expander(template_csv_bytes: bytes) -> None:
    """Render downloadable CSV template and required column documentation."""
    with st.expander("CSV Upload Schema & Downloadable Template", expanded=False):
        st.markdown(
            "Upload your own post-level analytics CSV to analyze real historical performance and retrain the ML models. "
            "Post-publish columns (`impressions`, `likes`, `comments`, `shares`, `saves`) are used **only** as target outcomes and never as model inputs."
        )
        st.download_button(
            "Download CSV Template (socialpulse_upload_template.csv)",
            data=template_csv_bytes,
            file_name="socialpulse_upload_template.csv",
            mime="text/csv",
        )
        st.dataframe(pd.DataFrame(REQUIRED_COLUMN_DOCS), use_container_width=True, hide_index=True)


def render_overview_tab(df: pd.DataFrame) -> None:
    """Tab 1: Descriptive Social Media Engagement Analytics."""
    st.subheader("Social Media Engagement Analytics (Historical / Active Dataset)")

    f1, f2 = st.columns(2)
    with f1:
        plat_options = ["All"] + sorted(df["platform"].unique().tolist())
        sel_plat = st.selectbox("Filter Platform (Analytics)", plat_options, key="eda_plat_filter")
    with f2:
        topic_options = ["All"] + sorted(df["topic"].unique().tolist())
        sel_topic = st.selectbox("Filter Topic (Analytics)", topic_options, key="eda_topic_filter")

    filtered = df.copy()
    if sel_plat != "All":
        filtered = filtered[filtered["platform"] == sel_plat]
    if sel_topic != "All":
        filtered = filtered[filtered["topic"] == sel_topic]

    if filtered.empty:
        st.warning("No posts match the selected filter combination.")
        return

    kpis = compute_kpis(filtered)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Posts", f"{kpis['total_posts']:,}")
    m2.metric("Total Impressions", f"{kpis['total_impressions']:,}")
    m3.metric("Mean Engagement Rate", f"{kpis['mean_engagement_rate']:.2f}%", f"Median: {kpis['median_engagement_rate']:.2f}%")
    m4.metric("Top Platform", kpis["top_platform"])
    m5.metric("Top Content Format", kpis["top_content_type"])

    c1, c2 = st.columns(2)
    with c1:
        trend_df = compute_engagement_trends(filtered)
        if not trend_df.empty:
            fig_trend = px.line(
                trend_df,
                x="period",
                y="avg_engagement_rate",
                color="platform",
                markers=True,
                title="Engagement Rate Trend Over Time",
                labels={"period": "Month", "avg_engagement_rate": "Avg Engagement Rate (%)", "platform": "Platform"},
            )
            fig_trend.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_trend, use_container_width=True)

    with c2:
        plat_summary = summarize_by_dimension(filtered, "platform")
        if not plat_summary.empty:
            fig_plat = px.bar(
                plat_summary,
                x="platform",
                y="avg_engagement_rate",
                color="platform",
                text="avg_engagement_rate",
                title="Average Engagement Rate by Platform",
                labels={"platform": "Platform", "avg_engagement_rate": "Avg Engagement Rate (%)"},
            )
            fig_plat.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_plat.update_layout(height=360, showlegend=False, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_plat, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fmt_summary = summarize_by_dimension(filtered, "content_type")
        if not fmt_summary.empty:
            fig_fmt = px.bar(
                fmt_summary,
                x="avg_engagement_rate",
                y="content_type",
                orientation="h",
                color="avg_engagement_rate",
                color_continuous_scale="Blues",
                title="Engagement Rate by Content Format",
                labels={"content_type": "Format", "avg_engagement_rate": "Avg Engagement Rate (%)"},
            )
            fig_fmt.update_layout(height=350, coloraxis_showscale=False, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_fmt, use_container_width=True)

    with c4:
        sample_scatter = filtered.sample(min(len(filtered), 600), random_state=42)
        fig_sc = px.scatter(
            sample_scatter,
            x="impressions",
            y="engagement_rate",
            color="platform",
            hover_data=["topic", "content_type", "likes", "comments", "shares"],
            title="Impressions vs. Engagement Rate (Post Sample)",
            labels={"impressions": "Impressions", "engagement_rate": "Engagement Rate (%)"},
        )
        fig_sc.update_layout(height=350, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_sc, use_container_width=True)


def render_content_performance_tab(df: pd.DataFrame, report: DatasetReport) -> None:
    """Tab 2: Content Performance Analysis, Text Signals & KMeans Post Archetypes."""
    st.subheader("Content Performance & Behavioral Post Archetypes")

    c1, c2 = st.columns(2)
    with c1:
        topic_df = summarize_by_dimension(df, "topic")
        fig_topic = px.bar(
            topic_df,
            x="avg_engagement_rate",
            y="topic",
            orientation="h",
            color="avg_engagement_rate",
            color_continuous_scale="Teal",
            title="Topic / Category Engagement Leaderboard",
            labels={"topic": "Topic / Category", "avg_engagement_rate": "Avg Engagement Rate (%)"},
        )
        fig_topic.update_layout(height=360, coloraxis_showscale=False, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_topic, use_container_width=True)

    with c2:
        tone_df = summarize_by_dimension(df, "tone")
        fig_tone = px.bar(
            tone_df,
            x="tone",
            y="avg_engagement_rate",
            color="tone",
            text="avg_engagement_rate",
            title="Engagement Rate by Messaging Tone / Type",
            labels={"tone": "Tone / Distribution", "avg_engagement_rate": "Avg Engagement Rate (%)"},
        )
        fig_tone.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_tone.update_layout(height=360, showlegend=False, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_tone, use_container_width=True)

    st.markdown("#### Caption & Distribution Signals")
    signals = analyze_content_signals(df)
    if report.has_text_features and "length_buckets" in signals:
        s1, s2, s3 = st.columns(3)
        with s1:
            fig_len = px.bar(
                signals["length_buckets"],
                x="length_bucket",
                y="avg_engagement_rate",
                title="Caption Length vs. Engagement",
                labels={"length_bucket": "Length Bucket", "avg_engagement_rate": "Avg Eng. Rate (%)"},
            )
            fig_len.update_layout(height=300, margin=dict(l=15, r=15, t=40, b=20))
            st.plotly_chart(fig_len, use_container_width=True)
        with s2:
            fig_tag = px.bar(
                signals["hashtag_buckets"],
                x="hashtag_bucket",
                y="avg_engagement_rate",
                title="Hashtag Count vs. Engagement",
                labels={"hashtag_bucket": "Hashtag Count", "avg_engagement_rate": "Avg Eng. Rate (%)"},
            )
            fig_tag.update_layout(height=300, margin=dict(l=15, r=15, t=40, b=20))
            st.plotly_chart(fig_tag, use_container_width=True)
        with s3:
            if "text_signals" in signals and not signals["text_signals"].empty:
                st.markdown("**CTA & Question Impact**")
                st.dataframe(signals["text_signals"], use_container_width=True, hide_index=True)
            if "sponsored_comparison" in signals:
                st.markdown("**Organic vs. Sponsored**")
                st.dataframe(signals["sponsored_comparison"], use_container_width=True, hide_index=True)
    else:
        st.info("Active dataset has no caption text/hashtags; showing Organic vs. Paid distribution summary only.")
        if "sponsored_comparison" in signals:
            st.dataframe(signals["sponsored_comparison"], use_container_width=True, hide_index=True)

    st.markdown("#### K-Means Post Archetype Segmentation (Unsupervised ML)")
    clustered_df, cluster_summary = cluster_post_archetypes(df, n_clusters=4)
    if cluster_summary.empty:
        st.info("At least 12 valid posts (with positive impressions) are required for K-Means post archetype segmentation.")
    else:
        k1, k2 = st.columns([1.2, 1])
        with k1:
            st.dataframe(cluster_summary, use_container_width=True, hide_index=True)
        with k2:
            fig_cl = px.bar(
                cluster_summary,
                x="archetype",
                y="avg_engagement_rate",
                color="archetype",
                text="posts",
                title="Archetype Avg Engagement (Label = Post Count)",
                labels={"archetype": "K-Means Archetype", "avg_engagement_rate": "Avg Engagement Rate (%)"},
            )
            fig_cl.update_layout(height=320, showlegend=False, margin=dict(l=15, r=15, t=40, b=20))
            st.plotly_chart(fig_cl, use_container_width=True)


def render_best_time_tab(df: pd.DataFrame, model_suite: Optional[ModelSuite]) -> None:
    """Tab 3: Best Posting Time Heatmap & ML Slot Optimizer."""
    st.subheader("Best Posting Time Prediction & Day-Hour Heatmap")
    st.caption(
        "Historical heatmap applies Empirical-Bayes smoothing so low-sample hours shrink toward the platform mean. "
        "The slot recommender below uses the trained ML model to estimate forward engagement across candidate hours."
    )

    plat_options = ["All"] + sorted(df["platform"].unique().tolist())
    sel_plat = st.selectbox("Select Platform for Heatmap", plat_options, key="heatmap_plat")

    smoothed, raw_mean, counts = compute_day_hour_heatmap(df, platform=sel_plat)

    fig_hm = go.Figure(
        data=go.Heatmap(
            z=smoothed.values,
            x=[f"{h:02d}:00" for h in smoothed.columns],
            y=smoothed.index.tolist(),
            colorscale="YlGnBu",
            customdata=counts.values,
            hovertemplate="Day: %{y}<br>Hour: %{x}<br>Smoothed Eng. Rate: %{z:.2f}%<br>Posts in Slot: %{customdata}<extra></extra>",
        )
    )
    fig_hm.update_layout(
        title=f"Smoothed Engagement Rate (%) by Day & Hour — {sel_plat}",
        xaxis_title="Hour of Day (24h)",
        yaxis_title="Day of Week",
        yaxis=dict(categoryorder="array", categoryarray=list(reversed(DAY_NAMES))),
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    st.markdown("#### ML Posting Window Recommender (Estimated Performance)")
    if model_suite is None:
        st.info(
            "ML Posting Window Recommender is disabled because at least **40 valid posts** are required to train the ML model. "
            "Use the Empirical-Bayes historical heatmap above to inspect observed slot averages."
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    known_plats = model_suite.known_categories.get("platform", ["LinkedIn"])
    known_topics = model_suite.known_categories.get("topic", ["Python Basics"])
    known_fmts = model_suite.known_categories.get("content_type", ["Carousel"])
    known_tones = model_suite.known_categories.get("tone", ["Professional"])

    with c1:
        p_plat = st.selectbox("Platform", known_plats, key="bt_plat")
    with c2:
        p_topic = st.selectbox("Topic", known_topics, key="bt_topic")
    with c3:
        p_fmt = st.selectbox("Content Format", known_fmts, key="bt_fmt")
    with c4:
        p_tone = st.selectbox("Tone", known_tones, key="bt_tone")

    template = {
        "platform": p_plat,
        "topic": p_topic,
        "content_type": p_fmt,
        "tone": p_tone,
        "target_audience": model_suite.known_categories.get("target_audience", ["University Students"])[0],
        "caption_text": f"Master {p_topic} with practical tips! Join our live session today!" if model_suite.has_text_features else "",
        "hashtags": "#EdTech #OnlineLearning #SkillUp" if model_suite.has_text_features else "",
    }
    top_slots = recommend_best_posting_times(template, model_suite, df, top_k=5)
    st.dataframe(top_slots, use_container_width=True, hide_index=True)


def render_ml_predictor_tab(df: pd.DataFrame, model_suite: Optional[ModelSuite]) -> None:
    """Tab 4: Live Engagement Simulator & Honest Chronological Model Evaluation."""
    st.subheader("Engagement Prediction Simulator & Model Evaluation")

    if model_suite is None:
        st.info(
            "**ML Predictor & Evaluation Disabled:** Upload or select a dataset with at least **40 valid posts** "
            "(with positive impressions) to train and evaluate Ridge, Random Forest, and HistGradientBoosting models."
        )
        return

    with st.container():
        st.markdown("#### Live Pre-Publish Engagement Simulator (ML Estimate)")
        c1, c2, c3 = st.columns(3)
        known_plats = model_suite.known_categories.get("platform", ["LinkedIn"])
        known_topics = model_suite.known_categories.get("topic", ["Python Basics"])
        known_fmts = model_suite.known_categories.get("content_type", ["Carousel"])
        known_tones = model_suite.known_categories.get("tone", ["Professional"])
        known_auds = model_suite.known_categories.get("target_audience", ["University Students"])

        with c1:
            sim_plat = st.selectbox("Platform", known_plats, key="sim_plat")
            sim_topic = st.selectbox("Topic", known_topics, key="sim_topic")
            sim_fmt = st.selectbox("Content Format", known_fmts, key="sim_fmt")
        with c2:
            sim_tone = st.selectbox("Tone", known_tones, key="sim_tone")
            sim_aud = st.selectbox("Target Audience", known_auds, key="sim_aud")
            sim_day = st.selectbox("Scheduled Day", DAY_NAMES, key="sim_day")
        with c3:
            sim_hour = st.slider("Scheduled Hour (0-23)", 0, 23, 9, key="sim_hour")
            sim_followers = st.number_input(
                "Current Follower Baseline",
                min_value=100,
                max_value=5000000,
                value=int(model_suite.default_follower_count),
                step=500,
                key="sim_followers",
            )
            sim_sponsored = st.checkbox("Sponsored / Boosted Post", value=False, key="sim_sponsored")

        if model_suite.has_text_features:
            sim_caption = st.text_area(
                "Draft Caption",
                value="Master Python Basics with 1-on-1 mentorship! What coding challenge are you tackling this week? Join our live interactive sessions today!",
                height=90,
                key="sim_caption",
            )
            sim_hashtags = st.text_input("Hashtags", value="#PythonProgramming #LearnPython #EdTech", key="sim_hashtags")
        else:
            sim_caption = ""
            sim_hashtags = ""
            st.info(
                "**Caption & Hashtag Inputs Unavailable:** The active dataset (such as UCI Facebook Metrics) "
                "does not contain caption text or hashtag columns, so text features are unavailable and not analyzed. "
                "Predictions use platform, content format, category/topic, day/hour timing, paid status, and follower baseline."
            )

        draft = {
            "platform": sim_plat,
            "topic": sim_topic,
            "content_type": sim_fmt,
            "tone": sim_tone,
            "target_audience": sim_aud,
            "day_of_week": sim_day,
            "post_hour": sim_hour,
            "follower_count_at_post": sim_followers,
            "is_sponsored": int(sim_sponsored),
            "caption_text": sim_caption,
            "hashtags": sim_hashtags,
        }
        pred = predict_posts_batch([draft], model_suite)[0]

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted Engagement Rate (Est.)", f"{pred['predicted_engagement_rate']:.2f}%")
        r2.metric("Uncertainty Band (± Test RMSE)", f"{pred['confidence_low']:.2f}% – {pred['confidence_high']:.2f}%")
        r3.metric("Predicted Tier (Est.)", pred["predicted_tier"])
        r4.metric("Est. Interactions Proxy", f"~{pred['estimated_interactions_proxy']:,}")

        if pred["tier_probabilities"]:
            prob_df = pd.DataFrame(
                {"Tier": list(pred["tier_probabilities"].keys()), "Probability": list(pred["tier_probabilities"].values())}
            )
            fig_prob = px.bar(
                prob_df,
                x="Tier",
                y="Probability",
                color="Tier",
                title="Predicted Performance Tier Probabilities",
            )
            fig_prob.update_layout(height=240, showlegend=False, yaxis_range=[0, 1], margin=dict(l=15, r=15, t=40, b=15))
            st.plotly_chart(fig_prob, use_container_width=True)

    st.divider()
    st.markdown("#### Chronological Model Evaluation & Data Science Transparency")
    st.caption(
        f"Evaluated strictly on chronological future holdout: **Train = {model_suite.train_size:,} earliest posts**, "
        f"**Test = {model_suite.test_size:,} latest posts**. Selected Regressor: `{model_suite.best_regressor_name}` "
        f"(TimeSeriesSplit 3-Fold Train CV R2: `{model_suite.cv_r2_mean:.3f}`, CV RMSE: `{model_suite.cv_rmse_mean:.3f}%`)."
    )

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Regression Benchmark (Target: `engagement_rate` %)**")
        st.dataframe(model_suite.regression_leaderboard, use_container_width=True, hide_index=True)
    with e2:
        st.markdown(f"**Classification Benchmark (Tiers: Low ≤ {model_suite.tier_thresholds[0]}%, High ≥ {model_suite.tier_thresholds[1]}%)**")
        st.dataframe(model_suite.classification_leaderboard, use_container_width=True, hide_index=True)

    p1, p2 = st.columns(2)
    with p1:
        test_preds = model_suite.test_predictions_df
        fig_avp = px.scatter(
            test_preds,
            x="actual_engagement_rate",
            y="predicted_engagement_rate",
            color="platform",
            title=f"Holdout Actual vs. Predicted ({model_suite.best_regressor_name})",
            labels={"actual_engagement_rate": "Actual Engagement Rate (%)", "predicted_engagement_rate": "Predicted Rate (%)"},
        )
        max_axis = float(max(test_preds["actual_engagement_rate"].max(), test_preds["predicted_engagement_rate"].max(), 1.0))
        fig_avp.add_shape(type="line", x0=0, y0=0, x1=max_axis, y1=max_axis, line=dict(dash="dash", color="gray"))
        fig_avp.update_layout(height=340, margin=dict(l=15, r=15, t=45, b=15))
        st.plotly_chart(fig_avp, use_container_width=True)

    with p2:
        imp_top = model_suite.feature_importance_df.head(10)
        fig_imp = px.bar(
            imp_top,
            x="Importance (RMSE Delta)",
            y="Feature",
            orientation="h",
            title="Top Feature Drivers (Permutation Importance on Test Set)",
        )
        fig_imp.update_layout(height=340, yaxis=dict(autorange="reversed"), margin=dict(l=15, r=15, t=45, b=15))
        st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("Confusion Matrix & Known Model Limitations", expanded=False):
        cm1, cm2 = st.columns([1, 1.4])
        with cm1:
            st.markdown(f"**{model_suite.best_classifier_name} Confusion Matrix (Holdout)**")
            st.dataframe(model_suite.confusion_matrix_df, use_container_width=True)
        with cm2:
            st.markdown("**Documented Methodological Limitations**")
            for lim in model_suite.limitations:
                st.markdown(f"- {lim}")


def render_recommendations_tab(df: pd.DataFrame, model_suite: Optional[ModelSuite]) -> None:
    """Tab 5: AI-Based Marketing Recommendations & Weekly Strategy Mix."""
    st.subheader("AI-Based Marketing Recommendations (Model-Guided Prescriptive Layer)")
    st.caption(
        "Simulates controllable pre-publish changes (format, tone, posting slot, CTA/question) using the trained ML model. "
        "Projected lifts are **model estimates**, not guaranteed outcomes."
    )

    if model_suite is None:
        st.info(
            "**AI Recommendations Disabled:** At least **40 valid posts** (with positive impressions) are required "
            "before model-guided What-If optimization and strategy-mix recommendations can run."
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    known_plats = model_suite.known_categories.get("platform", ["LinkedIn"])
    known_topics = model_suite.known_categories.get("topic", ["Python Basics"])
    known_fmts = model_suite.known_categories.get("content_type", ["Single Image"])
    known_tones = model_suite.known_categories.get("tone", ["Promotional"])

    with c1:
        r_plat = st.selectbox("Draft Platform", known_plats, key="rec_plat")
    with c2:
        r_topic = st.selectbox("Draft Topic", known_topics, key="rec_topic")
    with c3:
        r_fmt = st.selectbox("Current Format", known_fmts, index=min(len(known_fmts) - 1, 0), key="rec_fmt")
    with c4:
        r_tone = st.selectbox("Current Tone", known_tones, index=min(len(known_tones) - 1, 0), key="rec_tone")

    r_day = st.selectbox("Current Day", DAY_NAMES, index=6, key="rec_day")
    r_hour = st.slider("Current Hour", 0, 23, 22, key="rec_hour")

    if model_suite.has_text_features:
        r_cap = st.text_input(
            "Current Draft Caption",
            value=f"Check out our {r_topic} course at LearnHub Academy.",
            key="rec_cap",
        )
        r_tags = "#OnlineLearning #EdTech"
    else:
        r_cap = ""
        r_tags = ""
        st.info(
            "**Caption Recommendations Unavailable:** The active dataset does not contain caption text or hashtag data. "
            "Optimization levers below evaluate format, tone/paid status, and posting window only."
        )

    draft = {
        "platform": r_plat,
        "topic": r_topic,
        "content_type": r_fmt,
        "tone": r_tone,
        "target_audience": model_suite.known_categories.get("target_audience", ["University Students"])[0],
        "day_of_week": r_day,
        "post_hour": r_hour,
        "caption_text": r_cap,
        "hashtags": r_tags,
    }

    res = run_what_if_recommendations(draft, model_suite, df)
    base_rate = res["baseline"]["predicted_engagement_rate"]
    st.metric("Current Draft Predicted Engagement (Est.)", f"{base_rate:.2f}%", f"Tier: {res['baseline']['predicted_tier']}")

    sugg_df = res["suggestions_df"]
    if sugg_df.empty:
        st.success("Your current draft configuration is already near-optimal relative to the trained model's levers!")
    else:
        st.markdown("#### Top Ranked Optimization Levers")
        st.dataframe(sugg_df, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Recommended 7-Day AI Strategy Mix")
    sel_plats = st.multiselect(
        "Target Platforms for Strategy",
        known_plats,
        default=known_plats[: min(3, len(known_plats))],
        key="strat_plats",
    )
    sel_topics = st.multiselect(
        "Target Topics for Strategy",
        known_topics,
        default=known_topics[: min(5, len(known_topics))],
        key="strat_topics",
    )
    if sel_plats and sel_topics:
        strat_df = generate_weekly_strategy_mix(
            historical_df=df,
            model_suite=model_suite,
            platforms=sel_plats,
            topics=sel_topics,
            audience=model_suite.known_categories.get("target_audience", ["University Students"])[0],
        )
        st.dataframe(strat_df.drop(columns=["Best Hour"]), use_container_width=True, hide_index=True)

"""Automated unit and integration tests for SocialPulse AI Data Science & ML modules."""

from __future__ import annotations

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics.data_pipeline import (
    LEARNHUB_SIMULATED_CSV_PATH,
    POST_PUBLISH_OUTCOME_COLUMNS,
    UCI_CSV_PATH,
    UCI_WEEKDAY_MAP,
    UPLOAD_TEMPLATE_CSV_PATH,
    build_upload_template_df,
    detect_csv_delimiter,
    ensure_default_datasets_exist,
    load_and_validate_dataset,
    read_uploaded_csv_bytes,
    temporal_train_test_split,
)
from src.analytics.eda import (
    analyze_content_signals,
    cluster_post_archetypes,
    compute_day_hour_heatmap,
    compute_kpis,
)
from src.analytics.models import predict_posts_batch, train_model_suite
from src.analytics.recommender import (
    generate_weekly_strategy_mix,
    recommend_best_posting_times,
    run_what_if_recommendations,
)
from src.social_media_scheduler.engine import SocialMediaSchedulerEngine


@pytest.fixture(scope="module")
def sim_dataset():
    ensure_default_datasets_exist()
    df, report = load_and_validate_dataset(LEARNHUB_SIMULATED_CSV_PATH, "LearnHub Simulated")
    return df, report


@pytest.fixture(scope="module")
def uci_dataset():
    df, report = load_and_validate_dataset(UCI_CSV_PATH, "UCI Facebook Metrics")
    return df, report


def test_uci_dataset_loading_and_transparency(uci_dataset):
    """Real UCI Facebook Metrics dataset loads 500 rows and is marked non-simulated."""
    df, report = uci_dataset
    assert len(df) == 500
    assert report.is_simulated is False
    assert report.data_origin == "REAL_PUBLIC_UCI_FACEBOOK"
    assert report.platforms == ["Facebook"]
    assert (df["engagement_rate"] >= 0).all()


def test_simulated_dataset_explicitly_labeled(sim_dataset):
    """Simulated LearnHub prototype dataset is clearly flagged with is_simulated=True."""
    df, report = sim_dataset
    assert len(df) == 2400
    assert report.is_simulated is True
    assert report.data_origin == "SIMULATED_PROTOTYPE"
    assert set(report.platforms) == {"Facebook", "Instagram", "LinkedIn", "X (Twitter)"}


def test_upload_template_and_missing_column_validation():
    """CSV template passes validation, while incomplete CSV raises a clear ValueError."""
    ensure_default_datasets_exist()
    tpl_df, tpl_rep = load_and_validate_dataset(UPLOAD_TEMPLATE_CSV_PATH, "Template")
    assert tpl_rep.row_count == 3

    bad_df = pd.DataFrame({"post_id": ["1"], "platform": ["LinkedIn"]})
    with pytest.raises(ValueError, match="Missing required columns"):
        load_and_validate_dataset(bad_df, "BadCSV")


def test_chronological_split_has_no_future_leakage(sim_dataset):
    """Ensure train dates strictly precede or equal test dates."""
    df, _ = sim_dataset
    train_df, test_df = temporal_train_test_split(df, test_size=0.2)
    assert len(train_df) + len(test_df) == len(df)
    assert train_df["published_at"].max() <= test_df["published_at"].min()


def test_eda_kpis_heatmap_and_kmeans(sim_dataset):
    """Verify KPIs, 7x24 Empirical-Bayes heatmap, content signals, and KMeans clustering."""
    df, _ = sim_dataset
    kpis = compute_kpis(df)
    assert kpis["total_posts"] == len(df)
    assert kpis["mean_engagement_rate"] > 0

    smoothed, raw, counts = compute_day_hour_heatmap(df, platform="LinkedIn")
    assert smoothed.shape == (7, 24)
    assert raw.shape == (7, 24)
    assert counts.shape == (7, 24)

    signals = analyze_content_signals(df)
    assert "length_buckets" in signals
    assert "hashtag_buckets" in signals

    clustered, summary = cluster_post_archetypes(df, n_clusters=4)
    assert "archetype" in clustered.columns
    assert len(summary) == 4


def test_ml_training_no_leakage_and_prediction(sim_dataset, uci_dataset):
    """Train suites on both datasets and verify zero post-publish leakage in features."""
    df_sim, _ = sim_dataset
    suite_sim = train_model_suite(df_sim, dataset_key="test_sim")

    # Strict check: no outcome columns in model features
    for col in POST_PUBLISH_OUTCOME_COLUMNS:
        assert col not in suite_sim.feature_columns

    assert len(suite_sim.regression_leaderboard) == 3
    assert len(suite_sim.classification_leaderboard) == 3
    assert not suite_sim.feature_importance_df.empty

    preds = predict_posts_batch(
        [
            {
                "platform": "LinkedIn",
                "topic": "AI Tools",
                "content_type": "Carousel",
                "tone": "Professional",
                "day_of_week": "Tuesday",
                "post_hour": 9,
                "caption_text": "Master AI tools today! Join our live session!",
            }
        ],
        suite_sim,
    )
    assert 0.0 <= preds[0]["predicted_engagement_rate"] <= 100.0
    assert preds[0]["predicted_tier"] in {"Low", "Medium", "High"}

    # Verify real UCI dataset also trains cleanly without text columns
    df_uci, _ = uci_dataset
    suite_uci = train_model_suite(df_uci, dataset_key="test_uci")
    assert suite_uci.has_text_features is False
    assert len(suite_uci.regression_leaderboard) == 3


def test_recommender_and_enriched_scheduler(sim_dataset):
    """Verify slot optimization, What-If recommendations, strategy mix, and calendar enrichment."""
    df, _ = sim_dataset
    suite = train_model_suite(df, dataset_key="test_rec")
    draft = {
        "platform": "LinkedIn",
        "topic": "Python Basics",
        "content_type": "Single Image",
        "tone": "Promotional",
        "day_of_week": "Sunday",
        "post_hour": 22,
        "target_audience": "University Students",
        "caption_text": "Learn Python with us.",
    }

    slots = recommend_best_posting_times(draft, suite, df, top_k=3)
    assert len(slots) == 3

    wif = run_what_if_recommendations(draft, suite, df)
    assert "baseline" in wif
    assert len(wif["top_slots_df"]) == 5

    strat = generate_weekly_strategy_mix(df, suite, ["LinkedIn", "Instagram"], ["Python Basics", "AI Tools"])
    assert len(strat) == 7

    engine = SocialMediaSchedulerEngine()
    cal = engine.generate_calendar(
        company="LearnHub Academy Very Long Brand Name For Boundary Verification",
        audience="Graduate Computer Science and Data Engineering Students",
        tone="Motivational",
        platforms=["X (Twitter)"],
        topics=["Interview Preparation and System Design"],
    )
    assert (cal["Char Count"] <= 280).all()
    assert cal["Meets Limit"].all()

    enriched = engine.enrich_calendar_with_predictions(cal, suite, df)
    assert "Predicted Engagement (%)" in enriched.columns
    assert "ML Optimal Slot" in enriched.columns


def test_streamlit_app_smoke():
    """Ensure standalone src/app.py renders end-to-end without uncaught exceptions."""
    at = AppTest.from_file("src/app.py", default_timeout=30)
    at.run()
    assert not at.exception


def test_csv_delimiter_detection_comma_and_semicolon():
    """Verify automatic detection of comma template CSVs and semicolon raw UCI CSVs."""
    ensure_default_datasets_exist()

    assert detect_csv_delimiter("a,b,c") == ","
    assert detect_csv_delimiter("a;b;c;d") == ";"

    # Comma-separated SocialPulse template
    tpl_bytes = UPLOAD_TEMPLATE_CSV_PATH.read_bytes()
    tpl_df, is_uci_tpl = read_uploaded_csv_bytes(tpl_bytes)
    assert is_uci_tpl is False
    assert len(tpl_df) == 3

    # Semicolon-separated raw UCI Facebook Metrics CSV
    uci_bytes = UCI_CSV_PATH.read_bytes()
    uci_df, is_uci_raw = read_uploaded_csv_bytes(uci_bytes)
    assert is_uci_raw is True
    assert len(uci_df) == 500
    assert "platform" in uci_df.columns


def test_zero_impression_handling_does_not_inflate_engagement_rate():
    """Zero-impression rows must yield NaN engagement_rate (never 100%) and emit a warning."""
    tpl = build_upload_template_df()
    tpl.loc[0, "impressions"] = 0

    df, report = load_and_validate_dataset(tpl, "ZeroImpTest")
    zero_row = df[df["impressions"] == 0].iloc[0]

    assert pd.isna(zero_row["engagement_rate"])
    assert zero_row["virality_tier"] == "Undefined"
    assert any("zero or missing 'impressions'" in w for w in report.warnings)

    # Analytics & clustering must handle NaN engagement_rate without crashing
    kpis = compute_kpis(df)
    assert kpis["total_posts"] == 3
    assert kpis["mean_engagement_rate"] < 20.0  # Not inflated by 100%

    smoothed, _, _ = compute_day_hour_heatmap(df)
    assert smoothed.shape == (7, 24)


def test_uci_weekday_consistency_matches_2014_calendar(uci_dataset):
    """Verify UCI weekday mapping (1=Sunday..7=Saturday) matches reconstructed 2014 dates."""
    df, report = uci_dataset
    assert UCI_WEEKDAY_MAP[1] == "Sunday"
    assert UCI_WEEKDAY_MAP[4] == "Wednesday"
    assert UCI_WEEKDAY_MAP[7] == "Saturday"

    derived_names = df["published_at"].dt.day_name()
    assert (derived_names == df["day_of_week"]).all()
    assert any("1=Sunday through 7=Saturday" in w for w in report.warnings)


def test_small_csv_upload_analytics_only_fallback(monkeypatch):
    """Uploading/loading fewer than 40 rows must never crash and should disable ML gracefully."""
    import streamlit as st
    import src.analytics.data_pipeline as dp

    ensure_default_datasets_exist()
    st.cache_data.clear()
    st.cache_resource.clear()

    # Point built-in prototype path temporarily to the 3-row template to exercise full app flow
    monkeypatch.setattr(dp, "LEARNHUB_SIMULATED_CSV_PATH", UPLOAD_TEMPLATE_CSV_PATH)
    import src.app as app_mod
    monkeypatch.setattr(app_mod, "LEARNHUB_SIMULATED_CSV_PATH", UPLOAD_TEMPLATE_CSV_PATH)

    try:
        at = AppTest.from_file("src/app.py", default_timeout=30)
        at.run()
        assert not at.exception
        warning_texts = " | ".join(w.value for w in at.warning)
        assert "Analytics-Only Mode" in warning_texts
        info_texts = " | ".join(i.value for i in at.info)
        assert "ML Predictor & Evaluation Disabled" in info_texts
        assert "AI Recommendations Disabled" in info_texts
    finally:
        st.cache_data.clear()
        st.cache_resource.clear()


def test_inactive_text_inputs_in_uci_mode():
    """When UCI Facebook Metrics is active, caption/hashtag simulator inputs are hidden and explained."""
    at = AppTest.from_file("src/app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # Switch dataset radio to UCI Facebook Metrics
    at.sidebar.radio[0].set_value("UCI Facebook Metrics (Real Public Dataset)").run()
    assert not at.exception

    # Caption/hashtag simulator widgets must not be active in UCI mode
    keys = [t.key for t in at.text_area] + [t.key for t in at.text_input]
    assert "sim_caption" not in keys
    assert "sim_hashtags" not in keys
    assert "rec_cap" not in keys

    info_texts = " | ".join(i.value for i in at.info)
    assert "Caption & Hashtag Inputs Unavailable" in info_texts
    assert "Caption Recommendations Unavailable" in info_texts


def test_live_caption_editing_syncs_predictions_and_payload(sim_dataset):
    """Editing captions updates char limits, ML prediction scores, and live API payload JSON."""
    df, _ = sim_dataset
    suite = train_model_suite(df, dataset_key="test_live_sync")
    engine = SocialMediaSchedulerEngine()

    cal = engine.generate_calendar(
        company="LearnHub Academy",
        audience="University Students",
        tone="Professional",
        platforms=["LinkedIn", "Instagram", "X (Twitter)"],
        topics=["Python Basics", "AI Tools", "Career Tips"],
    )
    enriched = engine.enrich_calendar_with_predictions(cal, suite, df)

    # Modify Day 2 (X/Twitter) over 280 chars and alter Day 0 caption text
    edited = {i: row["Caption"] for i, row in enriched.iterrows()}
    edited[0] = "Short note."
    edited[2] = "X" * 290

    rescored = engine.rescore_captions(enriched, edited, model_suite=suite)
    assert rescored.loc[2, "Meets Limit"] == False  # noqa: E712
    assert rescored.loc[2, "Char Count"] > 280
    assert rescored.loc[0, "Caption"] == "Short note."
    assert rescored.loc[0, "Predicted Engagement (%)"] != enriched.loc[0, "Predicted Engagement (%)"]

    # Also verify live UI synchronization via AppTest
    at = AppTest.from_file("src/app.py", default_timeout=30)
    at.run()
    gen_btn = [b for b in at.button if "Generate" in b.label][0]
    gen_btn.click().run()
    assert not at.exception

    # Edit Day 2 (X/Twitter) caption past 280 characters in UI and check live payload + error
    x_editor = [t for t in at.text_area if t.key == "edit_cap_2"][0]
    x_editor.set_value("Z" * 300).run()
    assert not at.exception
    assert any("Exceeds X (Twitter) limit" in e.value for e in at.error)
    # Verify API payload day selector updates JSON to Day 2 with meets_limit=False
    day_sel = [s for s in at.selectbox if s.key == "api_payload_day_idx"][0]
    day_sel.set_value(2).run()
    assert not at.exception
    json_blobs = " ".join(j.value for j in at.json)
    assert '"meets_limit": false' in json_blobs.lower()
    assert '"simulation_mode": true' in json_blobs.lower()


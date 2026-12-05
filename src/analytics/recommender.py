"""Best Posting Time Optimizer & AI-Based Marketing Recommendation Engine.

Combines trained ML model predictions with Empirical-Bayes historical benchmarks
to rank optimal posting windows and simulate controllable "What-If" content levers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.analytics.data_pipeline import DAY_NAMES, compute_text_features
from src.analytics.eda import compute_day_hour_heatmap
from src.analytics.models import ModelSuite, predict_posts_batch


def format_hour_12h(hour: int) -> str:
    """Format 24-hour integer (0..23) into readable 12-hour clock label."""
    hour = int(hour) % 24
    suffix = "AM" if hour < 12 else "PM"
    display = 12 if hour % 12 == 0 else hour % 12
    return f"{display:02d}:00 {suffix}"


def recommend_best_posting_times(
    post_template: Dict[str, Any],
    model_suite: ModelSuite,
    historical_df: pd.DataFrame,
    top_k: int = 5,
    restrict_active_hours: bool = True,
) -> pd.DataFrame:
    """Score candidate (day_of_week, post_hour) slots via ML + historical benchmarks.

    Evaluates all 7x24=168 slots (or 06:00-23:00 when restrict_active_hours=True) in a
    single vectorized prediction batch and joins historical Empirical-Bayes averages.
    """
    platform = str(post_template.get("platform", "LinkedIn"))
    hours = list(range(6, 24)) if restrict_active_hours else list(range(24))

    candidates: List[Dict[str, Any]] = []
    for day in DAY_NAMES:
        for hr in hours:
            cand = dict(post_template)
            cand["day_of_week"] = day
            cand["post_hour"] = hr
            candidates.append(cand)

    preds = predict_posts_batch(candidates, model_suite)
    smoothed_mat, _, count_mat = compute_day_hour_heatmap(historical_df, platform=platform)

    plat_sub = historical_df[historical_df["platform"] == platform]
    baseline_rate = (
        float(plat_sub["engagement_rate"].mean())
        if not plat_sub.empty
        else float(historical_df["engagement_rate"].mean())
    )

    rows: List[Dict[str, Any]] = []
    for cand, pred in zip(candidates, preds):
        day = cand["day_of_week"]
        hr = int(cand["post_hour"])
        hist_smoothed = float(smoothed_mat.loc[day, hr]) if (day in smoothed_mat.index and hr in smoothed_mat.columns) else baseline_rate
        hist_count = int(count_mat.loc[day, hr]) if (day in count_mat.index and hr in count_mat.columns) else 0
        pred_rate = float(pred["predicted_engagement_rate"])

        # Blend ML prediction (75%) with historical smoothed slot evidence (25%) for stability
        composite_score = round(0.75 * pred_rate + 0.25 * hist_smoothed, 3)
        uplift_pct = ((pred_rate - baseline_rate) / max(baseline_rate, 0.01)) * 100.0

        rows.append(
            {
                "Day": day,
                "Hour": hr,
                "Time Slot": format_hour_12h(hr),
                "Predicted Engagement (%)": round(pred_rate, 2),
                "Historical Smoothed (%)": round(hist_smoothed, 2),
                "Historical Samples": hist_count,
                "Composite Score": composite_score,
                "Est. Uplift vs Platform Avg (%)": round(uplift_pct, 1),
                "Predicted Tier": pred["predicted_tier"],
            }
        )

    ranked = (
        pd.DataFrame(rows)
        .sort_values(["Composite Score", "Predicted Engagement (%)"], ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    return ranked


def run_what_if_recommendations(
    post_template: Dict[str, Any],
    model_suite: ModelSuite,
    historical_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Simulate controllable 'What-If' optimizations around a draft post.

    Tests alternative formats, tones, posting times, and text enhancements using the
    trained ML model and returns quantified delta estimates.
    """
    baseline_pred = predict_posts_batch([post_template], model_suite)[0]
    base_rate = float(baseline_pred["predicted_engagement_rate"])

    suggestions: List[Dict[str, Any]] = []

    # 1. Test alternative content formats observed in the active dataset
    known_formats = model_suite.known_categories.get("content_type", [])
    current_format = str(post_template.get("content_type", ""))
    alt_formats = [f for f in known_formats if f != current_format]
    if alt_formats:
        cands = [{**post_template, "content_type": f} for f in alt_formats]
        preds = predict_posts_batch(cands, model_suite)
        best_idx = int(np.argmax([p["predicted_engagement_rate"] for p in preds]))
        best_rate = float(preds[best_idx]["predicted_engagement_rate"])
        delta = round(best_rate - base_rate, 2)
        if delta > 0.05:
            suggestions.append(
                {
                    "Lever": "Content Format",
                    "Current": current_format or "Not Set",
                    "Recommended": alt_formats[best_idx],
                    "Predicted Rate (%)": round(best_rate, 2),
                    "Delta (%)": delta,
                    "Rationale": f"Model estimates switching format to {alt_formats[best_idx]} raises engagement by +{delta:.2f} pts.",
                }
            )

    # 2. Test alternative tones observed in the active dataset
    known_tones = model_suite.known_categories.get("tone", [])
    current_tone = str(post_template.get("tone", ""))
    alt_tones = [t for t in known_tones if t != current_tone]
    if alt_tones:
        cands = [{**post_template, "tone": t} for t in alt_tones]
        preds = predict_posts_batch(cands, model_suite)
        best_idx = int(np.argmax([p["predicted_engagement_rate"] for p in preds]))
        best_rate = float(preds[best_idx]["predicted_engagement_rate"])
        delta = round(best_rate - base_rate, 2)
        if delta > 0.05:
            suggestions.append(
                {
                    "Lever": "Tone of Voice",
                    "Current": current_tone or "Not Set",
                    "Recommended": alt_tones[best_idx],
                    "Predicted Rate (%)": round(best_rate, 2),
                    "Delta (%)": delta,
                    "Rationale": f"Using a {alt_tones[best_idx]} tone yields an estimated +{delta:.2f} pts lift for this platform/topic.",
                }
            )

    # 3. Test optimal posting time slot
    top_slots = recommend_best_posting_times(post_template, model_suite, historical_df, top_k=1)
    if not top_slots.empty:
        best_slot = top_slots.iloc[0]
        cur_day = str(post_template.get("day_of_week", "Monday"))
        cur_hr = int(post_template.get("post_hour", 12))
        slot_rate = float(best_slot["Predicted Engagement (%)"])
        delta = round(slot_rate - base_rate, 2)
        if delta > 0.05 and (best_slot["Day"] != cur_day or int(best_slot["Hour"]) != cur_hr):
            suggestions.append(
                {
                    "Lever": "Posting Window",
                    "Current": f"{cur_day} {format_hour_12h(cur_hr)}",
                    "Recommended": f"{best_slot['Day']} {best_slot['Time Slot']}",
                    "Predicted Rate (%)": round(slot_rate, 2),
                    "Delta (%)": delta,
                    "Rationale": f"Scheduling during {best_slot['Day']} {best_slot['Time Slot']} improves estimated engagement by +{delta:.2f} pts.",
                }
            )

    # 4. Text / Caption structure check (when dataset supports text features)
    if model_suite.has_text_features:
        cap = str(post_template.get("caption_text", ""))
        tags = str(post_template.get("hashtags", ""))
        stats = compute_text_features(cap, tags)

        if stats["has_question"] == 0 or stats["has_cta"] == 0:
            enhanced_cap = cap.strip()
            if stats["has_question"] == 0:
                enhanced_cap += f"\n\nWhat is your biggest question about {post_template.get('topic', 'this topic')}?"
            if stats["has_cta"] == 0:
                enhanced_cap += "\n\nJoin our live interactive session today!"
            enh_pred = predict_posts_batch([{**post_template, "caption_text": enhanced_cap}], model_suite)[0]
            enh_rate = float(enh_pred["predicted_engagement_rate"])
            delta = round(enh_rate - base_rate, 2)
            if delta > 0.02:
                suggestions.append(
                    {
                        "Lever": "Caption CTA & Question",
                        "Current": "Missing Question or CTA",
                        "Recommended": "Add interactive question + clear CTA",
                        "Predicted Rate (%)": round(enh_rate, 2),
                        "Delta (%)": delta,
                        "Rationale": f"Adding an engagement question and CTA increases estimated rate by +{delta:.2f} pts.",
                    }
                )

    suggestions_df = pd.DataFrame(suggestions)
    if not suggestions_df.empty:
        suggestions_df = suggestions_df.sort_values("Delta (%)", ascending=False).reset_index(drop=True)

    return {
        "baseline": baseline_pred,
        "suggestions_df": suggestions_df,
        "top_slots_df": recommend_best_posting_times(post_template, model_suite, historical_df, top_k=5),
    }


def generate_weekly_strategy_mix(
    historical_df: pd.DataFrame,
    model_suite: ModelSuite,
    platforms: List[str],
    topics: List[str],
    audience: str = "University Students",
) -> pd.DataFrame:
    """Recommend the highest-potential format, tone, and time slot for each topic-platform pair."""
    known_formats = model_suite.known_categories.get("content_type", ["Carousel"])
    known_tones = model_suite.known_categories.get("tone", ["Professional"])

    rows: List[Dict[str, Any]] = []
    for idx in range(7):
        day = DAY_NAMES[idx]
        platform = platforms[idx % len(platforms)] if platforms else "LinkedIn"
        topic = topics[idx % len(topics)] if topics else "Python Basics"

        # Evaluate format x tone combinations for this day & platform
        combos: List[Dict[str, Any]] = []
        for fmt in known_formats:
            for tn in known_tones:
                combos.append(
                    {
                        "day_of_week": day,
                        "post_hour": 12,
                        "platform": platform,
                        "topic": topic,
                        "content_type": fmt,
                        "tone": tn,
                        "target_audience": audience,
                        "caption_text": f"{topic} guide for {audience}. Join our live interactive session today! What would you learn first?",
                        "hashtags": "#OnlineLearning #EdTech #SkillUp",
                    }
                )

        preds = predict_posts_batch(combos, model_suite)
        best_i = int(np.argmax([p["predicted_engagement_rate"] for p in preds]))
        best_combo = combos[best_i]

        # Now find best hour on this day for the winning combo
        hour_cands = [{**best_combo, "post_hour": hr} for hr in range(7, 23)]
        hour_preds = predict_posts_batch(hour_cands, model_suite)
        best_hr_i = int(np.argmax([p["predicted_engagement_rate"] for p in hour_preds]))
        best_hour = int(hour_cands[best_hr_i]["post_hour"])
        best_pred = hour_preds[best_hr_i]

        rows.append(
            {
                "Day": day,
                "Platform": platform,
                "Topic": topic,
                "Recommended Format": best_combo["content_type"],
                "Recommended Tone": best_combo["tone"],
                "Best Time": format_hour_12h(best_hour),
                "Best Hour": best_hour,
                "Est. Engagement (%)": best_pred["predicted_engagement_rate"],
                "Est. Tier": best_pred["predicted_tier"],
            }
        )

    return pd.DataFrame(rows)

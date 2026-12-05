"""Exploratory Data Analysis, Content Performance Analytics, and KMeans Post Archetypes."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.analytics.data_pipeline import DAY_NAMES


def compute_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute top-level descriptive KPIs across the loaded social dataset."""
    valid = df.dropna(subset=["engagement_rate"]) if "engagement_rate" in df.columns else df
    if df.empty or valid.empty:
        return {
            "total_posts": int(len(df)),
            "total_impressions": int(df["impressions"].sum()) if "impressions" in df.columns and not df.empty else 0,
            "total_interactions": int(df["total_interactions"].sum()) if "total_interactions" in df.columns and not df.empty else 0,
            "mean_engagement_rate": 0.0,
            "median_engagement_rate": 0.0,
            "top_platform": "N/A",
            "top_topic": "N/A",
            "top_content_type": "N/A",
            "high_tier_rate": 0.0,
        }

    plat_means = valid.groupby("platform")["engagement_rate"].mean().dropna()
    top_platform = plat_means.idxmax() if not plat_means.empty else "N/A"

    topic_means = valid.groupby("topic")["engagement_rate"].mean().dropna()
    top_topic = topic_means.idxmax() if not topic_means.empty else "N/A"

    fmt_means = valid.groupby("content_type")["engagement_rate"].mean().dropna()
    top_format = fmt_means.idxmax() if not fmt_means.empty else "N/A"

    high_pct = float((valid["virality_tier"] == "High").mean() * 100.0) if "virality_tier" in valid.columns else 0.0

    return {
        "total_posts": int(len(df)),
        "total_impressions": int(df["impressions"].sum()),
        "total_interactions": int(df["total_interactions"].sum()),
        "mean_engagement_rate": round(float(valid["engagement_rate"].mean()), 2),
        "median_engagement_rate": round(float(valid["engagement_rate"].median()), 2),
        "top_platform": str(top_platform),
        "top_topic": str(top_topic),
        "top_content_type": str(top_format),
        "high_tier_rate": round(high_pct, 1),
    }


def summarize_by_dimension(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate engagement metrics by a categorical dimension (platform, topic, content_type, tone)."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, as_index=False)
        .agg(
            posts=("post_id", "count"),
            avg_engagement_rate=("engagement_rate", "mean"),
            median_engagement_rate=("engagement_rate", "median"),
            avg_impressions=("impressions", "mean"),
            avg_likes=("likes", "mean"),
            avg_comments=("comments", "mean"),
            avg_shares=("shares", "mean"),
            avg_saves=("saves", "mean"),
        )
        .sort_values("avg_engagement_rate", ascending=False)
        .reset_index(drop=True)
    )

    for col in ["avg_engagement_rate", "median_engagement_rate"]:
        grouped[col] = grouped[col].round(2)
    for col in ["avg_impressions", "avg_likes", "avg_comments", "avg_shares", "avg_saves"]:
        grouped[col] = grouped[col].round(1)
    return grouped


def compute_engagement_trends(df: pd.DataFrame, freq: str = "ME") -> pd.DataFrame:
    """Compute time-series trends in post volume, impressions, and average engagement rate."""
    if df.empty:
        return pd.DataFrame()

    temp = df.copy()
    temp["published_at"] = pd.to_datetime(temp["published_at"])
    # Support both pandas >=2.2 ("ME") and older aliases gracefully
    try:
        period_col = temp["published_at"].dt.to_period("M" if freq.startswith("M") else "W")
    except Exception:
        period_col = temp["published_at"].dt.to_period("M")
    temp["period"] = period_col.dt.to_timestamp()

    trend = (
        temp.groupby(["period", "platform"], as_index=False)
        .agg(
            posts=("post_id", "count"),
            avg_engagement_rate=("engagement_rate", "mean"),
            total_impressions=("impressions", "sum"),
            total_interactions=("total_interactions", "sum"),
        )
        .sort_values("period")
        .reset_index(drop=True)
    )
    trend["avg_engagement_rate"] = trend["avg_engagement_rate"].round(2)
    return trend


def compute_day_hour_heatmap(
    df: pd.DataFrame,
    platform: Optional[str] = None,
    smoothing_prior: float = 5.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build Day-of-Week x Hour-of-Day engagement matrices.

    Uses Empirical Bayes smoothing:
        smoothed = (n * slot_mean + m * global_mean) / (n + m)
    so slots with very few posts shrink toward the global mean instead of creating noisy spikes.

    Returns:
        (smoothed_matrix, raw_mean_matrix, count_matrix)
    """
    subset = df[df["platform"] == platform].copy() if (platform and platform != "All") else df.copy()
    subset = subset.dropna(subset=["engagement_rate"])
    hours = list(range(24))

    if subset.empty:
        empty = pd.DataFrame(0.0, index=DAY_NAMES, columns=hours)
        return empty, empty.copy(), empty.astype(int)

    global_mean = float(subset["engagement_rate"].mean())

    raw_mean = (
        subset.pivot_table(
            index="day_of_week",
            columns="post_hour",
            values="engagement_rate",
            aggfunc="mean",
        )
        .reindex(index=DAY_NAMES, columns=hours)
    )

    counts = (
        subset.pivot_table(
            index="day_of_week",
            columns="post_hour",
            values="engagement_rate",
            aggfunc="count",
        )
        .reindex(index=DAY_NAMES, columns=hours)
        .fillna(0)
        .astype(int)
    )

    filled_raw = raw_mean.fillna(global_mean)
    smoothed = ((counts * filled_raw) + (smoothing_prior * global_mean)) / (counts + smoothing_prior)

    return smoothed.round(3), raw_mean.round(3), counts


def analyze_content_signals(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Analyze how caption length, hashtag counts, CTAs, and questions correlate with engagement."""
    results: Dict[str, pd.DataFrame] = {}
    if df.empty:
        return results

    has_text = bool((df["caption_length"] > 0).any())
    if has_text:
        len_bins = [-1, 120, 300, 600, 10000]
        len_labels = ["Short (<=120)", "Medium (121-300)", "Long (301-600)", "Very Long (>600)"]
        tmp = df.copy()
        tmp["length_bucket"] = pd.cut(tmp["caption_length"], bins=len_bins, labels=len_labels)
        results["length_buckets"] = (
            tmp.groupby("length_bucket", observed=False, as_index=False)
            .agg(posts=("post_id", "count"), avg_engagement_rate=("engagement_rate", "mean"))
        )
        results["length_buckets"]["avg_engagement_rate"] = results["length_buckets"]["avg_engagement_rate"].round(2)

        tag_bins = [-1, 0, 2, 4, 50]
        tag_labels = ["0 tags", "1-2 tags", "3-4 tags", "5+ tags"]
        tmp["hashtag_bucket"] = pd.cut(tmp["hashtag_count"], bins=tag_bins, labels=tag_labels)
        results["hashtag_buckets"] = (
            tmp.groupby("hashtag_bucket", observed=False, as_index=False)
            .agg(posts=("post_id", "count"), avg_engagement_rate=("engagement_rate", "mean"))
        )
        results["hashtag_buckets"]["avg_engagement_rate"] = results["hashtag_buckets"]["avg_engagement_rate"].round(2)

        signal_rows = []
        for flag_col, label in [("has_cta", "Includes Call-To-Action"), ("has_question", "Includes Question Prompt")]:
            for val, status in [(1, "Yes"), (0, "No")]:
                sub = df[df[flag_col] == val]
                if not sub.empty:
                    signal_rows.append(
                        {
                            "Signal": label,
                            "Present": status,
                            "Posts": int(len(sub)),
                            "Avg Engagement Rate (%)": round(float(sub["engagement_rate"].mean()), 2),
                        }
                    )
        results["text_signals"] = pd.DataFrame(signal_rows)

    # Organic vs Sponsored summary (works for both UCI and LearnHub datasets)
    if "is_sponsored" in df.columns:
        sp = df.copy()
        sp["Distribution"] = np.where(sp["is_sponsored"] == 1, "Sponsored / Paid", "Organic")
        results["sponsored_comparison"] = (
            sp.groupby("Distribution", as_index=False)
            .agg(
                posts=("post_id", "count"),
                avg_impressions=("impressions", "mean"),
                avg_engagement_rate=("engagement_rate", "mean"),
            )
        )
        results["sponsored_comparison"]["avg_impressions"] = results["sponsored_comparison"]["avg_impressions"].round(0)
        results["sponsored_comparison"]["avg_engagement_rate"] = results["sponsored_comparison"]["avg_engagement_rate"].round(2)

    return results


def cluster_post_archetypes(
    df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster posts using KMeans on engagement rate and interaction composition.

    Returns:
        (clustered_df_with_labels, cluster_summary_df)
    """
    work = df.dropna(subset=["engagement_rate"]).copy()
    if len(work) < max(n_clusters * 3, 12):
        out = df.copy()
        out["archetype"] = "Insufficient Rows"
        return out, pd.DataFrame()
    denom = work["total_interactions"].clip(lower=1)
    work["like_ratio"] = work["likes"] / denom
    work["comment_ratio"] = work["comments"] / denom
    work["share_ratio"] = work["shares"] / denom
    work["save_ratio"] = work["saves"] / denom

    cluster_features = ["engagement_rate", "like_ratio", "comment_ratio", "share_ratio", "save_ratio"]
    X_cluster = work[cluster_features].fillna(0.0).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    k = min(n_clusters, len(work))
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    raw_labels = km.fit_predict(X_scaled)
    work["_cluster_id"] = raw_labels

    # Assign descriptive, deterministic archetype names from cluster centroids
    centroids = work.groupby("_cluster_id")[cluster_features].mean()
    global_eng_med = float(work["engagement_rate"].median())

    used_names: set[str] = set()
    id_to_name: Dict[int, str] = {}
    # Order clusters from highest engagement_rate to lowest for consistent naming
    for cid in centroids.sort_values("engagement_rate", ascending=False).index:
        row = centroids.loc[cid]
        if row["engagement_rate"] >= global_eng_med * 1.25 and "High-Impact Viral" not in used_names:
            name = "High-Impact Viral"
        elif row["save_ratio"] == centroids["save_ratio"].max() and row["save_ratio"] > 0.08 and "Save-Worthy Educational" not in used_names:
            name = "Save-Worthy Educational"
        elif row["comment_ratio"] == centroids["comment_ratio"].max() and "Conversation Spark" not in used_names:
            name = "Conversation Spark"
        elif row["share_ratio"] == centroids["share_ratio"].max() and "Share-Driven Reach" not in used_names:
            name = "Share-Driven Reach"
        elif "Baseline Steady" not in used_names:
            name = "Baseline Steady"
        else:
            name = f"Segment {len(used_names) + 1}"
        used_names.add(name)
        id_to_name[int(cid)] = name

    work["archetype"] = work["_cluster_id"].map(id_to_name)

    summary = (
        work.groupby("archetype", as_index=False)
        .agg(
            posts=("post_id", "count"),
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_impressions=("impressions", "mean"),
            like_share_pct=("like_ratio", lambda s: s.mean() * 100.0),
            comment_share_pct=("comment_ratio", lambda s: s.mean() * 100.0),
            share_share_pct=("share_ratio", lambda s: s.mean() * 100.0),
            save_share_pct=("save_ratio", lambda s: s.mean() * 100.0),
        )
        .sort_values("avg_engagement_rate", ascending=False)
        .reset_index(drop=True)
    )

    for col in ["avg_engagement_rate", "like_share_pct", "comment_share_pct", "share_share_pct", "save_share_pct"]:
        summary[col] = summary[col].round(2)
    summary["avg_impressions"] = summary["avg_impressions"].round(0)

    work = work.drop(columns=["_cluster_id"])
    return work, summary

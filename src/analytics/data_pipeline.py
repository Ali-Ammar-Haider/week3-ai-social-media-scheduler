"""Data ingestion, validation, normalization, and leakage-safe feature engineering.

Supports:
1. Real Public Dataset: UCI Facebook Metrics (Moro et al., 2016)
2. Simulated Prototype Dataset: LearnHub Academy multi-platform EdTech dataset
   (explicitly tagged with is_simulated=True and data_origin="SIMULATED_PROTOTYPE")
3. User-uploaded CSV datasets following the documented SocialPulse schema
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.social_media_scheduler.engine import SocialMediaSchedulerEngine

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
UCI_CSV_PATH = DATA_DIR / "uci_facebook_metrics.csv"
LEARNHUB_SIMULATED_CSV_PATH = DATA_DIR / "learnhub_simulated_social_analytics.csv"
UPLOAD_TEMPLATE_CSV_PATH = DATA_DIR / "socialpulse_upload_template.csv"

DAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
DAY_TO_INDEX = {name: idx for idx, name in enumerate(DAY_NAMES)}

# Explicitly separate pre-publish features from post-publish outcome metrics to prevent data leakage.
POST_PUBLISH_OUTCOME_COLUMNS = [
    "impressions",
    "reach",
    "likes",
    "comments",
    "shares",
    "saves",
    "clicks",
    "engagement_rate",
    "total_interactions",
    "virality_tier",
]

PRE_PUBLISH_CATEGORICAL_COLUMNS = [
    "platform",
    "topic",
    "content_type",
    "tone",
    "target_audience",
    "day_of_week",
]

PRE_PUBLISH_NUMERIC_COLUMNS = [
    "post_hour",
    "day_of_week_num",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_sponsored",
    "follower_count_at_post",
    "log_follower_count",
    "caption_length",
    "word_count",
    "hashtag_count",
    "emoji_count",
    "exclamation_count",
    "question_count",
    "has_question",
    "has_cta",
    "avg_word_length",
    "sentiment_lexicon_score",
]

REQUIRED_USER_CSV_COLUMNS = [
    "post_id",
    "published_at",
    "platform",
    "topic",
    "content_type",
    "tone",
    "target_audience",
    "caption_text",
    "hashtags",
    "follower_count_at_post",
    "impressions",
    "likes",
    "comments",
    "shares",
]

OPTIONAL_USER_CSV_COLUMNS = [
    "saves",
    "reach",
    "clicks",
    "is_sponsored",
    "data_origin",
    "is_simulated",
]

REQUIRED_COLUMN_DOCS: List[Dict[str, str]] = [
    {"Column": "post_id", "Type": "string", "Required": "Yes", "Description": "Unique identifier for each post."},
    {"Column": "published_at", "Type": "datetime", "Required": "Yes", "Description": "Publish timestamp (YYYY-MM-DD HH:MM:SS) for chronological evaluation."},
    {"Column": "platform", "Type": "string", "Required": "Yes", "Description": "Social network (LinkedIn, Instagram, Facebook, X (Twitter))."},
    {"Column": "topic", "Type": "string", "Required": "Yes", "Description": "Subject/category of the post (e.g., Python Basics, AI Tools)."},
    {"Column": "content_type", "Type": "string", "Required": "Yes", "Description": "Media format (Carousel, Video/Reel, Single Image, Infographic, Text Post)."},
    {"Column": "tone", "Type": "string", "Required": "Yes", "Description": "Messaging style (Professional, Friendly, Motivational, Promotional)."},
    {"Column": "target_audience", "Type": "string", "Required": "Yes", "Description": "Intended audience segment (e.g., University Students)."},
    {"Column": "caption_text", "Type": "text", "Required": "Yes", "Description": "Full caption text used for NLP and length feature extraction."},
    {"Column": "hashtags", "Type": "string", "Required": "Yes", "Description": "Space-separated hashtags attached to the post."},
    {"Column": "follower_count_at_post", "Type": "int", "Required": "Yes", "Description": "Account followers at publish time (normalizes reach scale)."},
    {"Column": "impressions", "Type": "int", "Required": "Yes", "Description": "Post-publish total views (target denominator; excluded from X)."},
    {"Column": "likes", "Type": "int", "Required": "Yes", "Description": "Post-publish likes/reactions (outcome only; excluded from X)."},
    {"Column": "comments", "Type": "int", "Required": "Yes", "Description": "Post-publish comments (outcome only; excluded from X)."},
    {"Column": "shares", "Type": "int", "Required": "Yes", "Description": "Post-publish shares/reposts (outcome only; excluded from X)."},
    {"Column": "saves", "Type": "int", "Required": "Optional", "Description": "Post-publish bookmarks/saves (defaults to 0 if omitted)."},
    {"Column": "reach", "Type": "int", "Required": "Optional", "Description": "Unique viewers reached (defaults to impressions if omitted)."},
    {"Column": "clicks", "Type": "int", "Required": "Optional", "Description": "Link/profile clicks (defaults to 0 if omitted)."},
    {"Column": "is_sponsored", "Type": "int (0/1)", "Required": "Optional", "Description": "1 for paid/boosted posts, 0 for organic (defaults to 0)."},
]

_POSITIVE_LEXICON = {
    "free", "unlock", "master", "learn", "career", "success", "guide", "tips",
    "save", "boost", "pro", "expert", "certified", "growth", "future", "smart",
    "win", "opportunity", "skills", "hands-on", "interactive", "dream", "easy",
    "powerful", "top", "best", "accelerate", "confident", "ready", "build",
}

_CTA_PATTERNS = re.compile(
    r"\b(join|click|register|book|start|visit|save this|comment|share|sign up|apply|download|learn more|link in bio)\b",
    flags=re.IGNORECASE,
)

_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U00002600-\U000027BF"
    "\U0001FA70-\U0001FAFF"
    "]",
    flags=re.UNICODE,
)


@dataclass
class DatasetReport:
    """Metadata and validation summary for an ingested social analytics dataset."""

    dataset_name: str
    data_origin: str
    is_simulated: bool
    row_count: int
    date_min: str
    date_max: str
    platforms: List[str]
    has_text_features: bool
    warnings: List[str] = field(default_factory=list)
    missing_values_imputed: int = 0


def compute_text_features(caption: str, hashtags: str = "") -> Dict[str, float]:
    """Extract deterministic, leakage-free text statistics from caption and hashtags."""
    cap = "" if pd.isna(caption) else str(caption)
    tags_str = "" if pd.isna(hashtags) else str(hashtags)

    words = re.findall(r"\b\w+\b", cap)
    word_count = len(words)
    avg_word_len = float(np.mean([len(w) for w in words])) if words else 0.0

    tag_tokens = [t for t in tags_str.split() if t.startswith("#")]
    if not tag_tokens and cap:
        tag_tokens = re.findall(r"#\w+", cap)

    emoji_count = len(_EMOJI_PATTERN.findall(cap))
    exclamation_count = cap.count("!")
    question_count = cap.count("?")
    has_question = 1 if question_count > 0 else 0
    has_cta = 1 if _CTA_PATTERNS.search(cap) else 0

    lower_words = {w.lower() for w in words}
    pos_hits = len(lower_words & _POSITIVE_LEXICON)
    sentiment_score = round(pos_hits / max(word_count, 1), 4)

    return {
        "caption_length": len(cap),
        "word_count": word_count,
        "hashtag_count": len(tag_tokens),
        "emoji_count": emoji_count,
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "has_question": has_question,
        "has_cta": has_cta,
        "avg_word_length": round(avg_word_len, 3),
        "sentiment_lexicon_score": sentiment_score,
    }


def engineer_pre_publish_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly pre-publish engineered columns without touching post-publish targets."""
    out = df.copy()

    out["published_at"] = pd.to_datetime(out["published_at"], errors="coerce")
    if "day_of_week" not in out.columns or out["day_of_week"].isna().any():
        out["day_of_week"] = out["published_at"].dt.day_name().fillna("Monday")

    if "post_hour" not in out.columns or out["post_hour"].isna().any():
        out["post_hour"] = out["published_at"].dt.hour.fillna(12).astype(int)
    else:
        out["post_hour"] = pd.to_numeric(out["post_hour"], errors="coerce").fillna(12).astype(int).clip(0, 23)

    out["day_of_week_num"] = out["day_of_week"].map(DAY_TO_INDEX).fillna(0).astype(int)
    out["is_weekend"] = (out["day_of_week_num"] >= 5).astype(int)

    # Cyclical encodings preserve midnight/weekend adjacency
    out["hour_sin"] = np.sin(2.0 * np.pi * out["post_hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["post_hour"] / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week_num"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week_num"] / 7.0)

    out["is_sponsored"] = pd.to_numeric(out.get("is_sponsored", 0), errors="coerce").fillna(0).astype(int)
    out["follower_count_at_post"] = (
        pd.to_numeric(out.get("follower_count_at_post", 10000), errors="coerce").fillna(10000).clip(lower=1)
    )
    out["log_follower_count"] = np.log1p(out["follower_count_at_post"])

    captions = out["caption_text"].fillna("") if "caption_text" in out.columns else pd.Series([""] * len(out), index=out.index)
    hashtags = out["hashtags"].fillna("") if "hashtags" in out.columns else pd.Series([""] * len(out), index=out.index)

    text_records = [compute_text_features(c, h) for c, h in zip(captions, hashtags)]
    text_df = pd.DataFrame(text_records, index=out.index)
    for col in text_df.columns:
        out[col] = text_df[col]

    for cat_col in PRE_PUBLISH_CATEGORICAL_COLUMNS:
        if cat_col not in out.columns:
            out[cat_col] = "Unknown"
        out[cat_col] = out[cat_col].fillna("Unknown").astype(str).str.strip()

    return out


def assign_virality_tiers(
    df: pd.DataFrame,
    low_q: Optional[float] = None,
    high_q: Optional[float] = None,
) -> Tuple[pd.Series, float, float]:
    """Assign Low/Medium/High performance tiers from engagement_rate quantiles.

    Rows with undefined (NaN) engagement_rate receive 'Undefined' instead of
    fabricated tier labels. When low_q and high_q are provided (e.g., computed on
    the training fold), no test-set distribution information leaks into thresholds.
    """
    rates = pd.to_numeric(df["engagement_rate"], errors="coerce")
    valid_rates = rates.dropna()

    if low_q is None or high_q is None:
        if valid_rates.empty:
            low_q, high_q = 0.0, 1e-4
        else:
            low_q = float(valid_rates.quantile(0.33))
            high_q = float(valid_rates.quantile(0.67))
            if high_q <= low_q:
                high_q = low_q + 1e-4

    tiers = pd.Series("Undefined", index=df.index, dtype="object")
    valid_mask = rates.notna()
    tiers.loc[valid_mask] = "Medium"
    tiers.loc[valid_mask & (rates <= low_q)] = "Low"
    tiers.loc[valid_mask & (rates >= high_q)] = "High"
    return tiers, low_q, high_q


UCI_WEEKDAY_MAP = {
    1: "Sunday",
    2: "Monday",
    3: "Tuesday",
    4: "Wednesday",
    5: "Thursday",
    6: "Friday",
    7: "Saturday",
}


def normalize_uci_facebook_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize a raw UCI Facebook Metrics DataFrame (Moro et al., 2016) into SocialPulse schema.

    Authoritative weekday verification against the 2014 calendar:
    Row 0 (latest Dec 2014 post) has Post Weekday=4 (Dec 31, 2014 = Wednesday) and month
    transitions match 1=Sunday through 7=Saturday across 2014. Because the UCI CSV omits
    day-of-month, dates are reconstructed monotonically within each 2014 month matching
    the exact Post Weekday.
    """
    import datetime as _dt

    df_raw = raw.copy()
    n = len(df_raw)

    df_raw["Paid"] = pd.to_numeric(df_raw["Paid"], errors="coerce").fillna(0).astype(int)
    df_raw["like"] = pd.to_numeric(df_raw["like"], errors="coerce").fillna(df_raw["like"].median()).astype(int)
    df_raw["share"] = pd.to_numeric(df_raw["share"], errors="coerce").fillna(df_raw["share"].median()).astype(int)
    df_raw["comment"] = pd.to_numeric(df_raw["comment"], errors="coerce").fillna(0).astype(int)

    # Walk in chronological order (UCI CSV is stored reverse-chronologically)
    rev = df_raw.iloc[::-1].reset_index(drop=True)
    months = pd.to_numeric(rev["Post Month"], errors="coerce").fillna(1).astype(int).clip(1, 12)
    weekdays_raw = pd.to_numeric(rev["Post Weekday"], errors="coerce").fillna(1).astype(int).clip(1, 7)
    hours = pd.to_numeric(rev["Post Hour"], errors="coerce").fillna(12).astype(int).clip(0, 23)

    day_names: List[str] = []
    timestamps_list: List[pd.Timestamp] = []
    cur_date = _dt.date(2014, 1, 1)

    for m, w_code, h in zip(months, weekdays_raw, hours):
        w_name = UCI_WEEKDAY_MAP[int(w_code)]
        day_names.append(w_name)

        if cur_date.month < int(m):
            cur_date = _dt.date(2014, int(m), 1)

        cand = cur_date
        while cand.month == int(m) and cand.strftime("%A") != w_name:
            cand += _dt.timedelta(days=1)

        if cand.month != int(m):
            # Fallback within the same month if sequence wraps past month end
            last_d = _dt.date(2014, int(m), 28)
            while (last_d + _dt.timedelta(days=1)).month == int(m):
                last_d += _dt.timedelta(days=1)
            while last_d.strftime("%A") != w_name:
                last_d -= _dt.timedelta(days=1)
            cand = last_d
        else:
            cur_date = cand

        timestamps_list.append(pd.Timestamp(_dt.datetime(cand.year, cand.month, cand.day, int(h), 0, 0)))

    category_map = {1: "Action / Promo", 2: "Product Showcase", 3: "Inspiration & Tips"}
    topics = rev["Category"].map(category_map).fillna("General Brand Post")

    impressions = pd.to_numeric(rev["Lifetime Post Total Impressions"], errors="coerce")
    reach = pd.to_numeric(rev["Lifetime Post Total Reach"], errors="coerce").fillna(impressions).clip(lower=0).astype(int)
    likes = rev["like"].astype(int)
    comments = rev["comment"].astype(int)
    shares = rev["share"].astype(int)
    clicks = pd.to_numeric(rev["Lifetime Post Consumptions"], errors="coerce").fillna(0).astype(int)

    df = pd.DataFrame(
        {
            "post_id": [f"UCI-FB-{i+1:04d}" for i in range(n)],
            "published_at": pd.to_datetime(timestamps_list),
            "day_of_week": day_names,
            "post_hour": hours.values,
            "platform": "Facebook",
            "topic": topics.values,
            "content_type": rev["Type"].fillna("Photo").astype(str).values,
            "tone": np.where(rev["Paid"].values == 1, "Promotional", "Friendly"),
            "target_audience": "Facebook Brand Followers",
            "caption_text": "",  # Not included in UCI dataset
            "hashtags": "",
            "is_sponsored": rev["Paid"].astype(int).values,
            "follower_count_at_post": pd.to_numeric(rev["Page total likes"], errors="coerce").fillna(100000).astype(int).values,
            "impressions": impressions.values,
            "reach": reach.values,
            "likes": likes.values,
            "comments": comments.values,
            "shares": shares.values,
            "saves": 0,
            "clicks": clicks.values,
            "data_origin": "REAL_PUBLIC_UCI_FACEBOOK",
            "is_simulated": False,
        }
    )

    return df.sort_values("published_at").reset_index(drop=True)


def load_uci_facebook_dataset(csv_path: Union[str, Path] = UCI_CSV_PATH) -> pd.DataFrame:
    """Load and normalize the real public UCI Facebook Metrics dataset (Moro et al., 2016)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"UCI Facebook Metrics file not found at {path}")

    raw = pd.read_csv(path, sep=";")
    return normalize_uci_facebook_dataframe(raw)


def detect_csv_delimiter(header_line: str) -> str:
    """Detect whether a CSV header line uses semicolon or comma delimiters."""
    if not header_line.strip():
        return ","
    semi_count = header_line.count(";")
    comma_count = header_line.count(",")
    if semi_count > comma_count and semi_count >= 2:
        return ";"
    return ","


def read_uploaded_csv_bytes(raw_bytes: bytes) -> Tuple[pd.DataFrame, bool]:
    """Read uploaded CSV bytes with automatic comma/semicolon and UCI-format detection.

    Returns:
        (dataframe, is_uci_format)
    """
    import io

    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("Uploaded CSV file is empty.")

    text_preview = raw_bytes[:8192].decode("utf-8", errors="replace")
    lines = [ln for ln in text_preview.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Uploaded CSV file contains no data rows.")

    sep = detect_csv_delimiter(lines[0])
    raw_df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep)

    if raw_df.empty:
        raise ValueError("Uploaded CSV contains headers but 0 data rows.")

    is_uci = "Lifetime Post Total Impressions" in raw_df.columns and "platform" not in raw_df.columns
    if is_uci:
        return normalize_uci_facebook_dataframe(raw_df), True

    return raw_df, False


def generate_learnhub_simulated_dataset(n_rows: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Generate a clearly labeled SIMULATED EdTech dataset for LearnHub Academy prototype testing.

    IMPORTANT: All rows are tagged with data_origin='SIMULATED_PROTOTYPE' and is_simulated=True.
    They are synthetic benchmark records designed to demonstrate multi-platform ML modeling
    and must never be presented as real LearnHub Academy historical metrics.
    """
    rng = np.random.default_rng(seed)
    engine = SocialMediaSchedulerEngine()

    platforms = ["LinkedIn", "Instagram", "Facebook", "X (Twitter)"]
    platform_probs = [0.30, 0.34, 0.18, 0.18]
    topics = [
        "Python Basics",
        "AI Tools",
        "Career Tips",
        "Excel Skills",
        "Scholarships",
        "Interview Preparation",
        "Data Analytics",
    ]
    content_types = ["Carousel", "Video/Reel", "Single Image", "Infographic", "Text Post"]
    tones = ["Professional", "Friendly", "Motivational", "Promotional"]
    audiences = [
        "University Students",
        "Coding Beginners",
        "Working Professionals",
        "High Schoolers",
    ]

    # Chronological dates from 2025-01-01 to 2026-06-30
    start_ts = pd.Timestamp("2025-01-01 00:00:00")
    total_hours = 546 * 24
    hour_offsets = np.sort(rng.integers(0, total_hours, size=n_rows))

    # Realistic platform-hour weights (e.g., LinkedIn 8-11 & 17, Instagram 18-21, etc.)
    platform_peak_hours = {
        "LinkedIn": (9, 2.2),
        "Instagram": (19, 2.5),
        "Facebook": (14, 2.8),
        "X (Twitter)": (13, 2.5),
    }

    records: List[Dict[str, Any]] = []
    for i in range(n_rows):
        platform = str(rng.choice(platforms, p=platform_probs))
        topic = str(rng.choice(topics))
        tone = str(rng.choice(tones))
        audience = str(rng.choice(audiences))

        # Restrict Text Post mostly to LinkedIn / X
        if platform == "Instagram":
            ctype = str(rng.choice(["Carousel", "Video/Reel", "Single Image", "Infographic"], p=[0.36, 0.34, 0.18, 0.12]))
        elif platform == "X (Twitter)":
            ctype = str(rng.choice(["Text Post", "Single Image", "Infographic", "Video/Reel"], p=[0.45, 0.25, 0.15, 0.15]))
        else:
            ctype = str(rng.choice(content_types, p=[0.28, 0.24, 0.22, 0.14, 0.12]))

        base_date = (start_ts + pd.Timedelta(hours=int(hour_offsets[i]))).normalize()
        # Sample realistic hour mixture (70% around peak/secondary windows, 30% off-peak)
        if rng.random() < 0.72:
            mu, sigma = platform_peak_hours[platform]
            post_hour = int(np.clip(np.round(rng.normal(mu, sigma)), 6, 23))
        else:
            post_hour = int(rng.integers(0, 24))

        published_at = base_date + pd.Timedelta(hours=post_hour, minutes=int(rng.integers(0, 60)))
        day_name = DAY_NAMES[published_at.dayofweek]
        is_weekend = published_at.dayofweek >= 5
        is_sponsored = int(rng.random() < 0.12)

        # Generate caption using existing engine + controlled variation so text features vary meaningfully
        caption = engine.generate_caption(
            company="LearnHub Academy",
            topic=topic,
            tone=tone,
            platform=platform,
            audience=audience,
            index=i,
        )
        if rng.random() < 0.35 and "?" not in caption:
            caption += f"\n\nWhat would you build first with {topic}?"
        if rng.random() < 0.22 and len(caption) > 120:
            # Occasional concise caption variation
            caption = caption.split("\n\n")[0] + f"\n\n{engine.ctas[i % len(engine.ctas)]}"

        hashtags = engine.generate_hashtags(topic, platform)
        if platform == "Instagram" and rng.random() < 0.30:
            hashtags += " #StudyTips #LearnDaily"

        # Follower growth trajectory over 18 months per platform
        progress = i / max(n_rows - 1, 1)
        platform_base_followers = {
            "Instagram": 14500,
            "LinkedIn": 11200,
            "Facebook": 8800,
            "X (Twitter)": 6400,
        }[platform]
        followers = int(platform_base_followers * (1.0 + 0.65 * progress) + rng.normal(0, 350))
        followers = max(followers, 1000)

        # Latent engagement rate signal (realistic multi-factor effects + irreducible noise)
        base_rate = {
            "Instagram": 4.2,
            "LinkedIn": 3.8,
            "Facebook": 2.4,
            "X (Twitter)": 2.1,
        }[platform]

        format_lift = {
            "Carousel": 1.35,
            "Video/Reel": 1.45,
            "Infographic": 1.15,
            "Single Image": 0.65,
            "Text Post": 0.35,
        }[ctype]

        topic_lift = {
            "AI Tools": 1.15,
            "Scholarships": 1.05,
            "Python Basics": 0.85,
            "Interview Preparation": 0.80,
            "Data Analytics": 0.70,
            "Career Tips": 0.55,
            "Excel Skills": 0.45,
        }[topic]

        # Platform x time synergy
        time_lift = 0.0
        if platform == "LinkedIn" and not is_weekend and 8 <= post_hour <= 11:
            time_lift = 1.25
        elif platform == "LinkedIn" and is_weekend:
            time_lift = -0.85
        elif platform == "Instagram" and 18 <= post_hour <= 21:
            time_lift = 1.20
        elif platform == "X (Twitter)" and 12 <= post_hour <= 15:
            time_lift = 0.85
        elif platform == "Facebook" and 13 <= post_hour <= 16:
            time_lift = 0.70
        elif post_hour < 6:
            time_lift = -0.95

        # Audience x tone synergy
        tone_lift = 0.0
        if platform == "LinkedIn" and tone == "Professional":
            tone_lift = 0.55
        elif platform == "Instagram" and tone in ("Friendly", "Motivational"):
            tone_lift = 0.50
        elif tone == "Promotional" and is_sponsored == 0:
            tone_lift = -0.55

        # Text signals
        text_stats = compute_text_features(caption, hashtags)
        question_lift = 0.42 if text_stats["has_question"] else 0.0
        cta_lift = 0.30 if text_stats["has_cta"] else -0.25
        hashtag_penalty = -0.55 if (platform == "X (Twitter)" and text_stats["hashtag_count"] > 3) else 0.0
        length_effect = 0.25 if (platform == "LinkedIn" and 250 <= text_stats["caption_length"] <= 650) else 0.0

        noise = float(rng.normal(0.0, 0.85))
        eng_rate = float(
            np.clip(
                base_rate + format_lift + topic_lift + time_lift + tone_lift + question_lift + cta_lift + hashtag_penalty + length_effect + noise,
                0.45,
                16.5,
            )
        )

        # Impressions scale with followers, format, and paid boost
        reach_mult = rng.uniform(0.28, 0.72) * (1.85 if is_sponsored else 1.0) * (1.25 if ctype in ("Video/Reel", "Carousel") else 1.0)
        impressions = int(max(350, followers * reach_mult * (1.0 + 0.04 * eng_rate)))
        reach = int(max(250, impressions * rng.uniform(0.72, 0.90)))

        total_eng = max(1, int(round(impressions * (eng_rate / 100.0))))
        # Split interactions realistically by platform/format
        if ctype in ("Carousel", "Infographic"):
            w = np.array([0.52, 0.12, 0.14, 0.22])  # higher saves
        elif ctype == "Video/Reel":
            w = np.array([0.56, 0.13, 0.19, 0.12])  # higher shares
        else:
            w = np.array([0.66, 0.14, 0.11, 0.09])

        counts = rng.multinomial(total_eng, w)
        likes, comments, shares, saves = int(counts[0]), int(counts[1]), int(counts[2]), int(counts[3])
        clicks = int(max(0, round(impressions * (0.008 + 0.004 * text_stats["has_cta"] + rng.uniform(0, 0.01)))))

        records.append(
            {
                "post_id": f"SIM-LH-{i+1:05d}",
                "published_at": published_at.strftime("%Y-%m-%d %H:%M:%S"),
                "day_of_week": day_name,
                "post_hour": post_hour,
                "platform": platform,
                "topic": topic,
                "content_type": ctype,
                "tone": tone,
                "target_audience": audience,
                "caption_text": caption,
                "hashtags": hashtags,
                "is_sponsored": is_sponsored,
                "follower_count_at_post": followers,
                "impressions": impressions,
                "reach": reach,
                "likes": likes,
                "comments": comments,
                "shares": shares,
                "saves": saves,
                "clicks": clicks,
                "data_origin": "SIMULATED_PROTOTYPE",
                "is_simulated": True,
            }
        )

    return pd.DataFrame(records)


def load_and_validate_dataset(
    source: Union[str, Path, pd.DataFrame],
    dataset_name: str = "Uploaded Dataset",
) -> Tuple[pd.DataFrame, DatasetReport]:
    """Load, validate, clean, and feature-engineer a social media dataset."""
    warnings: List[str] = []

    if isinstance(source, pd.DataFrame):
        raw = source.copy()
        if "Lifetime Post Total Impressions" in raw.columns and "platform" not in raw.columns:
            raw = normalize_uci_facebook_dataframe(raw)
            if dataset_name == "Uploaded Dataset":
                dataset_name = "UCI Facebook Metrics (Moro et al., 2016)"
    else:
        path = Path(source)
        raw_bytes = path.read_bytes()
        raw, is_uci = read_uploaded_csv_bytes(raw_bytes)
        if is_uci and dataset_name == "Uploaded Dataset":
            dataset_name = "UCI Facebook Metrics (Moro et al., 2016)"

    missing_cols = [c for c in REQUIRED_USER_CSV_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise ValueError(
            "Missing required columns in dataset: "
            + ", ".join(missing_cols)
            + ". Download the CSV template to see the exact schema."
        )

    df = raw.copy()
    imputed_count = 0

    # Fill optional columns cleanly
    if "saves" not in df.columns:
        df["saves"] = 0
        warnings.append("Optional column 'saves' missing; defaulted to 0.")
    if "reach" not in df.columns:
        df["reach"] = df["impressions"]
        warnings.append("Optional column 'reach' missing; defaulted to 'impressions'.")
    if "clicks" not in df.columns:
        df["clicks"] = 0
    if "is_sponsored" not in df.columns:
        df["is_sponsored"] = 0

    # Parse impressions without turning 0 into 1 (zero impressions make engagement rate undefined)
    imp_series = pd.to_numeric(df["impressions"], errors="coerce")
    invalid_imp_mask = imp_series.isna() | (imp_series <= 0)
    invalid_imp_count = int(invalid_imp_mask.sum())
    df["impressions"] = imp_series.fillna(0).clip(lower=0).astype(int)

    other_numeric = ["follower_count_at_post", "reach", "likes", "comments", "shares", "saves", "clicks"]
    for col in other_numeric:
        coerced = pd.to_numeric(df[col], errors="coerce")
        nulls = int(coerced.isna().sum())
        if nulls > 0:
            imputed_count += nulls
            fill_val = float(coerced.median()) if not coerced.dropna().empty else 0.0
            coerced = coerced.fillna(fill_val)
        df[col] = coerced.clip(lower=0).astype(int)

    df["follower_count_at_post"] = df["follower_count_at_post"].clip(lower=1)

    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    bad_dates = int(df["published_at"].isna().sum())
    if bad_dates > 0:
        warnings.append(f"Dropped {bad_dates} row(s) with unparseable 'published_at' timestamps.")
        df = df.dropna(subset=["published_at"]).copy()

    if df.empty:
        raise ValueError("Dataset contains 0 valid rows after date parsing.")

    df = df.sort_values("published_at").reset_index(drop=True)

    dup_ids = int(df["post_id"].duplicated().sum())
    if dup_ids > 0:
        warnings.append(f"Detected {dup_ids} duplicate 'post_id' value(s) in dataset.")

    # Outcome metrics (never used as X predictors)
    df["total_interactions"] = df["likes"] + df["comments"] + df["shares"] + df["saves"]
    df["engagement_rate"] = np.nan
    valid_imp_mask = df["impressions"] > 0
    if valid_imp_mask.any():
        df.loc[valid_imp_mask, "engagement_rate"] = np.clip(
            (df.loc[valid_imp_mask, "total_interactions"] / df.loc[valid_imp_mask, "impressions"]) * 100.0,
            0.0,
            100.0,
        ).round(4)

    if invalid_imp_count > 0:
        warnings.append(
            f"Found {invalid_imp_count} row(s) with zero or missing 'impressions'; "
            "engagement_rate is set to NaN (undefined) and excluded from rate averages and ML training."
        )

    tiers, _, _ = assign_virality_tiers(df)
    df["virality_tier"] = tiers

    # Origin / simulation transparency flags
    if "is_simulated" in df.columns:
        is_sim = bool(df["is_simulated"].fillna(False).astype(bool).any())
    else:
        is_sim = False
        df["is_simulated"] = False

    if "data_origin" in df.columns and not df["data_origin"].isna().all():
        data_origin = str(df["data_origin"].dropna().iloc[0])
    else:
        data_origin = "SIMULATED_PROTOTYPE" if is_sim else "USER_UPLOADED_CSV"
        df["data_origin"] = data_origin

    if data_origin == "REAL_PUBLIC_UCI_FACEBOOK":
        warnings.append(
            "UCI Facebook Metrics omits calendar day-of-month; 2014 dates are reconstructed monotonically "
            "matching the original Post Weekday (verified 1=Sunday through 7=Saturday against 2014 calendar transitions)."
        )

    df = engineer_pre_publish_features(df)

    has_text = bool((df["caption_length"] > 0).any())
    if not has_text:
        warnings.append("No caption text present in this dataset; NLP text features are set to 0 and excluded from interpretations.")

    report = DatasetReport(
        dataset_name=dataset_name,
        data_origin=data_origin,
        is_simulated=is_sim,
        row_count=len(df),
        date_min=df["published_at"].min().strftime("%Y-%m-%d"),
        date_max=df["published_at"].max().strftime("%Y-%m-%d"),
        platforms=sorted(df["platform"].unique().tolist()),
        has_text_features=has_text,
        warnings=warnings,
        missing_values_imputed=imputed_count,
    )
    return df, report


def temporal_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split a time-sorted DataFrame to prevent future-to-past data leakage."""
    ordered = df.sort_values("published_at").reset_index(drop=True)
    split_idx = int(len(ordered) * (1.0 - test_size))
    split_idx = max(1, min(split_idx, len(ordered) - 1))
    train_df = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy()
    return train_df, test_df


def build_upload_template_df() -> pd.DataFrame:
    """Return a minimal 3-row CSV template demonstrating required and optional columns."""
    rows = [
        {
            "post_id": "POST-001",
            "published_at": "2026-03-02 09:00:00",
            "platform": "LinkedIn",
            "topic": "Python Basics",
            "content_type": "Carousel",
            "tone": "Professional",
            "target_audience": "University Students",
            "caption_text": "Master Python loops and functions with 1-on-1 guidance. Which concept do you find trickiest? Join our live session today!",
            "hashtags": "#PythonProgramming #LearnPython #EdTech",
            "follower_count_at_post": 12000,
            "impressions": 4800,
            "reach": 3900,
            "likes": 185,
            "comments": 24,
            "shares": 31,
            "saves": 42,
            "clicks": 76,
            "is_sponsored": 0,
        },
        {
            "post_id": "POST-002",
            "published_at": "2026-03-03 19:00:00",
            "platform": "Instagram",
            "topic": "AI Tools",
            "content_type": "Video/Reel",
            "tone": "Friendly",
            "target_audience": "Coding Beginners",
            "caption_text": "Work smarter with 3 AI study workflows you can try tonight. Save this post for later!",
            "hashtags": "#AITools #ProductivityHacks #OnlineLearning",
            "follower_count_at_post": 15200,
            "impressions": 7200,
            "reach": 6100,
            "likes": 340,
            "comments": 38,
            "shares": 64,
            "saves": 95,
            "clicks": 110,
            "is_sponsored": 0,
        },
        {
            "post_id": "POST-003",
            "published_at": "2026-03-04 13:00:00",
            "platform": "X (Twitter)",
            "topic": "Interview Preparation",
            "content_type": "Text Post",
            "tone": "Motivational",
            "target_audience": "University Students",
            "caption_text": "Don't memorize code—master problem-solving patterns. Practice mock interviews weekly!",
            "hashtags": "#InterviewPrep #CodingInterviews",
            "follower_count_at_post": 6800,
            "impressions": 2100,
            "reach": 1800,
            "likes": 52,
            "comments": 7,
            "shares": 14,
            "saves": 9,
            "clicks": 28,
            "is_sponsored": 0,
        },
    ]
    return pd.DataFrame(rows)


def ensure_default_datasets_exist() -> None:
    """Create the simulated LearnHub prototype CSV and upload template CSV if not yet present."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not LEARNHUB_SIMULATED_CSV_PATH.exists():
        sim_df = generate_learnhub_simulated_dataset()
        sim_df.to_csv(LEARNHUB_SIMULATED_CSV_PATH, index=False)
    if not UPLOAD_TEMPLATE_CSV_PATH.exists():
        build_upload_template_df().to_csv(UPLOAD_TEMPLATE_CSV_PATH, index=False)

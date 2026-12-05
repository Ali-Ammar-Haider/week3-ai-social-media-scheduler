# 📊 SocialPulse AI – Intelligent Social Media Analytics & Marketing Optimization Platform

An upgraded, university-level Data Science and Machine Learning system built on top of the **AI Social Media Scheduler & Caption Generator** originally developed during my **SafeX Solutions Summer Internship (Week 3)** for **LearnHub Academy**.

**SocialPulse AI** combines descriptive social engagement analytics, leakage-free Machine Learning engagement prediction, data-driven posting time optimization, unsupervised content archetype clustering, model-guided marketing recommendations, and the preserved 7-day AI campaign scheduler inside an interactive Streamlit & Plotly dashboard.

---

## 🎯 Project Evolution & Preserved Capabilities

| Layer | Capabilities |
| :--- | :--- |
| **Preserved Core Scheduler** | 7-day content calendar generation, platform-specific captions (LinkedIn, Instagram, Facebook, X/Twitter), 4 tones, topic hashtags, DALL-E/Midjourney image prompts, automated character-limit auditing, interactive day-tab caption editor, CSV/JSON export, simulated publishing queue, and social API integration proposal. |
| **New Data Science & ML Platform** | Historical engagement analytics (KPIs, trends, platform/format/topic breakdowns), Empirical-Bayes Day × Hour posting heatmap, K-Means post archetype segmentation, chronological ML engagement regression & tier classification (`Ridge`, `Random Forest`, `HistGradientBoosting`, `Logistic Regression`), Permutation Feature Importance, live What-If simulator, and BYOD CSV upload with template. |

---

## 📁 Dataset Strategy & Data Integrity

SocialPulse AI enforces strict transparency between **real public benchmark data**, **simulated prototype data**, and **user-uploaded data**:

1. **Real Public Benchmark Dataset** — [`data/uci_facebook_metrics.csv`](data/uci_facebook_metrics.csv)
   - Source: **Moro, S., Rita, P., & Vala, B. (2016)**, *Facebook Metrics*, UCI Machine Learning Repository (ID 368, DOI: `10.24432/C5QK55`).
   - Scope: `500` real posts published on a Facebook brand page in 2014 (`Photo`, `Status`, `Link`, `Video`), with reach, impressions, likes, comments, shares, and consumptions.
   - Limitation: Covers Facebook only and does not include caption text or hashtags.
2. **Simulated LearnHub Academy Prototype Dataset** — [`data/learnhub_simulated_social_analytics.csv`](data/learnhub_simulated_social_analytics.csv)
   - Explicitly flagged with `is_simulated=True` and `data_origin="SIMULATED_PROTOTYPE"` plus warning banners in the UI.
   - Scope: `2,400` synthetic multi-platform EdTech posts (`LinkedIn`, `Instagram`, `Facebook`, `X (Twitter)`) created strictly to demonstrate cross-platform NLP + ML scheduling workflows. **Never presented as actual LearnHub Academy historical metrics.**
3. **User-Uploaded CSV Support & Template** — [`data/socialpulse_upload_template.csv`](data/socialpulse_upload_template.csv)
   - Downloadable CSV template and in-app schema table supporting custom real-world social exports.

### Leakage Prevention & Evaluation Protocol
* **Strictly Pre-Publish Features (`X`)**: Platform, topic, content format, tone, audience, cyclical hour/weekday encodings, sponsored flag, follower baseline (`log_follower_count`), and caption/hashtag text statistics + TF-IDF SVD components.
* **Excluded Outcome Columns**: `impressions`, `reach`, `likes`, `comments`, `shares`, `saves`, `clicks`, and `total_interactions` are **never** included as input features.
* **Chronological Train/Test Split**: Models are trained on the earliest 80% of posts and evaluated on the latest 20% future holdout window (plus `TimeSeriesSplit` cross-validation on training data), with virality tier thresholds computed strictly on the training fold.

---

## 🏗️ System Architecture

```text
[Data Sources: UCI Facebook Metrics | LearnHub Simulated CSV | User Upload CSV]
                                      │
                                      ▼
           [src/analytics/data_pipeline.py: Validation & Feature Engineering]
                                      │
          ┌───────────────────────────┼───────────────────────────┐
          ▼                           ▼                           ▼
[src/analytics/eda.py]     [src/analytics/models.py]   [src/analytics/recommender.py]
- KPI & Trend Analysis     - Ridge / RF / HistGBR      - 168-Slot Time Optimizer
- Empirical Bayes Heatmap  - LogReg / RF / HistGBC     - What-If Lever Simulator
- K-Means Archetypes       - Permutation Importance    - 7-Day AI Strategy Mix
          │                           │                           │
          └───────────────────────────┼───────────────────────────┘
                                      ▼
               [src/social_media_scheduler/engine.py + ui.py]
              (Preserved 7-Day Scheduler + Live ML Enrichment)
                                      │
                                      ▼
                   [src/app.py: 6-Tab SocialPulse AI Dashboard]
```

---

## ⚡ Setup & Running

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Run all automated unit & integration tests**:
   ```bash
   python -m pytest tests/ -v
   ```
3. **Launch the interactive SocialPulse AI dashboard**:
   ```bash
   streamlit run src/app.py
   ```
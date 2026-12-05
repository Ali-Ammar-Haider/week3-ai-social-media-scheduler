# Data Science & Machine Learning Methodology — SocialPulse AI

**Author:** Ali Ammar Haider  
**System:** SocialPulse AI – Intelligent Social Media Analytics & Marketing Optimization Platform  

---

## 1. Problem Formulation

SocialPulse AI models social media performance as two complementary supervised tasks and one unsupervised segmentation task, strictly separated from post-publish outcome leakage:

1. **Engagement Rate Regression**: Predict normalized post engagement rate:
   $$\text{Engagement Rate (\%)} = \text{clip}\left(\frac{\text{likes} + \text{comments} + \text{shares} + \text{saves}}{\max(\text{impressions}, 1)} \times 100,\; 0,\; 100\right)$$
2. **Performance Tier Classification**: Classify posts into `Low`, `Medium`, or `High` tiers using 33rd/67th percentile thresholds derived **solely from the training split**.
3. **Post Archetype Clustering (`KMeans`)**: Segment historical posts by engagement intensity and interaction composition (`like_ratio`, `comment_ratio`, `share_ratio`, `save_ratio`) to distinguish *Save-Worthy Educational* posts from *Share-Driven* or *Conversation Spark* posts.

---

## 2. Feature Engineering & Leakage Controls

### Allowed Pre-Publish Inputs (`X`)
- **Categorical**: `platform`, `topic`, `content_type`, `tone`, `target_audience`, `day_of_week` (`OneHotEncoder(handle_unknown="ignore")`).
- **Temporal & Cyclical**: `post_hour`, `day_of_week_num`, `is_weekend`, $\sin/\cos(2\pi \cdot \text{hour}/24)$, $\sin/\cos(2\pi \cdot \text{dow}/7)$.
- **Account & Campaign**: `is_sponsored`, `follower_count_at_post`, `log_follower_count`.
- **Caption & Hashtag NLP Statistics** (when text is present): `caption_length`, `word_count`, `hashtag_count`, `emoji_count`, `exclamation_count`, `question_count`, `has_question`, `has_cta`, `avg_word_length`, `sentiment_lexicon_score`, plus `TfidfVectorizer(max_features=80, ngram_range=(1,2))` reduced via `TruncatedSVD(n_components=8)`.

### Strictly Excluded Post-Publish Columns
`impressions`, `reach`, `likes`, `comments`, `shares`, `saves`, `clicks`, `total_interactions`, `engagement_rate`, and `virality_tier` are **never** included in `X`.

---

## 3. Chronological Evaluation & Observed Benchmarks

Models are evaluated on a chronological 80/20 split (earliest 80% for training, latest 20% as future holdout) alongside 3-fold `TimeSeriesSplit` CV on the training set.

### A. Real Public Dataset: UCI Facebook Metrics (Moro et al., 2016 — 500 posts)
- **Characteristics**: 400 training posts / 100 future holdout posts; Facebook-only; no caption text. Original `Post Weekday` (`1=Sunday..7=Saturday`, verified against 2014 calendar month transitions) is preserved and aligned to monotonic 2014 dates.
- **Observed Regression Benchmark**:
  - `Ridge Regression`: Test MAE = `0.5683%`, Test RMSE = `0.6993%`, Test $R^2 = 0.4700$ (Best on small-sample real data)
  - `HistGradientBoosting Regressor`: Test MAE = `0.5804%`, Test RMSE = `0.7348%`, Test $R^2 = 0.4150$
  - `Random Forest Regressor`: Test MAE = `0.6501%`, Test RMSE = `0.7784%`, Test $R^2 = 0.3434$
- **Top Permutation Drivers**: `topic` (post category), `content_type`, `post_hour`, `dow_sin`, `dow_cos`.

### B. Simulated LearnHub Academy Prototype (2,400 posts, `is_simulated=True`)
- **Characteristics**: 1,920 training posts / 480 future holdout posts across 4 platforms with caption text.
- **Observed Regression Benchmark**:
  - `Random Forest Regressor`: Test MAE = `0.7807%`, Test RMSE = `0.9828%`, Test $R^2 = 0.6892$ (Best)
  - `HistGradientBoosting Regressor`: Test MAE = `0.7942%`, Test RMSE = `0.9980%`, Test $R^2 = 0.6795$
  - `Ridge Regression`: Test MAE = `0.8460%`, Test RMSE = `1.0524%`, Test $R^2 = 0.6436$
- **Observed Classification Benchmark**:
  - `Random Forest Classifier` achieved `0.8564` weighted OvR ROC-AUC on the holdout window.

---

## 4. Known Limitations

1. **No Live Social API Ingestion**: Metrics rely on the UCI benchmark, simulated prototype data, or user-uploaded CSV exports; live Meta/LinkedIn/X OAuth tokens are not bundled.
2. **Non-Stationarity**: Social media ranking algorithms evolve over time; models trained on 2014 UCI data or historical exports require periodic retraining on fresh CSVs.
3. **Unobserved Creative Quality**: Tabular and lightweight text features cannot directly evaluate image aesthetics, video hook pacing, or external trending events.
4. **Simulated Prototype Caveat**: All rows in `learnhub_simulated_social_analytics.csv` are synthetic benchmark records created to demonstrate multi-platform ML capabilities and do not represent actual LearnHub Academy performance.

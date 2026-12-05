"""Leakage-free ML training, chronological evaluation, explainability, and inference.

Uses strictly scikit-learn models:
- Regression: Ridge, RandomForestRegressor, HistGradientBoostingRegressor
- Classification: LogisticRegression, RandomForestClassifier, HistGradientBoostingClassifier
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.analytics.data_pipeline import (
    DAY_NAMES,
    PRE_PUBLISH_CATEGORICAL_COLUMNS,
    PRE_PUBLISH_NUMERIC_COLUMNS,
    assign_virality_tiers,
    engineer_pre_publish_features,
    temporal_train_test_split,
)

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"


@dataclass
class ModelSuite:
    """Container holding trained ML pipelines, chronological evaluation metrics, and metadata."""

    dataset_key: str
    feature_columns: List[str]
    has_text_features: bool
    best_regressor_name: str
    best_regressor: Pipeline
    best_classifier_name: str
    best_classifier: Pipeline
    regression_leaderboard: pd.DataFrame
    classification_leaderboard: pd.DataFrame
    confusion_matrix_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    test_predictions_df: pd.DataFrame
    cv_r2_mean: float
    cv_rmse_mean: float
    train_size: int
    test_size: int
    tier_thresholds: Tuple[float, float]
    default_follower_count: int
    known_categories: Dict[str, List[str]] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)


def _build_preprocessor(
    has_text: bool,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create a ColumnTransformer using strictly pre-publish columns."""
    num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    # OneHotEncoder with sparse_output=False so HistGradientBoosting works seamlessly
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers: List[Tuple[str, Any, Any]] = [
        ("num", num_pipe, PRE_PUBLISH_NUMERIC_COLUMNS),
        ("cat", cat_pipe, PRE_PUBLISH_CATEGORICAL_COLUMNS),
    ]

    if has_text:
        text_pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=80, stop_words="english", ngram_range=(1, 2))),
                ("svd", TruncatedSVD(n_components=8, random_state=42)),
            ]
        )
        transformers.append(("txt", text_pipe, "caption_text"))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_model_suite(df: pd.DataFrame, dataset_key: str = "default") -> ModelSuite:
    """Train and evaluate regression and classification models using a chronological split."""
    work = df.dropna(subset=["engagement_rate"]).copy()
    if len(work) < 40:
        raise ValueError("At least 40 valid posts (with positive impressions) are required to train and chronologically evaluate ML models.")

    if "caption_length" not in work.columns:
        work = engineer_pre_publish_features(work)

    work = work.sort_values("published_at").reset_index(drop=True)
    has_text = bool((work["caption_length"] > 0).any() and (work["caption_text"].fillna("").str.strip() != "").sum() >= 30)

    train_df, test_df = temporal_train_test_split(work, test_size=0.2)

    # Compute tier thresholds strictly on train_df to prevent target-threshold leakage
    train_tiers, low_q, high_q = assign_virality_tiers(train_df)
    test_tiers, _, _ = assign_virality_tiers(test_df, low_q=low_q, high_q=high_q)

    feature_cols = PRE_PUBLISH_NUMERIC_COLUMNS + PRE_PUBLISH_CATEGORICAL_COLUMNS + (["caption_text"] if has_text else [])
    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()
    if has_text:
        X_train["caption_text"] = X_train["caption_text"].fillna("").astype(str)
        X_test["caption_text"] = X_test["caption_text"].fillna("").astype(str)

    y_train_reg = train_df["engagement_rate"].astype(float).values
    y_test_reg = test_df["engagement_rate"].astype(float).values

    y_train_cls = train_tiers.values
    y_test_cls = test_tiers.values

    # ---- 1. Regression Benchmark ----
    regressors: Dict[str, Tuple[Any, bool]] = {
        "Ridge Regression": (Ridge(alpha=2.0), True),
        "Random Forest Regressor": (
            RandomForestRegressor(n_estimators=160, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1),
            False,
        ),
        "HistGradientBoosting Regressor": (
            HistGradientBoostingRegressor(max_iter=180, max_depth=6, learning_rate=0.06, min_samples_leaf=10, random_state=42),
            False,
        ),
    }

    reg_rows: List[Dict[str, Any]] = []
    fitted_regressors: Dict[str, Pipeline] = {}
    best_reg_name = ""
    best_rmse = float("inf")

    for name, (estimator, scale_num) in regressors.items():
        pipe = Pipeline(
            [
                ("prep", _build_preprocessor(has_text=has_text, scale_numeric=scale_num)),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train_reg)
        preds = np.clip(pipe.predict(X_test), 0.0, 100.0)
        mae = float(mean_absolute_error(y_test_reg, preds))
        rmse = float(root_mean_squared_error(y_test_reg, preds))
        r2 = float(r2_score(y_test_reg, preds))

        reg_rows.append(
            {
                "Model": name,
                "Test MAE (%)": round(mae, 4),
                "Test RMSE (%)": round(rmse, 4),
                "Test R2": round(r2, 4),
            }
        )
        fitted_regressors[name] = pipe
        if rmse < best_rmse:
            best_rmse = rmse
            best_reg_name = name

    reg_leaderboard = pd.DataFrame(reg_rows).sort_values("Test RMSE (%)").reset_index(drop=True)
    best_regressor = fitted_regressors[best_reg_name]

    # TimeSeriesSplit CV on training window for the selected best regressor
    tscv = TimeSeriesSplit(n_splits=3)
    cv_r2_scores: List[float] = []
    cv_rmse_scores: List[float] = []
    for tr_idx, va_idx in tscv.split(X_train):
        est, scale_num = regressors[best_reg_name]
        cv_pipe = Pipeline(
            [
                ("prep", _build_preprocessor(has_text=has_text, scale_numeric=scale_num)),
                ("model", est.__class__(**est.get_params())),
            ]
        )
        cv_pipe.fit(X_train.iloc[tr_idx], y_train_reg[tr_idx])
        va_pred = np.clip(cv_pipe.predict(X_train.iloc[va_idx]), 0.0, 100.0)
        cv_r2_scores.append(float(r2_score(y_train_reg[va_idx], va_pred)))
        cv_rmse_scores.append(float(root_mean_squared_error(y_train_reg[va_idx], va_pred)))

    # ---- 2. Classification Benchmark ----
    classifiers: Dict[str, Tuple[Any, bool]] = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
        "Random Forest Classifier": (
            RandomForestClassifier(n_estimators=160, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1),
            False,
        ),
        "HistGradientBoosting Classifier": (
            HistGradientBoostingClassifier(max_iter=180, max_depth=6, learning_rate=0.06, min_samples_leaf=10, random_state=42),
            False,
        ),
    }

    cls_rows: List[Dict[str, Any]] = []
    fitted_classifiers: Dict[str, Pipeline] = {}
    best_cls_name = ""
    best_f1 = -1.0
    class_labels = ["Low", "Medium", "High"]

    for name, (estimator, scale_num) in classifiers.items():
        pipe = Pipeline(
            [
                ("prep", _build_preprocessor(has_text=has_text, scale_numeric=scale_num)),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train_cls)
        preds = pipe.predict(X_test)
        acc = float(accuracy_score(y_test_cls, preds))
        f1_w = float(f1_score(y_test_cls, preds, average="weighted", zero_division=0))

        auc_val: Optional[float] = None
        if hasattr(pipe, "predict_proba"):
            try:
                probs = pipe.predict_proba(X_test)
                model_classes = list(pipe.named_steps["model"].classes_)
                if len(np.unique(y_test_cls)) == len(model_classes) and len(model_classes) > 2:
                    auc_val = float(roc_auc_score(y_test_cls, probs, multi_class="ovr", average="weighted", labels=model_classes))
            except Exception:
                auc_val = None

        cls_rows.append(
            {
                "Model": name,
                "Test Accuracy": round(acc, 4),
                "Test Weighted F1": round(f1_w, 4),
                "Test ROC-AUC (OvR)": round(auc_val, 4) if auc_val is not None else np.nan,
            }
        )
        fitted_classifiers[name] = pipe
        if f1_w > best_f1:
            best_f1 = f1_w
            best_cls_name = name

    cls_leaderboard = pd.DataFrame(cls_rows).sort_values("Test Weighted F1", ascending=False).reset_index(drop=True)
    best_classifier = fitted_classifiers[best_cls_name]

    best_cls_preds = best_classifier.predict(X_test)
    present_labels = [lbl for lbl in class_labels if lbl in set(y_test_cls) | set(best_cls_preds)]
    cm = confusion_matrix(y_test_cls, best_cls_preds, labels=present_labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual: {l}" for l in present_labels],
        columns=[f"Pred: {l}" for l in present_labels],
    )

    # ---- 3. Permutation Feature Importance on Chronological Holdout ----
    perm = permutation_importance(
        best_regressor,
        X_test,
        y_test_reg,
        n_repeats=5,
        random_state=42,
        scoring="neg_root_mean_squared_error",
    )
    importance_df = (
        pd.DataFrame(
            {
                "Feature": feature_cols,
                "Importance (RMSE Delta)": np.round(perm.importances_mean, 5),
                "Std": np.round(perm.importances_std, 5),
            }
        )
        .sort_values("Importance (RMSE Delta)", ascending=False)
        .reset_index(drop=True)
    )

    # ---- 4. Holdout Actual vs Predicted Table ----
    best_reg_preds = np.clip(best_regressor.predict(X_test), 0.0, 100.0)
    test_predictions_df = pd.DataFrame(
        {
            "published_at": test_df["published_at"].values,
            "platform": test_df["platform"].values,
            "topic": test_df["topic"].values,
            "content_type": test_df["content_type"].values,
            "actual_engagement_rate": np.round(y_test_reg, 3),
            "predicted_engagement_rate": np.round(best_reg_preds, 3),
            "actual_tier": y_test_cls,
            "predicted_tier": best_cls_preds,
        }
    )

    known_cats = {col: sorted(work[col].dropna().astype(str).unique().tolist()) for col in PRE_PUBLISH_CATEGORICAL_COLUMNS}
    default_followers = int(work["follower_count_at_post"].median())

    limitations = [
        "Predictions reflect historical patterns in the active dataset and cannot foresee external algorithm changes or viral news events.",
        "Chronological holdout (last 20% of posts) tests forward generalization; real-world follower growth may shift baseline reach.",
        "Post-publish metrics (impressions, likes, comments, shares, saves) are strictly excluded from inputs to prevent data leakage.",
    ]
    if not has_text:
        limitations.append("Active dataset contains no caption text; predictions rely on platform, format, category, timing, and follower baseline.")

    return ModelSuite(
        dataset_key=dataset_key,
        feature_columns=feature_cols,
        has_text_features=has_text,
        best_regressor_name=best_reg_name,
        best_regressor=best_regressor,
        best_classifier_name=best_cls_name,
        best_classifier=best_classifier,
        regression_leaderboard=reg_leaderboard,
        classification_leaderboard=cls_leaderboard,
        confusion_matrix_df=cm_df,
        feature_importance_df=importance_df,
        test_predictions_df=test_predictions_df,
        cv_r2_mean=round(float(np.mean(cv_r2_scores)), 4),
        cv_rmse_mean=round(float(np.mean(cv_rmse_scores)), 4),
        train_size=len(train_df),
        test_size=len(test_df),
        tier_thresholds=(round(low_q, 3), round(high_q, 3)),
        default_follower_count=default_followers,
        known_categories=known_cats,
        limitations=limitations,
    )


def train_or_load_models(
    df: pd.DataFrame,
    dataset_key: str,
    force_retrain: bool = False,
) -> ModelSuite:
    """Load cached joblib ModelSuite if valid, otherwise train and persist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    safe_key = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in dataset_key)
    artifact_path = MODELS_DIR / f"socialpulse_{safe_key}.joblib"

    if not force_retrain and artifact_path.exists():
        try:
            suite: ModelSuite = joblib.load(artifact_path)
            valid_count = int(df["engagement_rate"].notna().sum()) if "engagement_rate" in df.columns else len(df)
            if suite.train_size + suite.test_size == valid_count:
                return suite
        except Exception:
            pass

    suite = train_model_suite(df, dataset_key=dataset_key)
    try:
        joblib.dump(suite, artifact_path)
    except Exception:
        pass
    return suite


def build_candidate_feature_frame(
    posts: List[Dict[str, Any]],
    model_suite: ModelSuite,
) -> pd.DataFrame:
    """Convert raw draft post dictionaries into a pre-publish feature DataFrame matching ModelSuite."""
    rows: List[Dict[str, Any]] = []
    for p in posts:
        hour = int(p.get("post_hour", 12))
        day_name = str(p.get("day_of_week", "Monday"))
        if day_name not in DAY_NAMES:
            day_name = "Monday"
        day_idx = DAY_NAMES.index(day_name)
        # Construct deterministic reference timestamp matching day & hour
        ref_ts = pd.Timestamp("2026-07-27 00:00:00") + pd.Timedelta(days=day_idx, hours=hour)

        rows.append(
            {
                "published_at": ref_ts,
                "day_of_week": day_name,
                "post_hour": hour,
                "platform": p.get("platform", "LinkedIn"),
                "topic": p.get("topic", "Python Basics"),
                "content_type": p.get("content_type", "Carousel"),
                "tone": p.get("tone", "Professional"),
                "target_audience": p.get("target_audience", "University Students"),
                "caption_text": p.get("caption_text", ""),
                "hashtags": p.get("hashtags", ""),
                "is_sponsored": int(p.get("is_sponsored", 0)),
                "follower_count_at_post": int(p.get("follower_count_at_post", model_suite.default_follower_count)),
            }
        )

    raw_df = pd.DataFrame(rows)
    feat_df = engineer_pre_publish_features(raw_df)
    if not model_suite.has_text_features and "caption_text" in feat_df.columns:
        pass
    return feat_df[model_suite.feature_columns]


def predict_posts_batch(
    posts: List[Dict[str, Any]],
    model_suite: ModelSuite,
) -> List[Dict[str, Any]]:
    """Predict engagement rate, confidence range, and performance tier for a batch of draft posts."""
    X_cand = build_candidate_feature_frame(posts, model_suite)
    pred_rates = np.clip(model_suite.best_regressor.predict(X_cand), 0.0, 100.0)
    pred_tiers = model_suite.best_classifier.predict(X_cand)

    best_rmse = float(model_suite.regression_leaderboard.iloc[0]["Test RMSE (%)"])
    probs_list: List[Dict[str, float]] = [{} for _ in posts]
    if hasattr(model_suite.best_classifier, "predict_proba"):
        try:
            probs = model_suite.best_classifier.predict_proba(X_cand)
            classes = [str(c) for c in model_suite.best_classifier.named_steps["model"].classes_]
            probs_list = [{cls: round(float(p), 3) for cls, p in zip(classes, row)} for row in probs]
        except Exception:
            pass

    outputs: List[Dict[str, Any]] = []
    for idx, p in enumerate(posts):
        rate = float(pred_rates[idx])
        followers = int(p.get("follower_count_at_post", model_suite.default_follower_count))
        # Rough expected impression proxy (~45% of follower baseline) strictly labeled as estimate
        est_impressions = max(100, int(followers * 0.45))
        est_interactions = int(round(est_impressions * (rate / 100.0)))

        outputs.append(
            {
                "predicted_engagement_rate": round(rate, 2),
                "confidence_low": round(max(0.0, rate - best_rmse), 2),
                "confidence_high": round(min(100.0, rate + best_rmse), 2),
                "predicted_tier": str(pred_tiers[idx]),
                "tier_probabilities": probs_list[idx],
                "estimated_interactions_proxy": est_interactions,
            }
        )
    return outputs

"""
Stargazing Predictor Pipeline Script
Converted from Jupyter Notebook for headless / SageMaker Pipeline execution.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import logging
import os

import boto3
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
import xgboost as xgb
import shutil

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def list_all_json_keys(s3_client, bucket: str, prefix: str) -> list[str]:
    """Retrieve every .json object key across all hour folders under prefix."""
    paginator = s3_client.get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".json"):
                keys.append(obj["Key"])
    return keys


def fetch_and_parse(s3_client, bucket: str, key: str) -> dict:
    """Download a single S3 JSON object and attach its S3 key/hour metadata."""
    response = s3_client.get_object(Bucket=bucket, Key=key)
    record = json.loads(response["Body"].read().decode("utf-8"))

    if isinstance(record, dict):
        record["_s3_key"] = key
        parts = key.split("/")
        if len(parts) >= 2:
            record["_folder_hour"] = parts[1]
    return record


def load_data_from_s3(bucket_name: str, prefix: str) -> pd.DataFrame:
    """Load, flatten, deduplicate, and clean hourly weather records from S3."""
    s3_client = boto3.client("s3")
    all_keys = list_all_json_keys(s3_client, bucket_name, prefix)
    logger.info("Found %d JSON objects in s3://%s/%s", len(all_keys), bucket_name, prefix)

    if not all_keys:
        raise ValueError(f"No JSON objects found in s3://{bucket_name}/{prefix}")

    with ThreadPoolExecutor(max_workers=16) as executor:
        records = list(
            executor.map(lambda k: fetch_and_parse(s3_client, bucket_name, k), all_keys)
        )

    df = pd.json_normalize(records)

    if "weather" in df.columns:
        weather_df = pd.json_normalize(df["weather"].str[0]).add_prefix("weather.")
        df = pd.concat([df.drop(columns=["weather"]), weather_df], axis=1)

    if "dt" in df.columns:
        df = df.sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)

    df = df.drop(columns=["_s3_key", "_folder_hour", "alerts"], errors="ignore")
    df["dt"] = pd.to_datetime(df["dt"], unit="s", origin="unix")

    logger.info("Combined DataFrame shape: %s", df.shape)
    return df


def calculate_stargazing_score(df: pd.DataFrame) -> np.ndarray:
    """Compute the 0-100 composite stargazing score."""
    cloud_pts = 50 * (1 - np.clip(df["clouds"] / 100.0, 0, 1))
    humidity_pts = 25 * (1 - np.clip((df["humidity"] - 50) / 50.0, 0, 1))
    wind_pts = 15 * (1 - np.clip((df["wind_speed"] - 5) / 20.0, 0, 1))
    dew_spread = df["temp"] - df["dew_point"]
    dew_pts = 10 * np.clip(dew_spread / 5.0, 0, 1)
    return np.round(np.clip(cloud_pts + humidity_pts + wind_pts + dew_pts, 0, 100), 1)


def train_ahead_stargazing_model(df: pd.DataFrame, lead_hours: int = 6):
    """Train Random Forest model to predict stargazing score `lead_hours` ahead."""
    new_df = df.sort_values("dt").reset_index(drop=True).copy()

    for col in ["pressure", "humidity", "temp", "clouds"]:
        if col in new_df.columns:
            new_df[f"{col}_3h_change"] = new_df[col].diff(3)

    new_df["current_stargaze_score"] = calculate_stargazing_score(new_df)
    new_df["future_stargaze_score"] = new_df["current_stargaze_score"].shift(-lead_hours)
    new_df["target_timestamp"] = new_df["dt"].shift(-lead_hours)

    is_target_night = (new_df["target_timestamp"].dt.hour >= 20) | (
        new_df["target_timestamp"].dt.hour <= 5
    )
    model_df = new_df[is_target_night].dropna().reset_index(drop=True)

    # ---> INSERT 1: Guard against insufficient rows before splitting <---
    if len(model_df) < 10:
        raise ValueError(
            f"Insufficient nighttime rows ({len(model_df)}) after filtering/lagging; "
            "need at least 10 rows to train and evaluate ahead_stargaze_model."
        )

    exclude_cols = [
        "dt",
        "target_timestamp",
        "current_stargaze_score",
        "future_stargaze_score",
    ]
    candidate_features = [c for c in model_df.columns if c not in exclude_cols]

    split_idx = int(len(model_df) * 0.8)
    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:]

    X_train = train_df[candidate_features].select_dtypes(include="number")
    y_train = train_df["future_stargaze_score"]
    X_test = test_df[candidate_features].reindex(columns=X_train.columns)
    y_test = test_df["future_stargaze_score"]

    selector_model = RandomForestRegressor(n_estimators=100, random_state=42)
    selector_model.fit(X_train, y_train)

    top_8_idx = np.argsort(selector_model.feature_importances_)[::-1][:8]
    top_8_cols = list(X_train.columns[top_8_idx])
    logger.info("Top 8 Features for predicting %dh ahead: %s", lead_hours, top_8_cols)

    ahead_model = RandomForestRegressor(n_estimators=200, random_state=42)
    ahead_model.fit(X_train[top_8_cols], y_train)

    preds = ahead_model.predict(X_test[top_8_cols])
    mae = mean_absolute_error(y_test, preds)
    logger.info("Ahead-of-Time MAE (%dh lead): %.2f points", lead_hours, mae)
    logger.info("Ahead-of-Time R2: %.4f", r2_score(y_test, preds))
    print(f"validation:mae={mae:.4f}")

    recent_afternoon = new_df.tail(10).copy()
    for col in ["pressure", "humidity", "temp", "clouds"]:
        if col in recent_afternoon.columns:
            recent_afternoon[f"{col}_3h_change"] = recent_afternoon[col].diff(3)

    recent_afternoon = recent_afternoon.dropna(subset=top_8_cols)
    recent_afternoon["predicted_for_time"] = recent_afternoon["dt"] + pd.Timedelta(
        hours=lead_hours
    )
    recent_afternoon["predicted_stargaze_score"] = np.round(
        np.clip(ahead_model.predict(recent_afternoon[top_8_cols]), 0, 100), 1
    )

    tonight_outlook = recent_afternoon[
        (recent_afternoon["predicted_for_time"].dt.hour >= 20)
        | (recent_afternoon["predicted_for_time"].dt.hour <= 5)
    ].sort_values(by="predicted_stargaze_score", ascending=False)

    return (
        ahead_model,
        top_8_cols,
        tonight_outlook[["dt", "predicted_for_time", "predicted_stargaze_score"]],
    )


def train_cloud_models(df: pd.DataFrame):
    """Train Random Forest Regressor, Random Forest Classifier, and XGBoost Regressor for clouds."""
    work_df = df.dropna(subset=["clouds"]).sort_values("dt").reset_index(drop=True).copy()

    # 1. Random Forest Regressor for Cloud Coverage
    exclude_cols = [
        "clouds",
        "dt",
        "_s3_key",
        "_folder_hour",
        "weather.description",
        "weather.main",
        "weather.icon",
        "weather.id",
    ]
    X_rf = pd.get_dummies(
        work_df.drop(columns=exclude_cols, errors="ignore"), drop_first=True
    )
    y_rf = work_df["clouds"]

    split_idx = int(len(work_df) * 0.8)
    X_train_rf, X_test_rf = X_rf.iloc[:split_idx].copy(), X_rf.iloc[split_idx:].copy()
    y_train_rf, y_test_rf = y_rf.iloc[:split_idx], y_rf.iloc[split_idx:]

    rf_cloud_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf_cloud_model.fit(X_train_rf, y_train_rf)

    logger.info("RF Cloud Train R2: %.4f", rf_cloud_model.score(X_train_rf, y_train_rf))
    logger.info("RF Cloud Test R2:  %.4f", rf_cloud_model.score(X_test_rf, y_test_rf))

    feature_importance = pd.Series(
        rf_cloud_model.feature_importances_, index=X_train_rf.columns
    ).sort_values(ascending=False)

    # 2. Random Forest Classifier for Cloud Coverage Categories
    coverage_features = feature_importance.nlargest(8).index.tolist()
    coverage_df = work_df.copy()
    coverage_df["cloud_coverage"] = pd.cut(
        coverage_df["clouds"],
        bins=[-1, 25, 66, 100],
        labels=["clear", "partly_cloudy", "overcast"],
    )

    X_cov = coverage_df[coverage_features].replace([np.inf, -np.inf], np.nan)
    y_cov = coverage_df["cloud_coverage"]

    X_train_cov = X_cov.iloc[:split_idx].copy()
    X_test_cov = X_cov.iloc[split_idx:].copy()
    y_train_cov = y_cov.iloc[:split_idx]
    y_test_cov = y_cov.iloc[split_idx:]

    cov_medians = X_train_cov.median()
    X_train_cov = X_train_cov.fillna(cov_medians)
    X_test_cov = X_test_cov.fillna(cov_medians)

    cloud_coverage_model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
    )
    cloud_coverage_model.fit(X_train_cov, y_train_cov)

    cov_preds = cloud_coverage_model.predict(X_test_cov)
    logger.info(
        "RF Cloud Category Test Accuracy: %.4f", accuracy_score(y_test_cov, cov_preds)
    )

    coverage_results = pd.DataFrame(
        {
            "dt": coverage_df["dt"].iloc[split_idx:].to_numpy(),
            "actual_coverage": y_test_cov.to_numpy(),
            "predicted_coverage": cov_preds,
        }
    )

    # 3. XGBoost Regressor for Cloud Coverage
    X_xgb = (
        work_df.drop(
            columns=["clouds", "dt", "weather.id", "weather.description", "weather.icon"],
            errors="ignore",
        )
        .select_dtypes(include=np.number)
        .copy()
    )
    X_xgb["hour"] = work_df["dt"].dt.hour
    X_xgb["dayofweek"] = work_df["dt"].dt.dayofweek
    X_xgb["month"] = work_df["dt"].dt.month
    y_xgb = work_df["clouds"]

    X_train_xgb, X_test_xgb = X_xgb.iloc[:split_idx], X_xgb.iloc[split_idx:]
    y_train_xgb, y_test_xgb = y_xgb.iloc[:split_idx], y_xgb.iloc[split_idx:]

    xgb_cloud_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
    )
    xgb_cloud_model.fit(X_train_xgb.to_numpy(), y_train_xgb.to_numpy())

    xgb_preds = np.clip(xgb_cloud_model.predict(X_test_xgb.to_numpy()), 0, 100)
    
    logger.info("XGBoost Cloud Test R2:  %.4f", r2_score(y_test_xgb, xgb_preds))
    logger.info("XGBoost Cloud Test MAE: %.4f", mean_absolute_error(y_test_xgb, xgb_preds))

    xgb_results = X_test_xgb.copy()
    xgb_results.insert(0, "dt", work_df["dt"].iloc[split_idx:].to_numpy())
    xgb_results["actual_clouds"] = y_test_xgb.to_numpy()
    xgb_results["predicted_clouds"] = xgb_preds

    return {
        "rf_cloud_model": rf_cloud_model,
        "cloud_coverage_model": cloud_coverage_model,
        "xgb_cloud_model": xgb_cloud_model,
        "coverage_results": coverage_results,
        "xgb_results": xgb_results,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stargazing Predictor Models")
    parser.add_argument("--bucket-name", type=str, default="dtsc3601-stargazing")
    parser.add_argument("--prefix", type=str, default="raw-data/")
    parser.add_argument("--lead-hours", type=int, default=6)
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("SM_MODEL_DIR", "./models"),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.environ.get("SM_OUTPUT_DATA_DIR", "./outputs"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load data from S3
    df = load_data_from_s3(args.bucket_name, args.prefix)

    # 2. Train 6-hour ahead stargazing score predictor
    ahead_model, top_8_cols, tonight_outlook = train_ahead_stargazing_model(
        df, lead_hours=args.lead_hours
    )

    # Inside main(), right after saving ahead_stargaze_model.joblib and top_8_features.json:
    code_dir = os.path.join(args.model_dir, "code")
    os.makedirs(code_dir, exist_ok=True)
    shutil.copy(
        os.path.join(os.path.dirname(__file__), "inference.py"),
        os.path.join(code_dir, "inference.py"),
    )

    # 3. Train cloud coverage models (RF Regressor, RF Classifier, XGBoost)
    cloud_artifacts = train_cloud_models(df)

    # 4. Save trained models and outputs for SageMaker Pipeline downstream steps
    joblib.dump(ahead_model, os.path.join(args.model_dir, "ahead_stargaze_model.joblib"))
    joblib.dump(
        cloud_artifacts["rf_cloud_model"],
        os.path.join(args.model_dir, "rf_cloud_model.joblib"),
    )
    joblib.dump(
        cloud_artifacts["cloud_coverage_model"],
        os.path.join(args.model_dir, "cloud_coverage_model.joblib"),
    )
    joblib.dump(
        cloud_artifacts["xgb_cloud_model"],
        os.path.join(args.model_dir, "xgb_cloud_model.joblib"),
    )

    with open(os.path.join(args.model_dir, "top_8_features.json"), "w") as f:
        json.dump(top_8_cols, f, indent=2)

    tonight_outlook.to_csv(
        os.path.join(args.output_dir, "tonight_stargazing_forecast.csv"), index=False
    )
    cloud_artifacts["coverage_results"].to_csv(
        os.path.join(args.output_dir, "cloud_coverage_predictions.csv"), index=False
    )
    cloud_artifacts["xgb_results"].to_csv(
        os.path.join(args.output_dir, "xgb_cloud_predictions.csv"), index=False
    )

    logger.info("Models saved to %s and outputs saved to %s", args.model_dir, args.output_dir)


if __name__ == "__main__":
    main()

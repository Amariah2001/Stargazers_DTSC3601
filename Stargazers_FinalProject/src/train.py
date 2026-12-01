# src/train.py
import argparse
import glob
import json
import os
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def normalize_weather_records(records):
    df = pd.json_normalize(records)
    if "weather" in df.columns:
        first_weather = df["weather"].apply(
            lambda w: w[0] if isinstance(w, list) and len(w) > 0 else {}
        )
        weather_df = pd.json_normalize(first_weather).add_prefix("weather.0.")
        df = pd.concat([df.drop(columns=["weather"]), weather_df], axis=1)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # 1. Hyperparameters passed from the Estimator
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=5)

    # 2. SageMaker environment variables for data and model paths
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--test", type=str, default=os.environ.get("SM_CHANNEL_TEST"))

    args, _ = parser.parse_known_args()

    # 3. Load JSON records and call normalize_weather_records()
    json_files = glob.glob(os.path.join(args.train, "**", "*.json"), recursive=True)
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {args.train}")

    records = []
    for f in json_files:
        with open(f, "r") as fp:
            data = json.load(fp)
        if isinstance(data, list):
            records.extend(data)
        else:
            records.append(data)

    full_df = normalize_weather_records(records)

    # 4. Derive target & select top-8 meteorological features (excluding clouds.all to prevent leakage)
    cloud_col = "clouds.all" if "clouds.all" in full_df.columns else "clouds"
    TARGET_COL = "is_clear_sky"
    full_df[TARGET_COL] = (full_df[cloud_col] <= 20).astype(int)

    TOP_8_FEATURES = [
        "main.temp",
        "main.feels_like",
        "main.pressure",
        "main.humidity",
        "visibility",
        "wind.speed",
        "wind.deg",
        "weather.0.id",
    ]
    feature_cols = [c for c in TOP_8_FEATURES if c in full_df.columns]

    # Fallback if your JSON uses flat column names instead of dotted OpenWeather names
    if not feature_cols:
        feature_cols = [
            c for c in full_df.select_dtypes(include=["number", "bool"]).columns
            if c not in {TARGET_COL, cloud_col}
        ][:8]

    X = full_df[feature_cols].fillna(0)
    y = full_df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 5. Train model
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=42,
    )
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Validation Accuracy: {acc:.4f}")
    print(f"validation:accuracy={acc:.4f};")

    # 6. Package model + exact feature list + timestamp to match inference.py
    artifact = {
        "model": model,
        "features": feature_cols,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(artifact, os.path.join(args.model_dir, "rf_cloud_top8.joblib"))
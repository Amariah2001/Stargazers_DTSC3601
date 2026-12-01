import json
import os

import joblib
import numpy as np
import pandas as pd


def model_fn(model_dir):
    """Load the 6-hour ahead stargazing model and its top 8 feature names."""
    model = joblib.load(os.path.join(model_dir, "ahead_stargaze_model.joblib"))
    with open(os.path.join(model_dir, "top_8_features.json"), "r") as f:
        features = json.load(f)
    return {"model": model, "features": features}


def normalize_weather_records(records):
    """Flatten JSON records and unpack the first element of OpenWeather's 'weather' list."""
    df = pd.json_normalize(records)
    if "weather" in df.columns:
        first_weather = df["weather"].apply(
            lambda w: w[0] if isinstance(w, list) and len(w) > 0 else {}
        )
        weather_df = pd.json_normalize(first_weather).add_prefix("weather.")
        df = pd.concat([df.drop(columns=["weather"]), weather_df], axis=1)
    return df


def engineer_change_features(df):
    """Compute 3-hour rate-of-change features if sequential hourly rows are provided."""
    work_df = df.copy()
    if "dt" in work_df.columns and len(work_df) > 1:
        work_df = work_df.sort_values("dt").reset_index(drop=True)

    for col in ["pressure", "humidity", "temp", "clouds"]:
        change_col = f"{col}_3h_change"
        if change_col not in work_df.columns and col in work_df.columns:
            # Computes diff(3) when >=4 sequential hourly rows are sent; otherwise 0.0
            work_df[change_col] = work_df[col].diff(3).fillna(0.0)
    return work_df


def input_fn(request_body, content_type="application/json"):
    """Parse incoming JSON request body into a normalized DataFrame."""
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")

    payload = json.loads(request_body)
    records = payload if isinstance(payload, list) else [payload]
    df = normalize_weather_records(records)
    return engineer_change_features(df)


def predict_fn(input_df, artifact):
    """Align features, run inference, and return 0-100 stargazing scores."""
    model = artifact["model"]
    features = artifact["features"]

    # Fill any missing columns with 0 and enforce exact training column order
    aligned = input_df.reindex(columns=features, fill_value=0.0)
    raw_preds = model.predict(aligned)
    scores = np.round(np.clip(raw_preds, 0, 100), 1).tolist()

    return {
        "predicted_stargaze_score": scores,
        "features_used": features,
    }


def output_fn(prediction, accept="application/json"):
    """Serialize prediction dictionary as JSON."""
    if accept != "application/json":
        raise ValueError(f"Unsupported accept type: {accept}")
    return json.dumps(prediction), accept
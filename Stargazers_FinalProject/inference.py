import os
import json
import joblib
import pandas as pd

def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "rf_cloud_top8.joblib"))

def input_fn(request_body, content_type="application/json"):
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    payload = json.loads(request_body)
    records = payload if isinstance(payload, list) else [payload]
    return pd.json_normalize(records)

def predict_fn(input_df, artifact):
    model = artifact["model"]
    features = artifact["features"]
    
    # Fill any missing columns with 0 and enforce exact training column order
    aligned = input_df.reindex(columns=features, fill_value=0)
    preds = model.predict(aligned).tolist()
    
    return {
        "predicted_clouds": preds,
        "features_used": features,
        "trained_at": artifact.get("trained_at")
    }

def output_fn(prediction, accept="application/json"):
    return json.dumps(prediction), accept

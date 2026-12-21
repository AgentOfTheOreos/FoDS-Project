"""Load frozen results and replay a forecast without access to its outcome."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import PROJECT_ROOT, load_hourly_data
from features import (
    CALENDAR_FEATURES,
    HISTORICAL_FEATURES,
    build_replay_features,
    transform_features,
)
from models import (
    predict_saved_regression,
    predict_seasonal_baseline,
    predictive_uncertainty,
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
METHOD_LABELS = {
    "seasonal_baseline": "Seasonal baseline",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "poisson": "Poisson",
    "bayesian": "Bayesian linear",
}


def load_dashboard_data(output_dir: Path = OUTPUT_DIR) -> dict:
    """Load saved artifacts. This function never fits a model."""
    def read_json(name: str) -> dict:
        return json.loads((output_dir / name).read_text(encoding="utf-8"))

    def read_csv(name: str, **kwargs) -> pd.DataFrame:
        return pd.read_csv(output_dir / name, **kwargs)

    config = read_json("config.json")
    artifacts = read_json("models.json")
    by_id = {model["model_id"]: model for model in artifacts["models"]}
    models = {
        method: by_id[model_id]
        for method, model_id in config["selected_model_ids"].items()
    }
    return {
        "config": config,
        "models": models,
        "preprocessor": read_json("preprocessor.json"),
        "hourly": load_hourly_data(),
        "predictions": read_csv("predictions.csv", parse_dates=["timestamp"]),
        "metrics": read_csv("metrics.csv"),
        "validation": read_csv("validation_results.csv"),
        "audit": read_csv("data_audit.csv"),
        "distribution": read_csv("count_distribution.csv"),
        "distribution_config": read_json("count_distribution_config.json"),
        "lasso": read_csv("lasso_coefficients.csv"),
        "history": read_csv("history_experiment_summary.csv"),
        "coverage": read_csv("interval_coverage.csv", dtype={"group_value": str}),
        "largest_errors": read_csv("largest_errors.csv", parse_dates=["timestamp"]),
        "residuals": read_csv("residuals_by_hour.csv"),
        "timings": read_csv("fit_timings.csv"),
    }


def forecast_hour(
    hourly: pd.DataFrame,
    timestamp: pd.Timestamp,
    calendar: dict[str, int],
    preprocessor: dict,
    model: dict,
) -> dict:
    """Build inputs from earlier hours and apply a frozen model without an outcome."""
    raw = build_replay_features(
        hourly, timestamp, calendar["holiday"], calendar["workingday"]
    )
    prepared = transform_features(raw, preprocessor)
    method = model["method"]
    if method == "seasonal_baseline":
        mean = predict_seasonal_baseline(raw, model).to_numpy(dtype=float)
    else:
        mean = predict_saved_regression(model, prepared)
    point = float(np.maximum(mean[0], 0)) if method in {"ridge", "lasso", "bayesian"} else float(mean[0])
    uncertainty = predictive_uncertainty(model, prepared, mean)
    return {
        "raw": raw.iloc[0].to_dict(),
        "raw_mean": float(mean[0]),
        "forecast": point,
        "uncertainty": {
            key: float(values[0]) if np.isfinite(values[0]) else None
            for key, values in uncertainty.items()
        },
        "model_id": model["model_id"],
    }


def input_details(result: dict, method: str, preprocessor: dict) -> pd.DataFrame:
    """Describe the raw inputs and replacements actually used by the selected method."""
    raw = result["raw"]
    rows = []
    calendar = ["hour", "workingday"] if method == "seasonal_baseline" else CALENDAR_FEATURES
    for name in calendar:
        rows.append({
            "Input": name, "Raw value": raw[name], "Source": "Target calendar",
            "Missing": False, "Value before scaling": raw[name],
        })
    if method != "seasonal_baseline":
        timestamp = pd.Timestamp(raw["timestamp"])
        for name in HISTORICAL_FEATURES:
            missing = bool(raw[f"missing_{name}"])
            if name == "previous_24h_mean_count":
                source = f"{timestamp - pd.Timedelta(hours=24)} to {timestamp - pd.Timedelta(hours=1)}"
            else:
                offset = 24 if name == "previous_day_count" else 168 if name == "previous_week_count" else 1
                source = str(timestamp - pd.Timedelta(hours=offset))
            value = None if missing else raw[name]
            replacement = preprocessor["training_medians"][name] if missing else value
            rows.append({
                "Input": name, "Raw value": value, "Source": source,
                "Missing": missing, "Value before scaling": replacement,
            })
            rows.append({
                "Input": f"missing_{name}", "Raw value": int(missing),
                "Source": "History availability", "Missing": False,
                "Value before scaling": int(missing),
            })
    return pd.DataFrame(rows)

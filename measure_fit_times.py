"""Measure one fit of each frozen configuration using prepared training data."""

from __future__ import annotations

import json
from time import perf_counter

import pandas as pd

from data import PROJECT_ROOT
from models import fit_regression_candidate, fit_seasonal_baseline

OUTPUT_DIR = PROJECT_ROOT / "outputs"


def write_fit_timings() -> pd.DataFrame:
    """Measure fitting only, excluding preprocessing, search and scoring."""
    config = json.loads((OUTPUT_DIR / "config.json").read_text(encoding="utf-8"))
    artifacts = json.loads((OUTPUT_DIR / "models.json").read_text(encoding="utf-8"))
    preprocessor = json.loads((OUTPUT_DIR / "preprocessor.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(OUTPUT_DIR / "raw_features.csv")
    prepared = pd.read_csv(OUTPUT_DIR / "prepared_features.csv")
    training = raw["period"].eq("training")
    if not raw["source_row"].equals(prepared["source_row"]):
        raise ValueError("Raw and prepared rows are not aligned.")
    names = list(preprocessor["feature_names"])
    x_train = prepared.loc[training, names]
    y_train = raw.loc[training, "target_count"]
    models = {model["model_id"]: model for model in artifacts["models"]}
    rows = []
    for method, model_id in config["selected_model_ids"].items():
        model = models[model_id]
        start = perf_counter()
        if method == "seasonal_baseline":
            fit_seasonal_baseline(raw.loc[training])
        else:
            fit_regression_candidate(
                method, x_train, y_train,
                {**model["parameters"], "model_id": model_id}, names,
            )
        elapsed = perf_counter() - start
        rows.append({
            "model_id": model_id, "method": method, "fit_seconds": elapsed,
            "scope": "One fit on prepared training data; excludes preprocessing, search and scoring.",
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "fit_timings.csv", index=False)
    return result


if __name__ == "__main__":
    print(write_fit_timings().to_string(index=False))

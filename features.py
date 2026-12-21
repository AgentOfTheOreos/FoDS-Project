"""Construct leakage-safe raw forecast inputs from completed hourly records.

This module only builds raw inputs and provenance. Training-only imputation,
categorical encoding, scaling, and model fitting belong in later steps.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from data import DEFAULT_DATA_PATH, PROJECT_ROOT, load_hourly_data


DEFAULT_FEATURES_PATH = PROJECT_ROOT / "outputs" / "raw_features.csv"
DEFAULT_PREPARED_PATH = PROJECT_ROOT / "outputs" / "prepared_features.csv"
DEFAULT_PREPROCESSOR_PATH = PROJECT_ROOT / "outputs" / "preprocessor.json"

CALENDAR_FEATURES = ["hour", "weekday", "month", "holiday", "workingday"]
HISTORICAL_FEATURES = [
    "previous_hour_count",
    "previous_day_count",
    "previous_week_count",
    "previous_24h_mean_count",
    "previous_hour_temp",
    "previous_hour_humidity",
    "previous_hour_windspeed",
]
MISSING_FLAG_FEATURES = [f"missing_{name}" for name in HISTORICAL_FEATURES]
MODEL_INPUT_COLUMNS = CALENDAR_FEATURES + HISTORICAL_FEATURES + MISSING_FLAG_FEATURES

TARGET_METADATA_COLUMNS = ["timestamp", "period", "source_row", "target_count"]
PROVENANCE_COLUMNS = [
    "previous_hour_count_source_timestamp",
    "previous_day_count_source_timestamp",
    "previous_week_count_source_timestamp",
    "previous_24h_source_start_timestamp",
    "previous_24h_source_end_timestamp",
    "previous_hour_temp_source_timestamp",
    "previous_hour_humidity_source_timestamp",
    "previous_hour_windspeed_source_timestamp",
]

REQUIRED_INPUT_COLUMNS = {
    "timestamp",
    "period",
    "source_row",
    "target_count",
    "excluded",
    "holiday",
    "workingday",
    "temp",
    "hum",
    "windspeed",
}


def _timestamp_text(value: pd.Timestamp | None) -> str:
    """Format a timestamp for readable source provenance, or return blank."""
    return "" if value is None else value.isoformat(sep=" ")


def _finite_number(value: object) -> float | None:
    """Return a finite float, or None when the source value is unavailable."""
    if pd.isna(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _calendar_binary(value: object, column: str, timestamp: pd.Timestamp) -> int:
    number = _finite_number(value)
    if number not in (0.0, 1.0):
        raise ValueError(
            f"Expected {column} to be 0 or 1 at {timestamp}; received {value!r}."
        )
    return int(number)


def _build_hour_inputs(
    target_time: pd.Timestamp,
    holiday: object,
    workingday: object,
    source_by_time: dict[pd.Timestamp, dict[str, object]],
) -> dict[str, object]:
    """Build predictors from calendar values and completed-hour observations."""
    previous_hour_time = target_time - pd.Timedelta(hours=1)
    previous_day_time = target_time - pd.Timedelta(hours=24)
    previous_week_time = target_time - pd.Timedelta(hours=168)

    previous_hour = source_by_time.get(previous_hour_time)
    previous_day = source_by_time.get(previous_day_time)
    previous_week = source_by_time.get(previous_week_time)

    row: dict[str, object] = {
        "hour": int(target_time.hour),
        # The dataset convention is Sunday=0 through Saturday=6.
        "weekday": int((target_time.day_of_week + 1) % 7),
        "month": int(target_time.month),
        "holiday": _calendar_binary(holiday, "holiday", target_time),
        "workingday": _calendar_binary(
            workingday, "workingday", target_time
        ),
        "previous_hour_count": (
            _finite_number(previous_hour["target_count"])
            if previous_hour is not None
            else None
        ),
        "previous_day_count": (
            _finite_number(previous_day["target_count"])
            if previous_day is not None
            else None
        ),
        "previous_week_count": (
            _finite_number(previous_week["target_count"])
            if previous_week is not None
            else None
        ),
        "previous_hour_count_source_timestamp": _timestamp_text(
            previous_hour_time if previous_hour is not None else None
        ),
        "previous_day_count_source_timestamp": _timestamp_text(
            previous_day_time if previous_day is not None else None
        ),
        "previous_week_count_source_timestamp": _timestamp_text(
            previous_week_time if previous_week is not None else None
        ),
    }

    # Exactly 24 completed hours: t-24 through t-1, inclusive.
    window_times = pd.date_range(
        end=previous_hour_time, periods=24, freq="h"
    )
    window_sources = [source_by_time.get(source_time) for source_time in window_times]
    window_counts = [
        _finite_number(source["target_count"]) if source is not None else None
        for source in window_sources
    ]
    complete_window = all(value is not None for value in window_counts)
    row["previous_24h_mean_count"] = (
        sum(value for value in window_counts if value is not None) / 24
        if complete_window
        else None
    )
    row["previous_24h_source_start_timestamp"] = _timestamp_text(window_times[0])
    row["previous_24h_source_end_timestamp"] = _timestamp_text(window_times[-1])

    # Weather for the target hour is unavailable at issue time; use only t-1.
    for feature_name, source_column in (
        ("previous_hour_temp", "temp"),
        ("previous_hour_humidity", "hum"),
        ("previous_hour_windspeed", "windspeed"),
    ):
        source_value = (
            _finite_number(previous_hour[source_column])
            if previous_hour is not None
            else None
        )
        row[feature_name] = source_value
        row[f"{feature_name}_source_timestamp"] = _timestamp_text(
            previous_hour_time if previous_hour is not None else None
        )

    for feature_name in HISTORICAL_FEATURES:
        row[f"missing_{feature_name}"] = row[feature_name] is None
    return row


def build_replay_features(
    hourly: pd.DataFrame,
    target_time: pd.Timestamp,
    holiday: int,
    workingday: int,
) -> pd.DataFrame:
    """Build one input row without reading the target hour's outcome or weather."""
    target_time = pd.Timestamp(target_time)
    history = hourly.loc[
        (~hourly["excluded"])
        & hourly["timestamp"].ge(target_time - pd.Timedelta(hours=168))
        & hourly["timestamp"].lt(target_time)
    ].copy()
    if history["timestamp"].duplicated().any():
        raise ValueError("Replay history contains duplicate timestamps.")
    sources = history.set_index("timestamp").to_dict(orient="index")
    inputs = _build_hour_inputs(target_time, holiday, workingday, sources)
    metadata = {
        "timestamp": target_time, "period": "test",
        "source_row": None, "target_count": None,
    }
    return pd.DataFrame([{**metadata, **inputs}])


def build_raw_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Build one raw input row per usable observed target hour.

    Historical values are looked up by their exact timestamps. All 24 timestamps
    are required for the previous-24-hour mean. Missing values remain NaN and get
    an explicit missing flag; no imputation is learned here.

    The target count is retained as label metadata for later evaluation, but is
    not included in ``MODEL_INPUT_COLUMNS``.
    """
    missing_columns = REQUIRED_INPUT_COLUMNS - set(hourly.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Hourly data is missing required column(s): {missing}")

    usable = hourly.loc[
        (~hourly["excluded"])
        & hourly["timestamp"].notna()
        & hourly["period"].isin(["training", "validation", "test"])
    ].copy()
    usable = usable.sort_values("timestamp")

    # data.py excludes every row at a duplicated timestamp; keep this invariant
    # explicit so an ambiguous source can never be chosen silently.
    if usable["timestamp"].duplicated().any():
        raise ValueError("Usable history contains duplicate timestamps after data audit.")

    source_by_time = usable.set_index("timestamp").to_dict(orient="index")
    result_rows: list[dict[str, object]] = []
    for _, target in usable.iterrows():
        target_time = target["timestamp"]
        row = {
            "timestamp": target_time,
            "period": target["period"],
            "source_row": int(target["source_row"]),
            "target_count": int(target["target_count"]),
        }
        row.update(_build_hour_inputs(
            target_time, target["holiday"], target["workingday"], source_by_time
        ))
        result_rows.append(row)

    columns = TARGET_METADATA_COLUMNS + MODEL_INPUT_COLUMNS + PROVENANCE_COLUMNS
    return pd.DataFrame(result_rows, columns=columns)


def fit_preprocessor(raw_features: pd.DataFrame) -> dict[str, object]:
    """Learn imputation, category, and scaling parameters from training rows only."""
    missing_columns = set(MODEL_INPUT_COLUMNS + ["period"]) - set(raw_features.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Raw feature table is missing required column(s): {missing}")

    training = raw_features.loc[raw_features["period"].eq("training")]
    if training.empty:
        raise ValueError("Cannot fit preprocessing: there are no training rows.")

    medians: dict[str, float] = {}
    means: dict[str, float] = {}
    scales: dict[str, float] = {}

    for feature_name in HISTORICAL_FEATURES:
        training_values = pd.to_numeric(training[feature_name], errors="coerce")
        median = training_values.median()
        if pd.isna(median):
            raise ValueError(
                f"Cannot impute {feature_name}: it has no available training values."
            )
        medians[feature_name] = float(median)

        filled_training = training_values.fillna(medians[feature_name])
        mean = float(filled_training.mean())
        scale = float(filled_training.std(ddof=0))
        # A constant column is centered but not divided by zero.
        if not math.isfinite(scale) or scale == 0.0:
            scale = 1.0
        means[feature_name] = mean
        scales[feature_name] = scale

    categorical_values: dict[str, list[int]] = {}
    for column in ("hour", "weekday", "month"):
        values = pd.to_numeric(training[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"Training calendar feature {column} contains missing values.")
        categorical_values[column] = sorted({int(value) for value in values})

    feature_names: list[str] = []
    for column, categories in categorical_values.items():
        feature_names.extend(f"{column}={value:02d}" for value in categories)
    feature_names.extend(["holiday", "workingday"])
    feature_names.extend(HISTORICAL_FEATURES)
    feature_names.extend(MISSING_FLAG_FEATURES)

    return {
        "format_version": 1,
        "training_row_count": int(len(training)),
        "categorical_columns": ["hour", "weekday", "month"],
        "categorical_values": categorical_values,
        "numeric_columns": HISTORICAL_FEATURES,
        "training_medians": medians,
        "training_means": means,
        "training_scales": scales,
        "binary_columns": ["holiday", "workingday"] + MISSING_FLAG_FEATURES,
        "feature_names": feature_names,
        "unknown_category_rule": "Encode all known categories as zero for an unseen value.",
        "constant_numeric_rule": "Use scale 1.0 when a training feature has zero standard deviation.",
        "imputation_rule": "Use each historical feature's training-period median; retain its missing flag.",
        "scaling_rule": "Center and scale historical numeric inputs using training mean and population standard deviation.",
    }


def transform_features(
    raw_features: pd.DataFrame, preprocessor: dict[str, object]
) -> pd.DataFrame:
    """Apply a saved training-only preprocessor without refitting any values."""
    categorical_columns = list(preprocessor["categorical_columns"])
    categorical_values = preprocessor["categorical_values"]
    medians = preprocessor["training_medians"]
    means = preprocessor["training_means"]
    scales = preprocessor["training_scales"]
    feature_names = list(preprocessor["feature_names"])

    required = set(
        TARGET_METADATA_COLUMNS
        + MODEL_INPUT_COLUMNS
        + PROVENANCE_COLUMNS
    )
    missing_columns = required - set(raw_features.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Raw feature table is missing required column(s): {missing}")

    matrix = pd.DataFrame(index=raw_features.index)

    # Fit category levels on training data, then keep this exact column order.
    for column in categorical_columns:
        known_values = categorical_values[column]
        values = pd.to_numeric(raw_features[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"Calendar feature {column} contains missing values.")
        for category in known_values:
            name = f"{column}={int(category):02d}"
            matrix[name] = values.eq(category).astype("int8")

    for column in ("holiday", "workingday"):
        values = pd.to_numeric(raw_features[column], errors="coerce")
        if values.isna().any() or not values.isin([0, 1]).all():
            raise ValueError(f"Binary calendar feature {column} must contain only 0 and 1.")
        matrix[column] = values.astype("int8")

    for feature_name in HISTORICAL_FEATURES:
        values = pd.to_numeric(raw_features[feature_name], errors="coerce")
        missing_column = f"missing_{feature_name}"
        flags = raw_features[missing_column].astype("boolean")
        if flags.isna().any():
            raise ValueError(f"Missingness flag {missing_column} contains null values.")
        if not flags.astype(bool).equals(values.isna()):
            raise ValueError(
                f"{missing_column} does not match missing values in {feature_name}."
            )
        filled = values.fillna(float(medians[feature_name]))
        matrix[feature_name] = (
            filled - float(means[feature_name])
        ) / float(scales[feature_name])
        matrix[missing_column] = flags.astype("int8")

    matrix = matrix.reindex(columns=feature_names)
    metadata = raw_features[TARGET_METADATA_COLUMNS].copy()
    return pd.concat([metadata, matrix], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construct raw, timestamp-safe forecast inputs."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATA_PATH, help="Path to hour.csv")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_FEATURES_PATH, help="Where to write raw_features.csv"
    )
    parser.add_argument(
        "--prepared-output",
        type=Path,
        default=DEFAULT_PREPARED_PATH,
        help="Where to write the transformed model-input table",
    )
    parser.add_argument(
        "--preprocessor-output",
        type=Path,
        default=DEFAULT_PREPROCESSOR_PATH,
        help="Where to save training-only preprocessing parameters",
    )
    args = parser.parse_args()

    hourly = load_hourly_data(args.csv)
    features = build_raw_features(hourly)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False)

    preprocessor = fit_preprocessor(features)
    prepared = transform_features(features, preprocessor)
    args.prepared_output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(args.prepared_output, index=False)
    args.preprocessor_output.parent.mkdir(parents=True, exist_ok=True)
    args.preprocessor_output.write_text(
        json.dumps(preprocessor, indent=2), encoding="utf-8"
    )

    print(f"Built raw inputs for {len(features):,} usable observed target hours.")
    print(f"Wrote feature table to: {args.output}")
    print(f"Wrote prepared model inputs to: {args.prepared_output}")
    print(f"Saved training-only preprocessing parameters to: {args.preprocessor_output}")
    print(f"Encoded model input columns: {len(preprocessor['feature_names'])}")
    print("Missing historical inputs:")
    for feature_name in HISTORICAL_FEATURES:
        count = int(features[f"missing_{feature_name}"].sum())
        print(f"  {feature_name}: {count:,}")


if __name__ == "__main__":
    main()

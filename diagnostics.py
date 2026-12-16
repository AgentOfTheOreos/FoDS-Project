"""Saved analyses for model behaviour and final forecast errors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from data import PROJECT_ROOT
from models import (
    RIDGE_ALPHAS,
    predict_saved_regression,
    predict_seasonal_baseline,
    predictive_uncertainty,
    score_point_forecasts,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs"
RAW_FEATURES_PATH = OUTPUT_DIR / "raw_features.csv"
PREPARED_FEATURES_PATH = OUTPUT_DIR / "prepared_features.csv"
PREPROCESSOR_PATH = OUTPUT_DIR / "preprocessor.json"
MODELS_PATH = OUTPUT_DIR / "models.json"
CONFIG_PATH = OUTPUT_DIR / "config.json"
VALIDATION_RESULTS_PATH = OUTPUT_DIR / "validation_results.csv"
VALIDATION_PREDICTIONS_PATH = OUTPUT_DIR / "validation_predictions.csv"


def _tag(value: float) -> str:
    return format(float(value), ".8g").replace("-", "m").replace(".", "p")


def lasso_coefficient_table(
    artifacts: dict[str, object], selected_model_id: str
) -> pd.DataFrame:
    """Produce a named coefficient path, including each model's separate intercept."""
    rows: list[dict[str, object]] = []
    for model in artifacts["models"]:
        if model.get("method") != "lasso":
            continue
        model_id = str(model["model_id"])
        rows.append(
            {
                "model_id": model_id,
                "alpha": model["parameters"]["alpha"],
                "feature_name": "intercept",
                "coefficient": model["intercept"],
                "is_intercept": True,
                "is_selected": model_id == selected_model_id,
            }
        )
        for name, coefficient in zip(
            model["feature_names"], model["coefficients"], strict=True
        ):
            rows.append(
                {
                    "model_id": model_id,
                    "alpha": model["parameters"]["alpha"],
                    "feature_name": name,
                    "coefficient": coefficient,
                    "is_intercept": False,
                    "is_selected": model_id == selected_model_id,
                }
            )
    return pd.DataFrame(rows)


def count_distribution_table(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Bin training and validation rental counts with shared training-derived bins."""
    training = raw.loc[raw["period"].eq("training"), "target_count"].astype(int)
    validation = raw.loc[raw["period"].eq("validation"), "target_count"].astype(int)
    if training.empty or validation.empty:
        raise ValueError("Training and validation counts are needed for the distribution analysis.")

    bin_width = 100
    training_max = int(training.max())
    last_regular_bin = training_max // bin_width
    overflow_lower = (last_regular_bin + 1) * bin_width
    regular_labels = [
        f"{index * bin_width}-{(index + 1) * bin_width - 1}"
        for index in range(last_regular_bin + 1)
    ]
    labels = regular_labels + [f"{overflow_lower}+"]

    def bin_indices(values: pd.Series) -> np.ndarray:
        counts = values.to_numpy(dtype=int)
        regular = counts // bin_width
        overflow_index = len(regular_labels)
        return np.where(counts >= overflow_lower, overflow_index, regular).astype(int)

    train_indices = bin_indices(training)
    validation_indices = bin_indices(validation)
    training_counts = np.bincount(train_indices, minlength=len(labels))
    validation_counts = np.bincount(validation_indices, minlength=len(labels))
    training_proportions = training_counts / len(training)
    validation_proportions = validation_counts / len(validation)
    differences = np.abs(training_proportions - validation_proportions)
    total_variation = float(0.5 * differences.sum())

    rows = []
    for index, label in enumerate(labels):
        is_overflow = index == len(regular_labels)
        lower = overflow_lower if is_overflow else index * bin_width
        upper = None if is_overflow else (index + 1) * bin_width - 1
        rows.append(
            {
                "bin_label": label,
                "lower_bound_inclusive": lower,
                "upper_bound_inclusive": upper,
                "training_count": int(training_counts[index]),
                "training_proportion": float(training_proportions[index]),
                "validation_count": int(validation_counts[index]),
                "validation_proportion": float(validation_proportions[index]),
                "absolute_proportion_difference": float(differences[index]),
                "binned_total_variation_distance": total_variation,
            }
        )

    config = {
        "binning_rule": "Integer counts use width-100 bins beginning at zero.",
        "bin_width": bin_width,
        "training_max_count": training_max,
        "overflow_lower_bound": overflow_lower,
        "labels": labels,
        "training_hours": int(len(training)),
        "validation_hours": int(len(validation)),
        "binned_total_variation_distance": total_variation,
    }
    return pd.DataFrame(rows), config


def ridge_history_experiment(
    raw: pd.DataFrame, prepared: pd.DataFrame, feature_names: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tune calendar-only and full-input Ridge separately on validation MAE."""
    train_mask = raw["period"].eq("training")
    validation_mask = raw["period"].eq("validation")
    calendar_columns = [
        name
        for name in feature_names
        if name.startswith(("hour=", "weekday=", "month="))
    ] + ["holiday", "workingday"]
    if not calendar_columns:
        raise ValueError("The saved preprocessing file has no calendar input columns.")

    y_train = pd.to_numeric(raw.loc[train_mask, "target_count"], errors="raise")
    y_validation = pd.to_numeric(raw.loc[validation_mask, "target_count"], errors="raise")
    candidate_rows: list[dict[str, object]] = []
    best_by_set: dict[str, dict[str, object]] = {}

    for input_set, columns in (
        ("calendar_only", calendar_columns),
        ("full_required_inputs", feature_names),
    ):
        x_train = prepared.loc[train_mask, columns].to_numpy(dtype=float)
        x_validation = prepared.loc[validation_mask, columns].to_numpy(dtype=float)
        candidates: list[dict[str, object]] = []
        for order, alpha in enumerate(RIDGE_ALPHAS):
            estimator = Ridge(alpha=float(alpha), fit_intercept=True)
            estimator.fit(x_train, y_train.to_numpy(dtype=float))
            raw_mean = estimator.predict(x_validation)
            forecast = np.maximum(raw_mean, 0.0)
            scores = score_point_forecasts(
                y_validation.reset_index(drop=True),
                pd.Series(forecast),
            )
            candidate = {
                "model_id": f"ridge_history_{input_set}_alpha_{_tag(alpha)}",
                "experiment_name": "ridge_history_experiment",
                "method": "ridge_history",
                "input_set": input_set,
                "candidate_order": order,
                "alpha": float(alpha),
                "n_training": int(train_mask.sum()),
                "n_validation": scores["n"],
                "validation_mae": scores["mae"],
                "validation_rmse": scores["rmse"],
                "selected_within_method": False,
                "is_default": False,
            }
            candidate_rows.append(candidate)
            candidates.append(candidate)

        selected = min(
            candidates,
            key=lambda row: (float(row["validation_mae"]), int(row["candidate_order"])),
        )
        selected["selected_within_method"] = True
        best_by_set[input_set] = selected

    calendar_mae = float(best_by_set["calendar_only"]["validation_mae"])
    full_mae = float(best_by_set["full_required_inputs"]["validation_mae"])
    difference = calendar_mae - full_mae
    summary_rows = []
    descriptions = {
        "calendar_only": "Target hour, weekday, month, holiday, and working-day status.",
        "full_required_inputs": (
            "Calendar inputs plus three count lags, the previous-24-hour mean, "
            "previous-hour weather, and seven missing-history flags."
        ),
    }
    for input_set in ("calendar_only", "full_required_inputs"):
        chosen = best_by_set[input_set]
        summary_rows.append(
            {
                "input_set": input_set,
                "selected_alpha": chosen["alpha"],
                "n_validation": chosen["n_validation"],
                "validation_mae": chosen["validation_mae"],
                "calendar_only_mae_minus_full_mae": difference,
                "input_description": descriptions[input_set],
            }
        )
    return pd.DataFrame(candidate_rows), pd.DataFrame(summary_rows)


def _test_prediction_rows(
    raw: pd.DataFrame,
    prepared: pd.DataFrame,
    models: dict[str, object],
    config: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score only the frozen validation-selected models on the final test period."""
    test_mask = raw["period"].eq("test")
    raw_test = raw.loc[test_mask].copy()
    if raw_test.empty:
        raise ValueError("The test period contains no observed target hours.")

    feature_names = list(models["model_input_columns"])
    test_x = prepared.loc[test_mask, feature_names]
    artifacts_by_id = {model["model_id"]: model for model in models["models"]}
    rows: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []

    for method, model_id in config["selected_model_ids"].items():
        model = artifacts_by_id[model_id]
        if method == "seasonal_baseline":
            raw_mean = predict_seasonal_baseline(raw_test, model).to_numpy(dtype=float)
        else:
            raw_mean = predict_saved_regression(model, test_x)
        forecast = (
            np.maximum(raw_mean, 0.0)
            if method in {"ridge", "lasso", "bayesian"}
            else raw_mean
        )
        actual = pd.to_numeric(raw_test["target_count"], errors="raise")
        point_scores = score_point_forecasts(
            actual.reset_index(drop=True), pd.Series(forecast)
        )
        uncertainty = predictive_uncertainty(model, test_x, raw_mean, actual)

        prediction = raw_test[
            ["timestamp", "period", "source_row", "target_count", "hour", "workingday"]
        ].copy()
        prediction["model_id"] = model_id
        prediction["method"] = method
        prediction["raw_mean"] = raw_mean
        prediction["forecast"] = forecast
        prediction["residual"] = actual.to_numpy(dtype=float) - forecast
        prediction["absolute_error"] = prediction["residual"].abs()
        for column, values in uncertainty.items():
            prediction[column] = values
        rows.append(prediction)

        metric_rows.append(
            {
                "model_id": model_id,
                "method": method,
                "period": "test",
                "n": point_scores["n"],
                "mae": point_scores["mae"],
                "rmse": point_scores["rmse"],
                "mean_poisson_negative_log_probability": (
                    float(np.mean(uncertainty["poisson_negative_log_probability"]))
                    if method == "poisson"
                    else np.nan
                ),
            }
        )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(metric_rows)


def _test_interval_coverage(
    predictions: pd.DataFrame, model_ids: list[str]
) -> pd.DataFrame:
    """Compute test coverage and width by overall, hour, and working-day group."""
    rows: list[dict[str, object]] = []
    for model_id in model_ids:
        model_rows = predictions.loc[predictions["model_id"].eq(model_id)]
        if model_rows.empty:
            continue
        method = str(model_rows["method"].iloc[0])
        group_sets = [
            ("overall", [("all", model_rows)]),
            (
                "hour",
                [(str(hour), model_rows.loc[model_rows["hour"].eq(hour)]) for hour in range(24)],
            ),
            (
                "workingday",
                [
                    (str(value), model_rows.loc[model_rows["workingday"].eq(value)])
                    for value in (0, 1)
                ],
            ),
        ]
        for level, low_col, high_col, covered_col in (
            (0.80, "interval80_lower", "interval80_upper", "covered80"),
            (0.95, "interval95_lower", "interval95_upper", "covered95"),
        ):
            for group_type, groups in group_sets:
                for group_value, group in groups:
                    n = len(group)
                    rows.append(
                        {
                            "model_id": model_id,
                            "method": method,
                            "period": "test",
                            "nominal_level": level,
                            "group_type": group_type,
                            "group_value": group_value,
                            "n": n,
                            "observed_coverage": (
                                float(group[covered_col].mean()) if n else np.nan
                            ),
                            "nominal_coverage": level,
                            "mean_width_rentals": (
                                float((group[high_col] - group[low_col]).mean())
                                if n
                                else np.nan
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def run_post_selection_analyses(
    validation_results: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    saved: dict[str, object],
) -> pd.DataFrame:
    """Write required diagnostics, then evaluate frozen selected models on test."""
    raw = pd.read_csv(RAW_FEATURES_PATH, parse_dates=["timestamp"])
    prepared = pd.read_csv(PREPARED_FEATURES_PATH, parse_dates=["timestamp"])
    artifacts = saved["artifacts"]
    config = saved["config"]
    selected_ids = config["selected_model_ids"]

    # Lasso path: every named predictor coefficient and a separate intercept row.
    coefficient_table = lasso_coefficient_table(artifacts, selected_ids["lasso"])
    coefficient_table.to_csv(OUTPUT_DIR / "lasso_coefficients.csv", index=False)

    # Ridge history experiment; both variants are tuned independently on validation.
    preprocessor = json.loads(PREPROCESSOR_PATH.read_text(encoding="utf-8"))
    history_candidates, history_summary = ridge_history_experiment(
        raw, prepared, list(preprocessor["feature_names"])
    )
    history_summary.to_csv(OUTPUT_DIR / "history_experiment_summary.csv", index=False)

    # Count bins are set from training counts only, then reused on validation.
    count_table, count_config = count_distribution_table(raw)
    count_table.to_csv(OUTPUT_DIR / "count_distribution.csv", index=False)
    (OUTPUT_DIR / "count_distribution_config.json").write_text(
        json.dumps(count_config, indent=2), encoding="utf-8"
    )

    # Default and model settings are already frozen in config before test is read.
    test_predictions, test_metrics = _test_prediction_rows(
        raw, prepared, artifacts, config
    )
    test_predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    test_metrics.to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)

    selected_validation = validation_predictions.loc[
        validation_predictions["model_id"].isin(selected_ids.values())
    ].copy()
    combined_predictions = pd.concat(
        [selected_validation, test_predictions], ignore_index=True, sort=False
    )
    combined_predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

    # Metrics for the selected configurations on validation and final test.
    validation_metrics = validation_results.loc[
        validation_results["model_id"].isin(selected_ids.values())
    ].copy()
    validation_metrics = validation_metrics[
        validation_metrics.get("experiment_name", pd.Series("main_model_comparison", index=validation_metrics.index))
        .eq("main_model_comparison")
    ] if "experiment_name" in validation_metrics.columns else validation_metrics
    validation_metrics = validation_metrics.rename(
        columns={
            "validation_mae": "mae",
            "validation_rmse": "rmse",
            "validation_poisson_mean_nll": "mean_poisson_negative_log_probability",
        }
    )
    validation_metrics["period"] = "validation"
    metric_columns = [
        "model_id",
        "method",
        "period",
        "n_validation",
        "mae",
        "rmse",
        "mean_poisson_negative_log_probability",
    ]
    validation_metrics = validation_metrics.rename(columns={"n_validation": "n"})
    metric_columns = ["model_id", "method", "period", "n", "mae", "rmse", "mean_poisson_negative_log_probability"]
    metrics = pd.concat(
        [validation_metrics.reindex(columns=metric_columns), test_metrics.reindex(columns=metric_columns)],
        ignore_index=True,
    )
    metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    interval_coverage = _test_interval_coverage(
        test_predictions, [selected_ids["poisson"], selected_ids["bayesian"]]
    )
    interval_coverage.to_csv(OUTPUT_DIR / "interval_coverage.csv", index=False)
    poisson_test = test_metrics.loc[test_metrics["method"].eq("poisson")].copy()
    poisson_test = poisson_test.rename(
        columns={"mean_poisson_negative_log_probability": "mean_negative_log_probability"}
    )
    poisson_test.to_csv(OUTPUT_DIR / "probability_scores.csv", index=False)

    # Explainable error views for the validation-selected default only.
    default_id = str(config["default_model_id"])
    default_test = test_predictions.loc[test_predictions["model_id"].eq(default_id)].copy()
    largest_errors = default_test.sort_values(
        ["absolute_error", "timestamp"], ascending=[False, True], kind="mergesort"
    ).head(10)
    extra_details = [
        column
        for column in raw.columns
        if column == "timestamp" or column not in largest_errors.columns
    ]
    largest_errors = largest_errors.merge(
        raw[extra_details], on="timestamp", how="left", validate="one_to_one"
    )
    largest_errors.to_csv(OUTPUT_DIR / "largest_errors.csv", index=False)

    residual_rows = []
    for hour in range(24):
        group = default_test.loc[default_test["hour"].eq(hour), "residual"]
        residual_rows.append(
            {
                "model_id": default_id,
                "period": "test",
                "hour": hour,
                "n": int(len(group)),
                "mean_signed_residual": float(group.mean()) if len(group) else np.nan,
            }
        )
    pd.DataFrame(residual_rows).to_csv(
        OUTPUT_DIR / "residuals_by_hour.csv", index=False
    )

    # Append the diagnostic Ridge candidates to the common validation results file.
    validation_results = validation_results.copy()
    if "experiment_name" not in validation_results:
        validation_results["experiment_name"] = "main_model_comparison"
    if "input_set" not in validation_results:
        validation_results["input_set"] = "full_required_inputs"
    history_candidates = history_candidates.reindex(columns=validation_results.columns)
    combined_results = pd.concat(
        [validation_results, history_candidates], ignore_index=True, sort=False
    )
    combined_results.to_csv(VALIDATION_RESULTS_PATH, index=False)

    print("Saved Lasso coefficients, Ridge history experiment, and count-distribution analysis.")
    print(f"Saved frozen-model test forecasts and metrics for {len(test_predictions):,} rows.")
    print(f"Saved largest-error and residual-by-hour summaries for default model {default_id}.")
    print(f"Binned count total variation (training vs validation): {count_config['binned_total_variation_distance']:.4f}")
    return combined_results

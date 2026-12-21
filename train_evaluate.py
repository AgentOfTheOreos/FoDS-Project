"""Fit the required candidate models and select configurations on validation data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import PERIODS, PROJECT_ROOT
from models import (
    BAYESIAN_NOISE_VARIANCES,
    BAYESIAN_PRIOR_PRECISIONS,
    LASSO_ALPHAS,
    POISSON_ALPHAS,
    RIDGE_ALPHAS,
    fit_regression_candidate,
    fit_seasonal_baseline,
    predict_saved_regression,
    predict_seasonal_baseline,
    predictive_uncertainty,
    score_point_forecasts,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs"
RAW_FEATURES_PATH = OUTPUT_DIR / "raw_features.csv"
PREPARED_FEATURES_PATH = OUTPUT_DIR / "prepared_features.csv"
PREPROCESSOR_PATH = OUTPUT_DIR / "preprocessor.json"
VALIDATION_RESULTS_PATH = OUTPUT_DIR / "validation_results.csv"
VALIDATION_PREDICTIONS_PATH = OUTPUT_DIR / "validation_predictions.csv"
MODELS_PATH = OUTPUT_DIR / "models.json"
CONFIG_PATH = OUTPUT_DIR / "config.json"
VALIDATION_INTERVAL_COVERAGE_PATH = OUTPUT_DIR / "validation_interval_coverage.csv"
VALIDATION_PROBABILITY_SCORE_PATH = OUTPUT_DIR / "validation_probability_score.csv"

METHOD_ORDER = ["seasonal_baseline", "ridge", "lasso", "poisson", "bayesian"]


def _number_tag(value: float) -> str:
    """Make a compact, filesystem/JSON-safe tag for a numeric parameter."""
    return format(float(value), ".8g").replace("-", "m").replace(".", "p")


def _candidate_row(
    model: dict[str, object],
    method: str,
    order: int,
    params: dict[str, float],
    training_count: int,
    scores: dict[str, float],
) -> dict[str, object]:
    return {
        "model_id": model["model_id"],
        "method": method,
        "candidate_order": order,
        "alpha": params.get("alpha"),
        "prior_precision": params.get("prior_precision"),
        "noise_variance": params.get("noise_variance"),
        "n_training": training_count,
        "n_validation": scores["n"],
        "validation_mae": scores["mae"],
        "validation_rmse": scores["rmse"],
        "validation_poisson_mean_nll": scores.get("poisson_mean_nll"),
        "lasso_nonzero_predictor_coefficients": model.get(
            "nonzero_predictor_coefficients"
        ),
        "lasso_iterations": model.get("iterations"),
        "lasso_converged": model.get("converged"),
        "selected_within_method": False,
        "is_default": False,
    }


def _score_candidate(
    model: dict[str, object],
    method: str,
    validation_raw: pd.DataFrame,
    validation_x: pd.DataFrame,
) -> tuple[dict[str, object], pd.DataFrame]:
    if method == "seasonal_baseline":
        raw_mean = predict_seasonal_baseline(validation_raw, model).to_numpy(dtype=float)
    else:
        raw_mean = predict_saved_regression(model, validation_x)

    if method in {"ridge", "lasso", "bayesian"}:
        scored = np.maximum(raw_mean, 0.0)
    else:
        scored = raw_mean

    actual = pd.to_numeric(validation_raw["target_count"], errors="raise")
    scored_series = pd.Series(scored, index=validation_raw.index, name="forecast")
    scores = score_point_forecasts(actual, scored_series)
    uncertainty = predictive_uncertainty(model, validation_x, raw_mean, actual)
    if method == "poisson":
        scores["poisson_mean_nll"] = float(
            np.mean(uncertainty["poisson_negative_log_probability"])
        )

    prediction_rows = validation_raw[
        ["timestamp", "period", "source_row", "target_count", "hour", "workingday"]
    ].copy()
    prediction_rows["model_id"] = model["model_id"]
    prediction_rows["method"] = method
    prediction_rows["raw_mean"] = raw_mean
    prediction_rows["forecast"] = scored
    prediction_rows["residual"] = actual.to_numpy(dtype=float) - scored
    prediction_rows["absolute_error"] = prediction_rows["residual"].abs()
    for column, values in uncertainty.items():
        prediction_rows[column] = values
    return scores, prediction_rows


def summarize_interval_coverage(
    predictions: pd.DataFrame, selected_model_ids: list[str]
) -> pd.DataFrame:
    """Summarize coverage and mean width by overall, hour, and working-day group."""
    rows: list[dict[str, object]] = []
    for model_id in selected_model_ids:
        model_rows = predictions.loc[predictions["model_id"].eq(model_id)].copy()
        if model_rows.empty:
            continue
        method = str(model_rows["method"].iloc[0])
        if method not in {"poisson", "bayesian"}:
            continue

        group_sets = [
            ("overall", [("all", model_rows)]),
            (
                "hour",
                [
                    (str(hour), model_rows.loc[model_rows["hour"].eq(hour)])
                    for hour in range(24)
                ],
            ),
            (
                "workingday",
                [
                    (
                        str(workingday),
                        model_rows.loc[model_rows["workingday"].eq(workingday)],
                    )
                    for workingday in (0, 1)
                ],
            ),
        ]

        for nominal_level, lower_column, upper_column, covered_column in (
            (0.80, "interval80_lower", "interval80_upper", "covered80"),
            (0.95, "interval95_lower", "interval95_upper", "covered95"),
        ):
            for group_type, groups in group_sets:
                for group_value, group in groups:
                    n = int(len(group))
                    if n:
                        coverage = float(group[covered_column].mean())
                        mean_width = float(
                            (group[upper_column] - group[lower_column]).mean()
                        )
                    else:
                        coverage = np.nan
                        mean_width = np.nan
                    rows.append(
                        {
                            "model_id": model_id,
                            "method": method,
                            "nominal_level": nominal_level,
                            "group_type": group_type,
                            "group_value": group_value,
                            "n": n,
                            "observed_coverage": coverage,
                            "mean_width_rentals": mean_width,
                        }
                    )
    return pd.DataFrame(rows)


def run_validation_comparison() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Fit candidates on training data and compare them on the same validation hours."""
    for path in (RAW_FEATURES_PATH, PREPARED_FEATURES_PATH, PREPROCESSOR_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required input not found: {path}. Run data.py and features.py first."
            )

    raw = pd.read_csv(RAW_FEATURES_PATH, parse_dates=["timestamp"])
    prepared = pd.read_csv(PREPARED_FEATURES_PATH, parse_dates=["timestamp"])
    preprocessor = json.loads(PREPROCESSOR_PATH.read_text(encoding="utf-8"))
    feature_names = list(preprocessor["feature_names"])

    # Raw labels and transformed predictors must describe exactly the same rows.
    if len(raw) != len(prepared):
        raise ValueError("Raw and prepared feature tables have different row counts.")
    for column in ("timestamp", "period", "source_row", "target_count"):
        if not raw[column].equals(prepared[column]):
            raise ValueError(f"Raw/prepared feature alignment differs in {column}.")
    missing_model_columns = set(feature_names) - set(prepared.columns)
    if missing_model_columns:
        raise ValueError(
            f"Prepared feature table lacks columns: {sorted(missing_model_columns)}"
        )

    train_mask = raw["period"].eq("training")
    validation_mask = raw["period"].eq("validation")
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("Training or validation period is empty.")

    x_train = prepared.loc[train_mask, feature_names]
    x_validation = prepared.loc[validation_mask, feature_names]
    y_train = pd.to_numeric(raw.loc[train_mask, "target_count"], errors="raise")
    raw_validation = raw.loc[validation_mask].copy()
    validation_x = x_validation.copy()

    candidate_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    model_artifacts: list[dict[str, object]] = []
    models_by_method: dict[str, list[dict[str, object]]] = {}
    training_count = int(train_mask.sum())

    baseline = fit_seasonal_baseline(raw)
    baseline["candidate_order"] = 0
    baseline_scores, baseline_predictions = _score_candidate(
        baseline, "seasonal_baseline", raw_validation, validation_x
    )
    candidate_rows.append(
        _candidate_row(
            baseline,
            "seasonal_baseline",
            0,
            {},
            training_count,
            baseline_scores,
        )
    )
    prediction_frames.append(baseline_predictions)
    model_artifacts.append(baseline)
    models_by_method["seasonal_baseline"] = [baseline]

    # These products depend only on the training design and target, not on a
    # Bayesian prior/noise candidate. Reuse them across the Bayesian grid.
    bayesian_design = np.column_stack(
        [np.ones(len(x_train)), x_train.to_numpy(dtype=float)]
    )
    bayesian_statistics = (
        bayesian_design.T @ bayesian_design,
        bayesian_design.T @ y_train.to_numpy(dtype=float),
    )

    candidate_specs: list[tuple[str, dict[str, float]]] = []
    candidate_specs.extend(
        ("ridge", {"alpha": alpha}) for alpha in RIDGE_ALPHAS
    )
    candidate_specs.extend(
        ("lasso", {"alpha": alpha}) for alpha in LASSO_ALPHAS
    )
    candidate_specs.extend(
        ("poisson", {"alpha": alpha}) for alpha in POISSON_ALPHAS
    )
    candidate_specs.extend(
        ("bayesian", {"prior_precision": prior, "noise_variance": noise})
        for prior in BAYESIAN_PRIOR_PRECISIONS
        for noise in BAYESIAN_NOISE_VARIANCES
    )

    order_by_method: dict[str, int] = {}
    for method, parameters in candidate_specs:
        order = order_by_method.get(method, 0)
        order_by_method[method] = order + 1
        if method == "bayesian":
            model_id = (
                f"bayesian_precision_{_number_tag(parameters['prior_precision'])}"
                f"_noise_{_number_tag(parameters['noise_variance'])}"
            )
        else:
            model_id = f"{method}_alpha_{_number_tag(parameters['alpha'])}"
        fit_params: dict[str, float] = {**parameters, "model_id": model_id}
        model = fit_regression_candidate(
            method,
            x_train,
            y_train,
            fit_params,
            feature_names,
            bayesian_statistics=(
                bayesian_statistics if method == "bayesian" else None
            ),
        )
        model["candidate_order"] = order
        scores, predictions = _score_candidate(
            model, method, raw_validation, validation_x
        )
        candidate_rows.append(
            _candidate_row(
                model,
                method,
                order,
                parameters,
                training_count,
                scores,
            )
        )
        prediction_frames.append(predictions)
        model_artifacts.append(model)
        models_by_method.setdefault(method, []).append(model)

    results = pd.DataFrame(candidate_rows)
    selected_models: dict[str, dict[str, object]] = {}
    for method in METHOD_ORDER:
        candidates = models_by_method[method]
        if method == "lasso":
            candidates = [model for model in candidates if model.get("converged", False)]
            if not candidates:
                raise RuntimeError(
                    "No Lasso candidate converged. Increase max_iter or revise the penalty grid."
                )
        selected = min(
            candidates,
            key=lambda model: (
                float(
                    results.loc[results["model_id"].eq(model["model_id"]), "validation_mae"].iloc[0]
                ),
                int(model["candidate_order"]),
            ),
        )
        selected_models[method] = selected
        results.loc[results["model_id"].eq(selected["model_id"]), "selected_within_method"] = True

    # A tie across methods favors the earlier method in METHOD_ORDER, with the
    # simple seasonal baseline first. Candidate ties use their listed order.
    default_model = min(
        [selected_models[method] for method in METHOD_ORDER],
        key=lambda model: (
            float(
                results.loc[results["model_id"].eq(model["model_id"]), "validation_mae"].iloc[0]
            ),
            METHOD_ORDER.index(str(model["method"])),
        ),
    )
    results.loc[results["model_id"].eq(default_model["model_id"]), "is_default"] = True
    predictions = pd.concat(prediction_frames, ignore_index=True)

    periods = {
        name: {"start_inclusive": start.isoformat(sep=" "), "end_exclusive": end.isoformat(sep=" ")}
        for name, (start, end) in PERIODS.items()
    }
    config = {
        "periods": periods,
        "validation_target_hours": int(validation_mask.sum()),
        "candidate_grids": {
            "ridge_alpha": RIDGE_ALPHAS,
            "lasso_alpha": LASSO_ALPHAS,
            "poisson_alpha": POISSON_ALPHAS,
            "bayesian_prior_precision": BAYESIAN_PRIOR_PRECISIONS,
            "bayesian_noise_variance": BAYESIAN_NOISE_VARIANCES,
        },
        "point_score": "MAE; negative Ridge/Lasso/Bayesian means clipped to zero; no rounding.",
        "candidate_selection_tie_rule": "Lowest validation MAE; ties use the declared candidate order.",
        "default_model_tie_rule": "Lowest selected validation MAE; ties favor method order with seasonal baseline first.",
        "selected_model_ids": {
            method: selected_models[method]["model_id"] for method in METHOD_ORDER
        },
        "default_model_id": default_model["model_id"],
        "default_method": default_model["method"],
        "preprocessor_path": str(PREPROCESSOR_PATH.relative_to(PROJECT_ROOT)),
        "model_input_columns": feature_names,
        "test_period_used_for_selection": False,
    }
    artifacts = {
        "format_version": 1,
        "model_input_columns": feature_names,
        "models": model_artifacts,
    }
    return results, predictions, {"config": config, "artifacts": artifacts}


def main() -> None:
    results, predictions, saved = run_validation_comparison()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_ids = saved["config"]["selected_model_ids"]
    interval_coverage = summarize_interval_coverage(
        predictions,
        [selected_ids["poisson"], selected_ids["bayesian"]],
    )
    selected_poisson = predictions.loc[
        predictions["model_id"].eq(selected_ids["poisson"])
    ]
    probability_score = pd.DataFrame(
        [
            {
                "model_id": selected_ids["poisson"],
                "method": "poisson",
                "n": int(len(selected_poisson)),
                "mean_negative_log_probability": float(
                    selected_poisson["poisson_negative_log_probability"].mean()
                ),
            }
        ]
    )

    results.to_csv(VALIDATION_RESULTS_PATH, index=False)
    predictions.to_csv(VALIDATION_PREDICTIONS_PATH, index=False)
    interval_coverage.to_csv(VALIDATION_INTERVAL_COVERAGE_PATH, index=False)
    probability_score.to_csv(VALIDATION_PROBABILITY_SCORE_PATH, index=False)
    MODELS_PATH.write_text(json.dumps(saved["artifacts"], indent=2), encoding="utf-8")
    CONFIG_PATH.write_text(json.dumps(saved["config"], indent=2), encoding="utf-8")

    selected = results.loc[results["selected_within_method"]].sort_values(
        "method", key=lambda values: values.map({name: i for i, name in enumerate(METHOD_ORDER)})
    )
    print(f"Fitted {len(results) - 1} regression candidates on {results['n_training'].iloc[0]:,} training hours.")
    print(f"Compared all candidates on the same {results['n_validation'].iloc[0]:,} validation hours.")
    print("Selected validation MAE by method:")
    for row in selected.itertuples(index=False):
        print(f"  {row.method}: {row.validation_mae:.3f} ({row.model_id})")
    default_row = results.loc[results["is_default"]].iloc[0]
    print(
        f"Default by validation MAE: {default_row['model_id']} "
        f"({default_row['validation_mae']:.3f} rentals)"
    )
    print(f"Saved results to: {VALIDATION_RESULTS_PATH}")
    print(f"Saved validation forecasts to: {VALIDATION_PREDICTIONS_PATH}")
    print(f"Saved validation interval coverage to: {VALIDATION_INTERVAL_COVERAGE_PATH}")
    print(f"Saved validation Poisson probability score to: {VALIDATION_PROBABILITY_SCORE_PATH}")

    # Save the validation-selected model/configuration before reading test outcomes.
    from diagnostics import run_post_selection_analyses

    run_post_selection_analyses(results, predictions, saved)
    from measure_fit_times import write_fit_timings

    write_fit_timings()
    print(f"Saved model parameters to: {MODELS_PATH}")
    print(f"Saved selection configuration to: {CONFIG_PATH}")


if __name__ == "__main__":
    main()

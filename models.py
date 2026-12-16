"""Model implementations for the bike-rental forecasting project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson as poisson_distribution
from sklearn.linear_model import Lasso, PoissonRegressor, Ridge

from data import PROJECT_ROOT


DEFAULT_FEATURES_PATH = PROJECT_ROOT / "outputs" / "raw_features.csv"
DEFAULT_BASELINE_PATH = PROJECT_ROOT / "outputs" / "seasonal_baseline.json"
DEFAULT_VALIDATION_PREDICTIONS_PATH = (
    PROJECT_ROOT / "outputs" / "seasonal_baseline_validation.csv"
)

RIDGE_ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
LASSO_ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
POISSON_ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1.0]
BAYESIAN_PRIOR_PRECISIONS = [0.0001, 0.001, 0.01, 0.1]
BAYESIAN_NOISE_VARIANCES = [2_500.0, 10_000.0, 40_000.0, 100_000.0]


def fit_regression_candidate(
    method: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict[str, float],
    feature_names: list[str],
    bayesian_statistics: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, object]:
    """Fit one regression candidate and return a JSON-serializable model record."""
    matrix = x_train.loc[:, feature_names].to_numpy(dtype=float)
    targets = pd.to_numeric(y_train, errors="raise").to_numpy(dtype=float)
    model_id = str(params["model_id"])

    if method == "ridge":
        estimator = Ridge(alpha=float(params["alpha"]), fit_intercept=True)
        estimator.fit(matrix, targets)
        return {
            "model_id": model_id,
            "method": method,
            "parameters": {"alpha": float(params["alpha"])},
            "feature_names": feature_names,
            "intercept": float(estimator.intercept_),
            "coefficients": estimator.coef_.astype(float).tolist(),
        }

    if method == "lasso":
        lasso_max_iter = 20_000
        estimator = Lasso(
            alpha=float(params["alpha"]),
            fit_intercept=True,
            max_iter=lasso_max_iter,
            tol=1e-4,
            selection="cyclic",
            precompute=True,
        )
        estimator.fit(matrix, targets)
        coefficients = estimator.coef_.astype(float)
        iterations = int(estimator.n_iter_)
        return {
            "model_id": model_id,
            "method": method,
            "parameters": {
                "alpha": float(params["alpha"]),
                "max_iter": lasso_max_iter,
                "tolerance": 1e-4,
                "selection": "cyclic",
                "precompute_gram_matrix": True,
            },
            "feature_names": feature_names,
            "intercept": float(estimator.intercept_),
            "coefficients": coefficients.tolist(),
            "nonzero_predictor_coefficients": int(np.count_nonzero(coefficients)),
            "iterations": iterations,
            "converged": iterations < lasso_max_iter,
        }

    if method == "poisson":
        if (targets < 0).any():
            raise ValueError("Poisson regression requires nonnegative training counts.")
        estimator = PoissonRegressor(
            alpha=float(params["alpha"]),
            fit_intercept=True,
            max_iter=2_000,
            tol=1e-7,
        )
        estimator.fit(matrix, targets)
        return {
            "model_id": model_id,
            "method": method,
            "parameters": {"alpha": float(params["alpha"])},
            "feature_names": feature_names,
            "intercept": float(estimator.intercept_),
            "coefficients": estimator.coef_.astype(float).tolist(),
        }

    if method == "bayesian":
        prior_precision = float(params["prior_precision"])
        noise_variance = float(params["noise_variance"])
        if prior_precision <= 0 or noise_variance <= 0:
            raise ValueError("Bayesian prior precision and noise variance must be positive.")

        if bayesian_statistics is None:
            design = np.column_stack([np.ones(len(matrix)), matrix])
            gram_matrix = design.T @ design
            design_target_product = design.T @ targets
        else:
            gram_matrix, design_target_product = bayesian_statistics
        dimension = gram_matrix.shape[0]
        precision_matrix = (
            prior_precision * np.eye(dimension)
            + gram_matrix / noise_variance
        )
        right_hand_side = design_target_product / noise_variance

        # Solve A m = rhs and A S = I; do not explicitly form A inverse.
        posterior_mean = np.linalg.solve(precision_matrix, right_hand_side)
        posterior_covariance = np.linalg.solve(
            precision_matrix, np.eye(dimension)
        )
        posterior_covariance = (
            posterior_covariance + posterior_covariance.T
        ) / 2.0
        return {
            "model_id": model_id,
            "method": method,
            "parameters": {
                "prior_precision": prior_precision,
                "noise_variance": noise_variance,
            },
            "feature_names": ["intercept"] + feature_names,
            "posterior_mean": posterior_mean.astype(float).tolist(),
            "posterior_covariance": posterior_covariance.astype(float).tolist(),
        }

    raise ValueError(f"Unsupported regression method: {method}")


def predict_saved_regression(
    model: dict[str, object], x: pd.DataFrame
) -> np.ndarray:
    """Get raw point means from a saved Ridge, Lasso, Poisson, or Bayesian model."""
    method = str(model["method"])
    if method == "bayesian":
        feature_names = list(model["feature_names"])[1:]
        matrix = x.loc[:, feature_names].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(matrix)), matrix])
        posterior_mean = np.asarray(model["posterior_mean"], dtype=float)
        return design @ posterior_mean

    feature_names = list(model["feature_names"])
    matrix = x.loc[:, feature_names].to_numpy(dtype=float)
    coefficients = np.asarray(model["coefficients"], dtype=float)
    linear_mean = float(model["intercept"]) + matrix @ coefficients
    if method == "poisson":
        return np.exp(np.clip(linear_mean, -700.0, 700.0))
    if method in {"ridge", "lasso"}:
        return linear_mean
    raise ValueError(f"Unsupported saved regression method: {method}")


def predictive_uncertainty(
    model: dict[str, object],
    x: pd.DataFrame,
    raw_mean: np.ndarray,
    actual: pd.Series | None = None,
) -> dict[str, np.ndarray]:
    """Return required intervals and distribution outputs for Poisson/Bayesian fits."""
    row_count = len(x)
    unavailable = np.full(row_count, np.nan, dtype=float)
    result = {
        "predictive_variance": unavailable.copy(),
        "observation_noise_variance": unavailable.copy(),
        "coefficient_uncertainty_variance": unavailable.copy(),
        "interval80_lower": unavailable.copy(),
        "interval80_upper": unavailable.copy(),
        "interval95_lower": unavailable.copy(),
        "interval95_upper": unavailable.copy(),
        "covered80": unavailable.copy(),
        "covered95": unavailable.copy(),
        "poisson_negative_log_probability": unavailable.copy(),
    }

    if model["method"] == "poisson":
        mean = np.asarray(raw_mean, dtype=float)
        result["predictive_variance"] = mean.copy()
        result["interval80_lower"] = np.asarray(
            poisson_distribution.ppf(0.10, mean), dtype=float
        )
        result["interval80_upper"] = np.asarray(
            poisson_distribution.ppf(0.90, mean), dtype=float
        )
        result["interval95_lower"] = np.asarray(
            poisson_distribution.ppf(0.025, mean), dtype=float
        )
        result["interval95_upper"] = np.asarray(
            poisson_distribution.ppf(0.975, mean), dtype=float
        )
        if actual is not None:
            observed = pd.to_numeric(actual, errors="raise").to_numpy(dtype=int)
            result["poisson_negative_log_probability"] = -np.asarray(
                poisson_distribution.logpmf(observed, mean), dtype=float
            )

    elif model["method"] == "bayesian":
        feature_names = list(model["feature_names"])[1:]
        matrix = x.loc[:, feature_names].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(matrix)), matrix])
        covariance = np.asarray(model["posterior_covariance"], dtype=float)
        coefficient_variance = np.einsum(
            "ij,jk,ik->i", design, covariance, design, optimize=True
        )
        if (coefficient_variance < -1e-7).any():
            raise ValueError("Bayesian coefficient-uncertainty variance became negative.")
        coefficient_variance = np.maximum(coefficient_variance, 0.0)
        noise_variance = float(model["parameters"]["noise_variance"])
        total_variance = noise_variance + coefficient_variance
        standard_deviation = np.sqrt(total_variance)
        mean = np.asarray(raw_mean, dtype=float)
        result["predictive_variance"] = total_variance
        result["observation_noise_variance"] = np.full(row_count, noise_variance)
        result["coefficient_uncertainty_variance"] = coefficient_variance
        result["interval80_lower"] = mean - 1.28155 * standard_deviation
        result["interval80_upper"] = mean + 1.28155 * standard_deviation
        result["interval95_lower"] = mean - 1.95996 * standard_deviation
        result["interval95_upper"] = mean + 1.95996 * standard_deviation

    if actual is not None and model["method"] in {"poisson", "bayesian"}:
        observed = pd.to_numeric(actual, errors="raise").to_numpy(dtype=float)
        result["covered80"] = (
            (result["interval80_lower"] <= observed)
            & (observed <= result["interval80_upper"])
        ).astype(float)
        result["covered95"] = (
            (result["interval95_lower"] <= observed)
            & (observed <= result["interval95_upper"])
        ).astype(float)
    return result


def fit_seasonal_baseline(raw_features: pd.DataFrame) -> dict[str, object]:
    """Fit mean rental counts by (hour, workingday), using training rows only."""
    required = {"period", "hour", "workingday", "target_count"}
    missing = required - set(raw_features.columns)
    if missing:
        raise ValueError(f"Raw features are missing required columns: {sorted(missing)}")

    training = raw_features.loc[raw_features["period"].eq("training")]
    if training.empty:
        raise ValueError("Cannot fit seasonal baseline: there are no training rows.")

    overall_mean = float(training["target_count"].mean())
    grouped = (
        training.groupby(["hour", "workingday"], observed=True)["target_count"]
        .agg(mean_count="mean", observation_count="size")
        .reset_index()
        .sort_values(["hour", "workingday"])
    )

    lookup = [
        {
            "hour": int(row.hour),
            "workingday": int(row.workingday),
            "mean_count": float(row.mean_count),
            "observation_count": int(row.observation_count),
        }
        for row in grouped.itertuples(index=False)
    ]
    return {
        "model_id": "seasonal_baseline",
        "method": "seasonal_baseline",
        "training_row_count": int(len(training)),
        "overall_training_mean": overall_mean,
        "fallback_rule": "Use the overall training mean when an hour/workingday pair is absent.",
        "lookup": lookup,
    }


def predict_seasonal_baseline(
    raw_features: pd.DataFrame, model: dict[str, object]
) -> pd.Series:
    """Predict each row from the frozen lookup, falling back to the training mean."""
    required = {"hour", "workingday"}
    missing = required - set(raw_features.columns)
    if missing:
        raise ValueError(f"Raw features are missing calendar columns: {sorted(missing)}")

    lookup = {
        (int(item["hour"]), int(item["workingday"])): float(item["mean_count"])
        for item in model["lookup"]
    }
    fallback = float(model["overall_training_mean"])
    predictions = [
        lookup.get((int(hour), int(workingday)), fallback)
        for hour, workingday in zip(
            raw_features["hour"], raw_features["workingday"], strict=True
        )
    ]
    return pd.Series(predictions, index=raw_features.index, name="forecast")


def score_point_forecasts(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Calculate the project's point-forecast MAE and RMSE without rounding."""
    if len(actual) != len(predicted) or len(actual) == 0:
        raise ValueError("Actual and predicted values must have the same non-zero length.")
    errors = pd.to_numeric(actual, errors="raise") - pd.to_numeric(
        predicted, errors="raise"
    )
    return {
        "n": int(len(errors)),
        "mae": float(errors.abs().mean()),
        "rmse": float((errors.pow(2).mean()) ** 0.5),
    }


def save_baseline(model: dict[str, object], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and evaluate the seasonal baseline.")
    parser.add_argument(
        "--features", type=Path, default=DEFAULT_FEATURES_PATH, help="Path to raw_features.csv"
    )
    parser.add_argument(
        "--model-output", type=Path, default=DEFAULT_BASELINE_PATH, help="Saved lookup model JSON"
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=DEFAULT_VALIDATION_PREDICTIONS_PATH,
        help="Validation forecasts for this baseline",
    )
    args = parser.parse_args()

    raw_features = pd.read_csv(args.features, parse_dates=["timestamp"])
    model = fit_seasonal_baseline(raw_features)
    save_baseline(model, args.model_output)

    validation = raw_features.loc[raw_features["period"].eq("validation")].copy()
    if validation.empty:
        raise ValueError("Cannot score baseline: there are no validation rows.")
    validation["forecast"] = predict_seasonal_baseline(validation, model)
    scores = score_point_forecasts(validation["target_count"], validation["forecast"])
    validation["residual"] = validation["target_count"] - validation["forecast"]
    validation["absolute_error"] = validation["residual"].abs()

    prediction_columns = [
        "timestamp",
        "period",
        "source_row",
        "target_count",
        "hour",
        "workingday",
        "forecast",
        "residual",
        "absolute_error",
    ]
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    validation[prediction_columns].to_csv(args.predictions_output, index=False)

    print(f"Fitted baseline from {model['training_row_count']:,} training hours.")
    print(f"Scored {scores['n']:,} validation hours.")
    print(f"Validation MAE:  {scores['mae']:.3f} rentals")
    print(f"Validation RMSE: {scores['rmse']:.3f} rentals")
    print(f"Saved lookup model to: {args.model_output}")
    print(f"Saved validation forecasts to: {args.predictions_output}")


if __name__ == "__main__":
    main()

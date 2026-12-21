"""Checks for time availability, saved forecasts, and uncertainty calculations."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from scipy.stats import poisson

from dashboard_data import forecast_hour, load_dashboard_data
from features import build_replay_features, fit_preprocessor
from models import fit_regression_candidate, predict_saved_regression, predictive_uncertainty, score_point_forecasts
from train_evaluate import summarize_interval_coverage


class ReplayChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dashboard_data()

    def test_replays_match_saved_results(self):
        data = self.data
        hourly = data["hourly"]
        test = hourly.loc[hourly["period"].eq("test") & ~hourly["excluded"]].copy()
        timestamps = set(hourly.loc[~hourly["excluded"], "timestamp"])
        missing_previous = test.loc[
            ~test["timestamp"].map(lambda t: t - pd.Timedelta(hours=1) in timestamps)
        ].head(2)
        sample = pd.concat([test.iloc[[0, 100, 1000, -1]], missing_previous]).drop_duplicates("timestamp")
        for row in sample.itertuples():
            for method, model in data["models"].items():
                with self.subTest(timestamp=row.timestamp, method=method):
                    result = forecast_hour(
                        hourly, row.timestamp,
                        {"holiday": int(row.holiday), "workingday": int(row.workingday)},
                        data["preprocessor"], model,
                    )
                    saved = data["predictions"].loc[
                        data["predictions"]["timestamp"].eq(row.timestamp)
                        & data["predictions"]["method"].eq(method)
                    ].iloc[0]
                    self.assertAlmostEqual(result["forecast"], saved["forecast"], places=8)
                    for key in ("interval80_lower", "interval80_upper", "interval95_lower",
                                "interval95_upper", "predictive_variance"):
                        value = result["uncertainty"][key]
                        if value is None:
                            self.assertTrue(pd.isna(saved[key]))
                        else:
                            self.assertAlmostEqual(value, saved[key], places=7)

    def test_target_and_future_cannot_change_forecast(self):
        data = self.data
        timestamp = pd.Timestamp("2012-08-01 08:00")
        hourly = data["hourly"]
        row = hourly.loc[hourly["timestamp"].eq(timestamp)].iloc[0]
        calendar = {"holiday": int(row.holiday), "workingday": int(row.workingday)}
        changed = hourly.copy()
        future = changed["timestamp"].ge(timestamp)
        changed.loc[future, ["target_count", "temp", "hum", "windspeed"]] = 99999
        for model in data["models"].values():
            before = forecast_hour(hourly, timestamp, calendar, data["preprocessor"], model)
            after = forecast_hour(changed, timestamp, calendar, data["preprocessor"], model)
            self.assertAlmostEqual(before["forecast"], after["forecast"])
            self.assertEqual(before["uncertainty"], after["uncertainty"])
        previous = changed["timestamp"].eq(timestamp - pd.Timedelta(hours=1))
        changed.loc[previous, "target_count"] += 10
        raw = build_replay_features(changed, timestamp, **calendar).iloc[0]
        original = build_replay_features(hourly, timestamp, **calendar).iloc[0]
        self.assertEqual(raw["previous_hour_count"], original["previous_hour_count"] + 10)

    def test_missing_hour_zero_and_complete_window(self):
        timestamp = pd.Timestamp("2012-08-01 08:00")
        times = pd.date_range(end=timestamp - pd.Timedelta(hours=1), periods=24, freq="h")
        history = pd.DataFrame({
            "timestamp": times, "target_count": range(1, 25),
            "temp": 0.5, "hum": 0.6, "windspeed": 0.2, "excluded": False,
        })
        raw = build_replay_features(history, timestamp, holiday=0, workingday=1).iloc[0]
        self.assertEqual(raw["previous_24h_mean_count"], 12.5)
        history.loc[history["timestamp"].eq(times[-1]), "target_count"] = 0
        raw = build_replay_features(history, timestamp, 0, 1).iloc[0]
        self.assertEqual(raw["previous_hour_count"], 0)
        self.assertFalse(raw["missing_previous_hour_count"])
        history = history.iloc[:-1]
        raw = build_replay_features(history, timestamp, 0, 1).iloc[0]
        self.assertTrue(raw["missing_previous_hour_count"])
        self.assertTrue(raw["missing_previous_24h_mean_count"])
        self.assertTrue(pd.isna(raw["previous_24h_mean_count"]))

    def test_preprocessing_ignores_test_values(self):
        from dashboard_data import OUTPUT_DIR
        raw = pd.read_csv(OUTPUT_DIR / "raw_features.csv")
        original = fit_preprocessor(raw)
        raw.loc[raw["period"].eq("test"), "previous_hour_count"] = 999999
        self.assertEqual(original, fit_preprocessor(raw))


class NumericalChecks(unittest.TestCase):
    def test_point_scores(self):
        scores = score_point_forecasts(pd.Series([10, 20, 30]), pd.Series([12, 17, 31]))
        self.assertAlmostEqual(scores["mae"], 2)
        self.assertAlmostEqual(scores["rmse"], np.sqrt(14 / 3))

    def test_bayesian_example(self):
        x = pd.DataFrame({"x": [0.0, 1.0]})
        model = fit_regression_candidate(
            "bayesian", x, pd.Series([2.0, 4.0]),
            {"model_id": "toy", "prior_precision": 1.0, "noise_variance": 1.0}, ["x"],
        )
        np.testing.assert_allclose(model["posterior_mean"], [1.6, 1.2])
        np.testing.assert_allclose(model["posterior_covariance"], [[0.4, -0.2], [-0.2, 0.6]])
        future = pd.DataFrame({"x": [2.0]})
        mean = predict_saved_regression(model, future)
        uncertainty = predictive_uncertainty(model, future, mean)
        self.assertAlmostEqual(mean[0], 4)
        self.assertAlmostEqual(uncertainty["coefficient_uncertainty_variance"][0], 2)
        self.assertAlmostEqual(uncertainty["observation_noise_variance"][0], 1)
        self.assertAlmostEqual(uncertainty["predictive_variance"][0], 3)

    def test_poisson_quantiles_and_inclusive_coverage(self):
        model = {"method": "poisson"}
        uncertainty = predictive_uncertainty(model, pd.DataFrame(index=[0]), np.array([100.0]))
        for key, probability in (("interval80_lower", .1), ("interval80_upper", .9),
                                 ("interval95_lower", .025), ("interval95_upper", .975)):
            value = uncertainty[key][0]
            self.assertGreaterEqual(poisson.cdf(value, 100), probability)
            self.assertLess(poisson.cdf(value - 1, 100), probability)
        frame = pd.DataFrame({
            "model_id": ["toy"] * 3, "method": ["poisson"] * 3,
            "hour": [0, 0, 0], "workingday": [1, 1, 1],
            "target_count": [1, 2, 4], "interval80_lower": [1, 1, 1],
            "interval80_upper": [2, 2, 2], "interval95_lower": [0, 0, 0],
            "interval95_upper": [3, 3, 3], "covered80": [1, 1, 0], "covered95": [1, 1, 0],
        })
        summary = summarize_interval_coverage(frame, ["toy"])
        row = summary.loc[summary["group_type"].eq("overall") & summary["nominal_level"].eq(.8)].iloc[0]
        self.assertAlmostEqual(row["observed_coverage"], 2 / 3)
        self.assertEqual(row["mean_width_rentals"], 1)


if __name__ == "__main__":
    unittest.main()

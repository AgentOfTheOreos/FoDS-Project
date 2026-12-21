"""Bike-rental forecast dashboard. Run with: streamlit run app.py."""

from __future__ import annotations

from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from dashboard_data import METHOD_LABELS, forecast_hour, input_details, load_dashboard_data
from data import PERIODS

alt.data_transformers.disable_max_rows()

st.set_page_config(page_title="Bike-Rental Forecast Dashboard", layout="wide")

METHODS = list(METHOD_LABELS)
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


@st.cache_resource
def get_data() -> dict:
    return load_dashboard_data()


def date_range(label: str, minimum: date, maximum: date, default: tuple[date, date], key: str):
    selected = st.date_input(
        label, value=default, min_value=minimum, max_value=maximum, key=key
    )
    if not isinstance(selected, tuple) or len(selected) != 2:
        st.info("Select both a start and an end date.")
        return None
    start, end = selected
    return pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)


def csv_download(frame: pd.DataFrame, label: str, filename: str, key: str):
    st.download_button(
        label, frame.to_csv(index=False).encode("utf-8"),
        file_name=filename, mime="text/csv", key=key,
    )


def data_overview(data: dict):
    st.header("Data overview")
    hourly = data["hourly"]
    span = date_range(
        "Observed-hour date range", date(2011, 1, 1), date(2012, 12, 31),
        (date(2012, 8, 1), date(2012, 8, 7)), "overview_range",
    )
    if span is not None:
        start, end = span
        selected = hourly.loc[hourly["timestamp"].ge(start) & hourly["timestamp"].lt(end)]
        usable = selected.loc[~selected["excluded"]]
        calendar = pd.date_range(start, end, freq="h", inclusive="left")
        missing = len(calendar.difference(pd.DatetimeIndex(selected["timestamp"])))
        columns = st.columns(4)
        for column, label, value in zip(
            columns, ["Observed usable hours", "Missing timestamps", "Duplicate rows", "Excluded rows"],
            [len(usable), missing, int(selected["duplicate_timestamp"].sum()), int(selected["excluded"].sum())],
        ):
            column.metric(label, f"{value:,}")
        series = usable.set_index("timestamp")["target_count"].reindex(calendar)
        # Separate line segments at missing hours so the plot preserves gaps.
        plot = pd.DataFrame({"timestamp": calendar, "rentals": series.to_numpy()})
        plot["segment"] = plot["rentals"].isna().cumsum()
        chart = alt.Chart(plot.dropna(subset=["rentals"])).mark_line().encode(
            x=alt.X("timestamp:T", title="Hour"),
            y=alt.Y("rentals:Q", title="Rentals per hour"),
            detail="segment:N",
        )
        st.altair_chart(chart, width="stretch")
        groups = usable.assign(hour=usable["timestamp"].dt.hour).groupby(
            ["hour", "workingday"], as_index=False
        ).agg(mean_rentals=("target_count", "mean"), n=("target_count", "size"))
        st.subheader("Average rentals by hour and working-day status")
        if not groups.empty:
            st.line_chart(groups.pivot(index="hour", columns="workingday", values="mean_rentals"))
            st.caption("Working day 0 = non-working day, 1 = working day.")
        st.dataframe(groups, hide_index=True, width="stretch")
    st.subheader("Full-period data audit")
    st.dataframe(data["audit"], hide_index=True, width="stretch")
    csv_download(data["audit"], "Download audit", "data_audit.csv", "audit_download")
    st.subheader("Count distribution")
    config = data["distribution_config"]
    st.caption(
        f"Fixed training and validation periods · {config['training_hours']:,} and "
        f"{config['validation_hours']:,} observed hours."
    )
    distribution = data["distribution"]
    melted = distribution.melt(
        id_vars=["bin_label"], value_vars=["training_proportion", "validation_proportion"],
        var_name="period", value_name="proportion",
    )
    chart = alt.Chart(melted).mark_bar().encode(
        x=alt.X("bin_label:N", sort=config["labels"], title="Rentals per hour"),
        xOffset="period:N", y=alt.Y("proportion:Q", title="Proportion", axis=alt.Axis(format="%")),
        color="period:N",
    )
    st.altair_chart(chart, width="stretch")
    st.metric("Binned total variation", f"{config['binned_total_variation_distance']:.3f}")
    st.dataframe(distribution, hide_index=True, width="stretch")


def calendar_at(data: dict, timestamp: pd.Timestamp) -> dict[str, int]:
    hourly = data["hourly"]
    row = hourly.loc[hourly["timestamp"].eq(timestamp) & ~hourly["excluded"]]
    if len(row) != 1:
        raise ValueError("The selected hour has no unique usable observation.")
    return {name: int(row.iloc[0][name]) for name in ("holiday", "workingday")}


def make_forecast(data: dict, timestamp: pd.Timestamp, method: str) -> dict:
    return forecast_hour(
        data["hourly"], timestamp, calendar_at(data, timestamp),
        data["preprocessor"], data["models"][method],
    )


def show_forecast(result: dict, method: str, data: dict):
    st.metric("Forecast rentals", f"{result['forecast']:.2f}")
    st.caption(f"Model reference: {result['model_id']}")
    parameters = data["models"][method].get("parameters", {})
    if parameters:
        st.write("Model settings", parameters)
    uncertainty = result["uncertainty"]
    if method in {"poisson", "bayesian"}:
        cols = st.columns(2)
        for col, level in zip(cols, (80, 95)):
            col.metric(
                f"{level}% prediction interval",
                f"[{uncertainty[f'interval{level}_lower']:.2f}, {uncertainty[f'interval{level}_upper']:.2f}]",
            )
        if method == "bayesian":
            st.write({
                "Observation-noise variance": uncertainty["observation_noise_variance"],
                "Coefficient-uncertainty variance": uncertainty["coefficient_uncertainty_variance"],
                "Total predictive variance": uncertainty["predictive_variance"],
            })
            st.caption("Gaussian interval endpoints are retained even when negative.")
    else:
        st.caption("Prediction intervals are unavailable for this method.")
    st.subheader("Inputs used")
    st.caption("Historical values use completed hours. Missing values use training medians.")
    st.dataframe(
        input_details(result, method, data["preprocessor"]),
        hide_index=True, width="stretch",
    )
    if method == "seasonal_baseline":
        st.caption("The baseline uses only hour and working-day status to look up its training mean.")


def forecast_one_hour(data: dict):
    st.header("Forecast one hour")
    hourly = data["hourly"]
    hours = hourly.loc[hourly["period"].eq("test") & ~hourly["excluded"], "timestamp"].tolist()
    if not hours:
        st.error("No observed test hours are available.")
        return
    example = pd.Timestamp("2012-08-01 08:00")
    timestamp = st.selectbox(
        "Observed test hour", hours, index=hours.index(example) if example in hours else 0,
        format_func=lambda value: value.strftime("%Y-%m-%d %H:%M"),
    )
    default = data["config"]["default_method"]
    method = st.selectbox("Model", METHODS, index=METHODS.index(default), format_func=METHOD_LABELS.get)
    selection = (timestamp, method)
    if st.session_state.get("replay_selection") != selection:
        st.session_state["replay_selection"] = selection
        st.session_state.pop("replay_result", None)
        st.session_state.pop("replay_revealed", None)
    if st.button("Forecast", type="primary"):
        st.session_state["replay_result"] = make_forecast(data, timestamp, method)
        st.session_state.pop("replay_revealed", None)
    result = st.session_state.get("replay_result")
    if result is None:
        st.info("Choose an hour and model, then press Forecast.")
        return
    show_forecast(result, method, data)
    if st.button("Reveal actual count"):
        st.session_state["replay_revealed"] = True
    if st.session_state.get("replay_revealed", False):
        actual = int(hourly.loc[hourly["timestamp"].eq(timestamp) & ~hourly["excluded"], "target_count"].iloc[0])
        residual = actual - result["forecast"]
        cols = st.columns(3)
        cols[0].metric("Recorded count", actual)
        cols[1].metric("Actual − forecast", f"{residual:.2f}")
        cols[2].metric("Absolute error", f"{abs(residual):.2f}")


def compare_models(data: dict):
    st.header("Compare models")
    st.subheader("Full final-test scores")
    scores = data["metrics"].loc[data["metrics"]["period"].eq("test")].copy()
    scores = scores.merge(data["timings"][["model_id", "fit_seconds"]], on="model_id", how="left")
    scores["Default"] = scores["model_id"].eq(data["config"]["default_model_id"])
    table = scores[["method", "mae", "rmse", "n", "fit_seconds", "Default"]].copy()
    table["method"] = table["method"].map(METHOD_LABELS)
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Fit time is one fit on prepared training data, excluding preprocessing, search and scoring.")
    csv_download(table, "Download full-test scores", "full_test_scores.csv", "scores_download")
    st.subheader("Validation selection")
    validation = data["metrics"].loc[data["metrics"]["period"].eq("validation"),
        ["method", "mae", "rmse", "n"]].copy()
    validation["Default"] = validation["method"].eq(data["config"]["default_method"])
    st.dataframe(validation, hide_index=True, width="stretch")
    poisson = scores.loc[scores["method"].eq("poisson")].iloc[0]
    st.subheader("Poisson probability score")
    st.metric("Mean negative log probability", f"{poisson['mean_poisson_negative_log_probability']:.3f}")
    st.caption(f"{int(poisson['n']):,} test hours · lower is better.")
    st.subheader("Actual and predicted rentals")
    method = st.selectbox("Model to plot", METHODS, format_func=METHOD_LABELS.get, key="compare_method")
    span = date_range(
        "Test date range", date(2012, 8, 1), date(2012, 12, 31),
        (date(2012, 8, 1), date(2012, 8, 7)), "compare_range",
    )
    if span is None:
        return
    start, end = span
    predictions = data["predictions"]
    rows = predictions.loc[
        predictions["period"].eq("test") & predictions["method"].eq(method)
        & predictions["timestamp"].ge(start) & predictions["timestamp"].lt(end)
    ].sort_values("timestamp")
    st.caption(f"{METHOD_LABELS[method]} · {start.date()} to {(end - pd.Timedelta(days=1)).date()}")
    if rows.empty:
        st.info("No observed test hours in this range.")
        return
    chart = alt.Chart(rows).transform_fold(
        ["target_count", "forecast"], as_=["series", "rentals"]
    ).mark_line().encode(
        x=alt.X("timestamp:T", title="Hour"),
        y=alt.Y("rentals:Q", title="Rentals per hour"), color="series:N",
    )
    st.altair_chart(chart, width="stretch")
    st.dataframe(rows[["timestamp", "method", "target_count", "forecast", "residual"]],
                 hide_index=True, width="stretch")
    csv_download(rows, "Download displayed forecasts", "filtered_forecasts.csv", "forecast_download")


def inspect_behaviour(data: dict):
    st.header("Inspect model behaviour")
    tabs = st.tabs(["Regularisation", "History experiment", "Interval coverage", "Largest errors", "Residuals by hour"])
    with tabs[0]:
        st.subheader("Lasso penalty experiment")
        validation = data["validation"]
        lasso = validation.loc[
            validation["method"].eq("lasso") & validation["experiment_name"].eq("main_model_comparison")
        ].sort_values("alpha")
        selected_alpha = float(lasso.loc[lasso["selected_within_method"], "alpha"].iloc[0])
        st.caption(f"Selected penalty by validation MAE: {selected_alpha:g}")
        for column, title in [
            ("validation_mae", "Validation MAE"),
            ("lasso_nonzero_predictor_coefficients", "Non-zero predictor coefficients"),
        ]:
            line = alt.Chart(lasso).mark_line(point=True).encode(
                x=alt.X("alpha:Q", scale=alt.Scale(type="log"), title="Lasso penalty"),
                y=alt.Y(f"{column}:Q", title=title),
            )
            rule = alt.Chart(pd.DataFrame({"alpha": [selected_alpha]})).mark_rule(color="orange").encode(
                x=alt.X("alpha:Q", scale=alt.Scale(type="log"))
            )
            st.altair_chart(line + rule, width="stretch")
        coefficients = data["lasso"]
        alpha = st.selectbox("Penalty", sorted(coefficients["alpha"].unique()), key="lasso_alpha")
        chosen = coefficients.loc[coefficients["alpha"].eq(alpha)]
        st.write("Intercept", float(chosen.loc[chosen["is_intercept"], "coefficient"].iloc[0]))
        st.dataframe(chosen.loc[~chosen["is_intercept"], ["feature_name", "coefficient"]],
                     hide_index=True, width="stretch")
        st.subheader("Coefficient comparison")
        st.dataframe(coefficients.loc[~coefficients["is_intercept"]].pivot(
            index="feature_name", columns="alpha", values="coefficient"
        ), width="stretch")
    with tabs[1]:
        st.subheader("Ridge input-set comparison")
        st.caption("Each input set was tuned separately on the same validation hours.")
        history = data["history"]
        st.dataframe(history, hide_index=True, width="stretch")
        st.metric("Calendar-only MAE − full-input MAE",
                  f"{history['calendar_only_mae_minus_full_mae'].iloc[0]:.2f}")
    with tabs[2]:
        st.subheader("Test interval coverage")
        method = st.selectbox("Interval model", ["poisson", "bayesian"],
                              format_func=METHOD_LABELS.get, key="coverage_method")
        level_label = st.selectbox("Nominal level", ["80%", "95%"])
        level = {"80%": 0.8, "95%": 0.95}[level_label]
        coverage = data["coverage"]
        rows = coverage.loc[coverage["method"].eq(method) & coverage["nominal_level"].eq(level)]
        overall = rows.loc[rows["group_type"].eq("overall")].iloc[0]
        cols = st.columns(2)
        cols[0].metric("Observed coverage", f"{overall['observed_coverage']:.1%}")
        cols[1].metric("Mean width", f"{overall['mean_width_rentals']:.2f} rentals")
        for group in ("hour", "workingday"):
            st.write(f"Grouped by {group}")
            st.dataframe(rows.loc[rows["group_type"].eq(group), [
                "group_value", "n", "observed_coverage", "nominal_coverage", "mean_width_rentals"
            ]], hide_index=True, width="stretch")
    with tabs[3]:
        st.subheader("Ten largest errors")
        errors = data["largest_errors"]
        columns = ["timestamp", "model_id", "target_count", "forecast", "residual", "absolute_error"]
        selected = st.dataframe(
            errors[columns], hide_index=True, width="stretch",
            on_select="rerun", selection_mode="single-row", key="error_selection",
        ).selection.rows
        if selected:
            timestamp = errors.iloc[selected[0]]["timestamp"]
            method = data["config"]["default_method"]
            st.write(f"Selected hour · {timestamp}")
            show_forecast(make_forecast(data, timestamp, method), method, data)
            st.metric("Recorded count", int(errors.iloc[selected[0]]["target_count"]))
        else:
            st.caption("Select a row to inspect its forecast inputs.")
    with tabs[4]:
        st.subheader("Default-model residuals by hour")
        residuals = data["residuals"]
        st.caption(f"Final test · {data['config']['default_model_id']} · actual minus forecast")
        line = alt.Chart(residuals).mark_line(point=True).encode(
            x=alt.X("hour:Q", title="Hour of day"),
            y=alt.Y("mean_signed_residual:Q", title="Mean signed residual"),
        )
        zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="gray").encode(y="zero:Q")
        st.altair_chart(line + zero, width="stretch")
        st.dataframe(residuals, hide_index=True, width="stretch")


def main():
    st.title("Bike-Rental Forecast Dashboard")
    try:
        data = get_data()
    except (FileNotFoundError, KeyError, ValueError) as error:
        st.error(f"Could not load saved project results. Run the training pipeline first. {error}")
        st.stop()
    page = st.sidebar.radio(
        "Screen", ["Data overview", "Forecast one hour", "Compare models", "Inspect model behaviour"]
    )
    {
        "Data overview": data_overview,
        "Forecast one hour": forecast_one_hour,
        "Compare models": compare_models,
        "Inspect model behaviour": inspect_behaviour,
    }[page](data)


if __name__ == "__main__":
    main()

"""Loads and audits the hourly bike-sharing dataset.

This module records data-quality issues without silently fixing them. Rows with
an invalid timestamp, invalid target, or duplicated timestamp are marked as
excluded so downstream feature and modelling code can apply the same rule.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hour.csv"
DEFAULT_AUDIT_PATH = PROJECT_ROOT / "outputs" / "data_audit.csv"

# End dates are exclusive as per the project brief.
PERIODS: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {
    "training": (pd.Timestamp("2011-01-01 00:00"), pd.Timestamp("2012-05-01 00:00")),
    "validation": (pd.Timestamp("2012-05-01 00:00"), pd.Timestamp("2012-08-01 00:00")),
    "test": (pd.Timestamp("2012-08-01 00:00"), pd.Timestamp("2013-01-01 00:00")),
}

REQUIRED_COLUMNS = {"dteday", "hr", "cnt"}
EXCLUSION_RULE = (
    "Exclude rows with invalid timestamps or counts; exclude every row sharing a "
    "duplicated timestamp; exclude timestamps outside the defined study periods."
)


def load_hourly_data(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the hourly CSV and add parsed timestamp and audit fields.

    The source CSV is left unchanged. The function reads the data into a
    DataFrame but does not print individual observations.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Hourly dataset not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"hour.csv is missing required column(s): {missing}")

    # Preserve the source line for traceability (line 1 is the CSV header).
    frame.insert(0, "source_row", range(2, len(frame) + 2))

    dates = pd.to_datetime(frame["dteday"], errors="coerce").dt.normalize()
    hours = pd.to_numeric(frame["hr"], errors="coerce")
    valid_hours = hours.notna() & hours.between(0, 23) & hours.mod(1).eq(0)
    valid_timestamp = dates.notna() & valid_hours

    timestamps = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    timestamps.loc[valid_timestamp] = (
        dates.loc[valid_timestamp]
        + pd.to_timedelta(hours.loc[valid_timestamp], unit="h")
    )
    frame["timestamp"] = timestamps
    frame["target_count"] = pd.to_numeric(frame["cnt"], errors="coerce")

    frame["timestamp_valid"] = frame["timestamp"].notna()
    frame["target_valid"] = (
        frame["target_count"].notna()
        & frame["target_count"].ge(0)
        & frame["target_count"].mod(1).eq(0)
    )

    frame["period"] = "outside_defined_periods"
    frame.loc[~frame["timestamp_valid"], "period"] = "invalid_timestamp"
    for period_name, (start, end) in PERIODS.items():
        in_period = frame["timestamp"].ge(start) & frame["timestamp"].lt(end)
        frame.loc[in_period, "period"] = period_name

    # Exclude every row at a duplicated timestamp. Choosing one row arbitrarily
    # could silently change the target or the historical input for another hour.
    duplicate_timestamp = frame["timestamp"].notna() & frame["timestamp"].duplicated(
        keep=False
    )
    frame["duplicate_timestamp"] = duplicate_timestamp
    frame["excluded"] = (
        ~frame["timestamp_valid"]
        | ~frame["target_valid"]
        | duplicate_timestamp
        | frame["period"].eq("outside_defined_periods")
    )

    def exclusion_reason(row: pd.Series) -> str:
        reasons: list[str] = []
        if not row["timestamp_valid"]:
            reasons.append("invalid_timestamp")
        if not row["target_valid"]:
            reasons.append("invalid_target_count")
        if row["duplicate_timestamp"]:
            reasons.append("duplicate_timestamp")
        if row["period"] == "outside_defined_periods":
            reasons.append("outside_defined_periods")
        return ";".join(reasons)

    frame["exclusion_reason"] = frame.apply(exclusion_reason, axis=1)
    return frame.sort_values(["timestamp", "source_row"], na_position="last").reset_index(
        drop=True
    )


def build_data_audit(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize observed, missing, duplicate, invalid, and excluded rows."""
    rows: list[dict[str, int | str]] = []

    for period_name, (start, end) in PERIODS.items():
        period_rows = frame.loc[frame["period"].eq(period_name)]
        observed_timestamps = period_rows["timestamp"].dropna().drop_duplicates()
        expected_hours = int((end - start) / pd.Timedelta(hours=1))
        expected_index = pd.date_range(start=start, end=end, freq="h", inclusive="left")
        missing_hours = len(expected_index.difference(pd.DatetimeIndex(observed_timestamps)))

        duplicate_groups = int(
            period_rows.loc[period_rows["duplicate_timestamp"], "timestamp"].nunique()
        )
        rows.append(
            {
                "period": period_name,
                "start_inclusive": start.isoformat(sep=" "),
                "end_exclusive": end.isoformat(sep=" "),
                "expected_hours": expected_hours,
                "observed_rows": len(period_rows),
                "unique_observed_timestamps": len(observed_timestamps),
                "missing_timestamps": missing_hours,
                "duplicate_timestamp_groups": duplicate_groups,
                "duplicate_rows_excluded": int(period_rows["duplicate_timestamp"].sum()),
                "invalid_target_rows": int((~period_rows["target_valid"]).sum()),
                "invalid_timestamp_rows": 0,
                "outside_period_rows": 0,
                "excluded_rows": int(period_rows["excluded"].sum()),
                "usable_target_rows": int((~period_rows["excluded"]).sum()),
                "exclusion_rule": EXCLUSION_RULE,
            }
        )

    unassigned = frame.loc[frame["period"].isin(["invalid_timestamp", "outside_defined_periods"])]
    rows.append(
        {
            "period": "unassigned",
            "start_inclusive": "",
            "end_exclusive": "",
            "expected_hours": 0,
            "observed_rows": len(unassigned),
            "unique_observed_timestamps": int(unassigned["timestamp"].nunique()),
            "missing_timestamps": 0,
            "duplicate_timestamp_groups": int(
                unassigned.loc[unassigned["duplicate_timestamp"], "timestamp"].nunique()
            ),
            "duplicate_rows_excluded": int(unassigned["duplicate_timestamp"].sum()),
            "invalid_target_rows": int((~unassigned["target_valid"]).sum()),
            "invalid_timestamp_rows": int((~unassigned["timestamp_valid"]).sum()),
            "outside_period_rows": int(unassigned["period"].eq("outside_defined_periods").sum()),
            "excluded_rows": int(unassigned["excluded"].sum()),
            "usable_target_rows": int((~unassigned["excluded"]).sum()),
            "exclusion_rule": EXCLUSION_RULE,
        }
    )
    return pd.DataFrame(rows)


def write_data_audit(
    audit: pd.DataFrame, output_path: str | Path = DEFAULT_AUDIT_PATH
) -> Path:
    """Write the compact audit table and return its path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the hourly bike-sharing data.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATA_PATH, help="Path to hour.csv")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_AUDIT_PATH, help="Where to write data_audit.csv"
    )
    args = parser.parse_args()

    frame = load_hourly_data(args.csv)
    audit = build_data_audit(frame)
    output_path = write_data_audit(audit, args.output)

    print(f"Loaded {len(frame):,} hourly records.")
    print(f"Wrote audit summary to: {output_path}")
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()

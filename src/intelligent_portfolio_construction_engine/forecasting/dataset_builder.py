
import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "volatility",
    "current_drawdown",
    "cagr",
    "momentum_factor",
    "beta",
    "sharpe_ratio",
    "sortino_ratio",
]

METADATA_COLUMNS = [
    "symbol",
    "snapshot_date",
    "forecast_target_date",
    "target_date",
    "forecast_horizon_months",
    "actual_horizon_days",
    "model_version",
    "target_model_version",
]

DATASET_COLUMNS = [
    *METADATA_COLUMNS,
    "cluster_id",
    *FEATURE_COLUMNS,
    "target_cluster_id",
]


class ForecastingDatasetBuilder:
    def __init__(
        self,
        forecast_horizon_months: int,
        expected_interval: str | pd.Timedelta = "7D",
    ) -> None:
        if (
            not isinstance(forecast_horizon_months, int)
            or isinstance(forecast_horizon_months, bool)
            or forecast_horizon_months < 1
        ):
            raise ValueError(
                "Forecast horizon must be a positive integer."
            )

        interval = pd.Timedelta(expected_interval)

        if interval <= pd.Timedelta(0):
            raise ValueError(
                "Expected interval must be positive."
            )

        self.forecast_horizon_months = forecast_horizon_months
        self.expected_interval = interval

    def build(
        self,
        behavioral_history: pd.DataFrame,
    ) -> pd.DataFrame:
        history = self._validate_history(behavioral_history)

        records = []

        for symbol, asset_history in history.groupby("symbol"):
            asset_history = asset_history.set_index(
                "snapshot_date"
            )

            snapshot_dates = asset_history.index

            for snapshot_date, source in asset_history.iterrows():
                forecast_target_date = (
                    snapshot_date
                    + pd.DateOffset(
                        months=self.forecast_horizon_months
                    )
                )

                target_position = snapshot_dates.searchsorted(
                    forecast_target_date,
                    side="left",
                )

                if target_position >= len(snapshot_dates):
                    continue

                target_date = snapshot_dates[target_position]

                if (
                    target_date - forecast_target_date
                    > self.expected_interval
                ):
                    continue

                source_position = snapshot_dates.get_loc(
                    snapshot_date
                )

                date_gaps = (
                    snapshot_dates[
                        source_position + 1 : target_position + 1
                    ]
                    - snapshot_dates[
                        source_position : target_position
                    ]
                )

                if (
                    len(date_gaps) == 0
                    or (date_gaps > self.expected_interval).any()
                ):
                    continue

                target = asset_history.loc[target_date]

                record = {
                    "symbol": symbol,
                    "snapshot_date": snapshot_date,
                    "forecast_target_date": forecast_target_date,
                    "target_date": target_date,
                    "forecast_horizon_months": (
                        self.forecast_horizon_months
                    ),
                    "actual_horizon_days": (
                        target_date - snapshot_date
                    ).total_seconds() / 86400,
                    "model_version": source["model_version"],
                    "target_model_version": target["model_version"],
                    "cluster_id": source["cluster_id"],
                    "target_cluster_id": target["cluster_id"],
                }

                record.update(
                    {
                        feature: source[feature]
                        for feature in FEATURE_COLUMNS
                    }
                )

                records.append(record)

        return pd.DataFrame(
            records,
            columns=DATASET_COLUMNS,
        )

    @staticmethod
    def _validate_history(
        behavioral_history: pd.DataFrame,
    ) -> pd.DataFrame:
        required_columns = {
            "symbol",
            "snapshot_date",
            "model_version",
            "cluster_id",
            *FEATURE_COLUMNS,
        }

        missing_columns = (
            required_columns - set(behavioral_history.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {sorted(missing_columns)}"
            )

        history = behavioral_history.copy()

        history["snapshot_date"] = pd.to_datetime(
            history["snapshot_date"]
        )

        if history["snapshot_date"].isna().any():
            raise ValueError(
                "Snapshot dates cannot be missing."
            )

        if history["snapshot_date"].dt.tz is not None:
            raise ValueError(
                "Snapshot dates must use timezone-naive timestamps."
            )

        if history["symbol"].isna().any():
            raise ValueError(
                "Asset symbols cannot be missing."
            )

        if history["model_version"].isna().any():
            raise ValueError(
                "Model versions cannot be missing."
            )

        if history["cluster_id"].isna().any():
            raise ValueError(
                "Cluster IDs cannot be missing."
            )

        if history.duplicated(
            ["symbol", "snapshot_date"]
        ).any():
            raise ValueError(
                "Duplicate asset snapshots detected."
            )

        try:
            feature_values = history[FEATURE_COLUMNS].to_numpy(
                dtype=float
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Forecasting features must be numeric."
            ) from exc

        if not np.isfinite(feature_values).all():
            raise ValueError(
                "Forecasting features must contain finite values."
            )

        return history.sort_values(
            ["symbol", "snapshot_date"],
            ignore_index=True,
        )

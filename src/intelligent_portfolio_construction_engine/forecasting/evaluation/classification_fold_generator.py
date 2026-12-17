from collections.abc import Sequence
from math import isfinite

import pandas as pd

from intelligent_portfolio_construction_engine.config.setting import Settings
from intelligent_portfolio_construction_engine.models.classification_fold import (
    ClassificationFold,
)


class ClassificationFoldGenerator:
    REQUIRED_COLUMNS = {
        "snapshot_date",
        "forecast_horizon_months",
    }

    def __init__(
        self,
        minimum_training_months: int = 24,
        expected_interval: str | pd.Timedelta | None = None,
    ) -> None:
        if (
            not isinstance(minimum_training_months, int)
            or isinstance(minimum_training_months, bool)
            or minimum_training_months < 1
        ):
            raise ValueError(
                "Minimum training months must be a positive integer."
            )

        if expected_interval is None:
            expected_interval = Settings.get_behavioral_expected_interval()

        self.expected_interval = pd.Timedelta(expected_interval)

        if self.expected_interval <= pd.Timedelta(0):
            raise ValueError(
                "Expected interval must be positive."
            )

        self.minimum_training_months = minimum_training_months

    def generate(
        self,
        dataset: pd.DataFrame,
    ) -> Sequence[ClassificationFold]:
        self._validate_dataset(dataset)

        snapshot_dates = pd.to_datetime(
            dataset["snapshot_date"],
            errors="raise",
        )

        if snapshot_dates.isna().any():
            raise ValueError(
                "Snapshot dates must not contain missing values."
            )

        horizons = dataset["forecast_horizon_months"].unique()

        if len(horizons) != 1:
            raise ValueError(
                "Dataset must contain exactly one forecast horizon."
            )

        horizon = horizons[0]

        if isinstance(horizon, bool):
            raise ValueError(
                "Forecast horizon must be a positive integer."
            )

        try:
            numeric_horizon = float(horizon)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Forecast horizon must be a positive integer."
            ) from exc

        if (
            not isfinite(numeric_horizon)
            or not numeric_horizon.is_integer()
            or numeric_horizon < 1
        ):
            raise ValueError(
                "Forecast horizon must be a positive integer."
            )

        forecast_horizon_months = int(numeric_horizon)

        training_start = snapshot_dates.min()
        latest_snapshot = snapshot_dates.max()

        # Allow enough time for the forecast horizon and for the
        # target snapshot to become observable within the expected interval.
        initial_training_period = (
            self.minimum_training_months
            + forecast_horizon_months
        )

        test_start = (
            training_start
            + pd.DateOffset(months=initial_training_period)
            + self.expected_interval
        )

        folds: list[ClassificationFold] = []
        fold_id = 1

        while True:
            test_end = test_start + pd.DateOffset(
                months=forecast_horizon_months
            )

            # Generate only complete test windows.
            if test_end > latest_snapshot + self.expected_interval:
                break

            folds.append(
                ClassificationFold(
                    fold_id=fold_id,
                    training_start=training_start.to_pydatetime(),
                    training_cutoff=test_start.to_pydatetime(),
                    test_start=test_start.to_pydatetime(),
                    test_end=test_end.to_pydatetime(),
                    forecast_horizon_months=forecast_horizon_months,
                )
            )

            fold_id += 1
            test_start = test_end

        return tuple(folds)

    def _validate_dataset(
        self,
        dataset: pd.DataFrame,
    ) -> None:
        if not isinstance(dataset, pd.DataFrame):
            raise TypeError(
                "Dataset must be a pandas DataFrame."
            )

        missing_columns = self.REQUIRED_COLUMNS.difference(
            dataset.columns
        )

        if missing_columns:
            raise ValueError(
                "Dataset is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        if dataset.empty:
            raise ValueError(
                "Dataset must not be empty."
            )

        if dataset["forecast_horizon_months"].isna().any():
            raise ValueError(
                "Forecast horizon must not contain missing values."
            )
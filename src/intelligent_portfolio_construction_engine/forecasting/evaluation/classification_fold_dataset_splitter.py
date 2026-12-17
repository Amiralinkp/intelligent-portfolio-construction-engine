
import pandas as pd

from intelligent_portfolio_construction_engine.models.classification_fold import (
    ClassificationFold,
)


class ClassificationFoldDatasetSplitter:
    REQUIRED_COLUMNS = {
        "snapshot_date",
        "target_date",
        "forecast_horizon_months",
    }

    def __init__(
        self,
        minimum_training_months: int = 24,
    ) -> None:
        if (
            not isinstance(minimum_training_months, int)
            or isinstance(minimum_training_months, bool)
            or minimum_training_months < 1
        ):
            raise ValueError(
                "Minimum training months must be a positive integer."
            )

        self.minimum_training_months = minimum_training_months

    def split(
        self,
        dataset: pd.DataFrame,
        fold: ClassificationFold,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        self._validate_inputs(dataset, fold)

        snapshot_dates = pd.to_datetime(
            dataset["snapshot_date"],
            errors="raise",
        )

        target_dates = pd.to_datetime(
            dataset["target_date"],
            errors="raise",
        )

        training_mask = (
            snapshot_dates.ge(
                pd.Timestamp(fold.training_start)
            )
            & snapshot_dates.lt(
                pd.Timestamp(fold.training_cutoff)
            )
            & target_dates.lt(
                pd.Timestamp(fold.training_cutoff)
            )
        )

        test_mask = (
            snapshot_dates.ge(
                pd.Timestamp(fold.test_start)
            )
            & snapshot_dates.lt(
                pd.Timestamp(fold.test_end)
            )
        )

        training_dataset = dataset.loc[training_mask].copy()
        test_dataset = dataset.loc[test_mask].copy()

        self._validate_split(
            training_dataset=training_dataset,
            test_dataset=test_dataset,
            fold=fold,
        )

        return training_dataset, test_dataset

    def _validate_inputs(
        self,
        dataset: pd.DataFrame,
        fold: ClassificationFold,
    ) -> None:
        if not isinstance(dataset, pd.DataFrame):
            raise TypeError(
                "Dataset must be a pandas DataFrame."
            )

        if not isinstance(fold, ClassificationFold):
            raise TypeError(
                "Fold must be a ClassificationFold instance."
            )

        if dataset.empty:
            raise ValueError(
                "Dataset must not be empty."
            )

        missing_columns = (
            self.REQUIRED_COLUMNS - set(dataset.columns)
        )

        if missing_columns:
            raise ValueError(
                "Dataset is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        if dataset[list(self.REQUIRED_COLUMNS)].isna().any().any():
            raise ValueError(
                "Required dataset fields cannot contain missing values."
            )

        snapshot_dates = pd.to_datetime(
            dataset["snapshot_date"],
            errors="raise",
        )

        target_dates = pd.to_datetime(
            dataset["target_date"],
            errors="raise",
        )

        dataset_timezone_awareness = {
            date.utcoffset() is not None
            for date in (
                snapshot_dates.tolist()
                + target_dates.tolist()
            )
        }

        fold_timezone_awareness = {
            date.utcoffset() is not None
            for date in (
                fold.training_start,
                fold.training_cutoff,
                fold.test_start,
                fold.test_end,
            )
        }

        if len(dataset_timezone_awareness) > 1:
            raise ValueError(
                "Dataset dates must use consistent timezone awareness."
            )

        if (
            dataset_timezone_awareness
            != fold_timezone_awareness
        ):
            raise ValueError(
                "Dataset and Fold dates must use consistent "
                "timezone awareness."
            )

        horizons = pd.to_numeric(
            dataset["forecast_horizon_months"],
            errors="raise",
        )

        if (
            horizons.isna().any()
            or (horizons <= 0).any()
            or not horizons.mod(1).eq(0).all()
        ):
            raise ValueError(
                "Forecast horizons must be positive integers."
            )

        if not horizons.eq(
            fold.forecast_horizon_months
        ).all():
            raise ValueError(
                "Dataset forecast horizon does not match the Fold."
            )

    def _validate_split(
        self,
        training_dataset: pd.DataFrame,
        test_dataset: pd.DataFrame,
        fold: ClassificationFold,
    ) -> None:
        if training_dataset.empty:
            raise ValueError(
                "Training dataset cannot be empty."
            )

        if test_dataset.empty:
            raise ValueError(
                "Test dataset cannot be empty."
            )

        training_snapshot_dates = pd.to_datetime(
            training_dataset["snapshot_date"]
        )

        training_target_dates = pd.to_datetime(
            training_dataset["target_date"]
        )

        test_snapshot_dates = pd.to_datetime(
            test_dataset["snapshot_date"]
        )

        if not training_target_dates.lt(
            pd.Timestamp(fold.training_cutoff)
        ).all():
            raise ValueError(
                "Training dataset contains immature target labels."
            )

        if not training_snapshot_dates.ge(
            pd.Timestamp(fold.training_start)
        ).all() or not training_snapshot_dates.lt(
            pd.Timestamp(fold.training_cutoff)
        ).all():
            raise ValueError(
                "Training snapshots fall outside the Fold training period."
            )

        if not test_snapshot_dates.ge(
            pd.Timestamp(fold.test_start)
        ).all() or not test_snapshot_dates.lt(
            pd.Timestamp(fold.test_end)
        ).all():
            raise ValueError(
                "Test snapshots fall outside the Fold test period."
            )

        first_training_snapshot = training_snapshot_dates.min()
        last_training_snapshot = training_snapshot_dates.max()

        minimum_training_end = (
            first_training_snapshot
            + pd.DateOffset(
                months=self.minimum_training_months
            )
        )

        if last_training_snapshot < minimum_training_end:
            raise ValueError(
                "Training dataset does not contain the minimum "
                f"{self.minimum_training_months} months of "
                "matured historical data."
            )

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from intelligent_portfolio_construction_engine.forecasting.temporal_sequence_dataset import (
    TemporalSequenceDataset,
    TemporalSequenceSample,
)


@dataclass(frozen=True)
class TemporalSequenceFold:
    fold_id: int
    training_start: datetime
    training_cutoff: datetime
    test_start: datetime
    test_end: datetime

    def __post_init__(self) -> None:
        if self.fold_id < 1:
            raise ValueError("Fold ID must be positive.")
        if not (
            self.training_start < self.training_cutoff
            and self.training_cutoff == self.test_start
            and self.test_start < self.test_end
        ):
            raise ValueError("Temporal fold dates are inconsistent.")


@dataclass(frozen=True)
class TemporalSequenceFoldData:
    training_samples: tuple[TemporalSequenceSample, ...]
    initial_history: pd.DataFrame
    actual_test_path: pd.DataFrame
    fold: TemporalSequenceFold

    def __post_init__(self) -> None:
        if not self.training_samples:
            raise ValueError("Training samples cannot be empty.")
        if self.initial_history.empty:
            raise ValueError("Initial history cannot be empty.")
        if self.actual_test_path.empty:
            raise ValueError("Actual test path cannot be empty.")
        if (self.initial_history["snapshot_date"] > self.fold.training_cutoff).any():
            raise ValueError("Initial history contains observations after cutoff.")
        if (self.actual_test_path["snapshot_date"] <= self.fold.training_cutoff).any():
            raise ValueError("Test path contains observations at or before cutoff.")
        if (self.actual_test_path["snapshot_date"] > self.fold.test_end).any():
            raise ValueError("Test path extends beyond the test window.")


class TemporalSequenceFoldGenerator:
    """Expanding-window folds: 24-month initial train, 6-month test, 6-month step."""

    def __init__(
        self,
        minimum_training_months: int = 24,
        test_window_months: int = 6,
        step_months: int = 6,
    ) -> None:
        for name, value in (
            ("minimum_training_months", minimum_training_months),
            ("test_window_months", test_window_months),
            ("step_months", step_months),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")

        self.minimum_training_months = minimum_training_months
        self.test_window_months = test_window_months
        self.step_months = step_months

    def generate(self, behavioral_history: pd.DataFrame) -> tuple[TemporalSequenceFold, ...]:
        history = self._validate_history(behavioral_history)
        earliest = history["snapshot_date"].min()
        latest = history["snapshot_date"].max()
        cutoff = earliest + pd.DateOffset(months=self.minimum_training_months)
        folds: list[TemporalSequenceFold] = []
        fold_id = 1

        while True:
            test_end = cutoff + pd.DateOffset(months=self.test_window_months)
            if test_end > latest:
                break

            folds.append(
                TemporalSequenceFold(
                    fold_id=fold_id,
                    training_start=earliest.to_pydatetime(),
                    training_cutoff=cutoff.to_pydatetime(),
                    test_start=cutoff.to_pydatetime(),
                    test_end=test_end.to_pydatetime(),
                )
            )
            fold_id += 1
            cutoff += pd.DateOffset(months=self.step_months)

        return tuple(folds)

    @staticmethod
    def _validate_history(history: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(history, pd.DataFrame):
            raise TypeError("Behavioral history must be a pandas DataFrame.")
        required = {"symbol", "snapshot_date"}
        missing = required.difference(history.columns)
        if missing:
            raise ValueError(f"Behavioral history is missing columns: {sorted(missing)}")
        if history.empty:
            raise ValueError("Behavioral history cannot be empty.")

        result = history.copy()
        result["snapshot_date"] = pd.to_datetime(
            result["snapshot_date"],
            errors="raise",
        )
        if result["snapshot_date"].isna().any():
            raise ValueError("Snapshot dates cannot be missing.")
        if result["snapshot_date"].dt.tz is not None:
            raise ValueError("Snapshot dates must be timezone-naive.")
        if result.duplicated(["symbol", "snapshot_date"]).any():
            raise ValueError("Duplicate symbol/snapshot-date rows detected.")
        return result.sort_values(["symbol", "snapshot_date"], ignore_index=True)


class TemporalSequenceFoldSplitter:
    """Splits next-step samples by target observability and isolates the test path."""

    def split(
        self,
        behavioral_history: pd.DataFrame,
        sequence_dataset: TemporalSequenceDataset,
        fold: TemporalSequenceFold,
    ) -> TemporalSequenceFoldData:
        history = TemporalSequenceFoldGenerator._validate_history(behavioral_history)
        cutoff = pd.Timestamp(fold.training_cutoff)
        test_end = pd.Timestamp(fold.test_end)

        training_samples = tuple(
            sample
            for sample in sequence_dataset.samples
            if sample.target_date <= cutoff
            and sample.source_date >= pd.Timestamp(fold.training_start)
        )

        initial_history = history.loc[
            history["snapshot_date"] <= cutoff
        ].copy()
        actual_test_path = history.loc[
            (history["snapshot_date"] > cutoff)
            & (history["snapshot_date"] <= test_end)
        ].copy()

        if not training_samples:
            raise ValueError("No observable next-step training samples exist for this fold.")

        if initial_history.empty:
            raise ValueError("No initial history exists before the fold cutoff.")

        if actual_test_path.empty:
            raise ValueError("No actual observations exist in the fold test window.")

        return TemporalSequenceFoldData(
            training_samples=training_samples,
            initial_history=initial_history,
            actual_test_path=actual_test_path,
            fold=fold,
        )

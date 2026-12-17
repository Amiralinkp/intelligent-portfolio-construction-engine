from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd


FEATURE_COLUMNS = (
    "volatility",
    "current_drawdown",
    "cagr",
    "momentum_factor",
    "beta",
    "sharpe_ratio",
    "sortino_ratio",
)


@dataclass(frozen=True)
class TemporalSequenceSample:
    """An expanding historical sequence and its next-week feature target."""

    symbol: str
    source_date: pd.Timestamp
    target_date: pd.Timestamp
    input_features: np.ndarray
    input_cluster_ids: tuple[object, ...]
    input_dates: tuple[pd.Timestamp, ...]
    input_model_versions: tuple[object, ...]
    target_features: np.ndarray
    source_cluster_id: object
    target_cluster_id: object
    source_model_version: object
    target_model_version: object

    def __post_init__(self) -> None:
        if self.target_date <= self.source_date:
            raise ValueError("Target date must be after source date.")

        if self.input_features.ndim != 2:
            raise ValueError("Input features must be a two-dimensional array.")

        if self.input_features.shape[1] != len(FEATURE_COLUMNS):
            raise ValueError("Input sequence must contain all seven features.")

        if self.input_features.shape[0] != len(self.input_cluster_ids):
            raise ValueError("Each input snapshot must have one cluster ID.")

        if self.input_features.shape[0] != len(self.input_dates):
            raise ValueError("Each input snapshot must have one date.")

        if self.input_features.shape[0] != len(self.input_model_versions):
            raise ValueError("Each input snapshot must have one model version.")

        if self.target_features.shape != (len(FEATURE_COLUMNS),):
            raise ValueError("Target must contain exactly seven features.")

        if not np.isfinite(self.input_features).all():
            raise ValueError("Input sequence contains non-finite values.")

        if not np.isfinite(self.target_features).all():
            raise ValueError("Target features contain non-finite values.")


@dataclass(frozen=True)
class TemporalSequenceDataset:
    samples: tuple[TemporalSequenceSample, ...]

    def __post_init__(self) -> None:
        if not self.samples:
            raise ValueError("Temporal sequence dataset cannot be empty.")


class TemporalSequenceDatasetBuilder:
    REQUIRED_COLUMNS: ClassVar[set[str]] = {
        "symbol",
        "snapshot_date",
        "model_version",
        "cluster_id",
        *FEATURE_COLUMNS,
    }

    def __init__(
        self,
        expected_interval: str | pd.Timedelta = "7D",
    ) -> None:
        self.expected_interval = pd.Timedelta(expected_interval)
        if self.expected_interval <= pd.Timedelta(0):
            raise ValueError("Expected interval must be positive.")

    def build(self, behavioral_history: pd.DataFrame) -> TemporalSequenceDataset:
        history = self._validate_history(behavioral_history)
        samples: list[TemporalSequenceSample] = []

        for symbol, asset_history in history.groupby("symbol", sort=False):
            asset_history = asset_history.reset_index(drop=True)
            segment_start = 0

            for target_position in range(1, len(asset_history)):
                source_position = target_position - 1
                source_date = asset_history.at[source_position, "snapshot_date"]
                target_date = asset_history.at[target_position, "snapshot_date"]
                gap = target_date - source_date

                if gap <= pd.Timedelta(0):
                    raise ValueError("Snapshot dates must be strictly increasing per symbol.")

                if gap > self.expected_interval:
                    segment_start = target_position
                    continue

                sequence = asset_history.iloc[segment_start : source_position + 1]
                target = asset_history.iloc[target_position]

                samples.append(
                    TemporalSequenceSample(
                        symbol=str(symbol),
                        source_date=source_date,
                        target_date=target_date,
                        input_features=sequence[list(FEATURE_COLUMNS)].to_numpy(
                            dtype=float,
                            copy=True,
                        ),
                        input_cluster_ids=tuple(sequence["cluster_id"].tolist()),
                        input_dates=tuple(sequence["snapshot_date"].tolist()),
                        input_model_versions=tuple(sequence["model_version"].tolist()),
                        target_features=target[list(FEATURE_COLUMNS)].to_numpy(
                            dtype=float,
                            copy=True,
                        ),
                        source_cluster_id=asset_history.at[source_position, "cluster_id"],
                        target_cluster_id=target["cluster_id"],
                        source_model_version=asset_history.at[source_position, "model_version"],
                        target_model_version=target["model_version"],
                    )
                )

        if not samples:
            raise ValueError(
                "No consecutive weekly transitions were available to build sequences."
            )

        return TemporalSequenceDataset(samples=tuple(samples))

    @classmethod
    def _validate_history(cls, history: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(history, pd.DataFrame):
            raise TypeError("Behavioral history must be a pandas DataFrame.")

        missing = cls.REQUIRED_COLUMNS.difference(history.columns)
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

        for column in ("symbol", "model_version", "cluster_id"):
            if result[column].isna().any():
                raise ValueError(f"{column} cannot contain missing values.")

        try:
            feature_values = result[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("All seven behavioral features must be numeric.") from exc

        if not np.isfinite(feature_values).all():
            raise ValueError("Behavioral features must contain finite values.")

        if result.duplicated(["symbol", "snapshot_date"]).any():
            raise ValueError("Duplicate symbol/snapshot-date rows detected.")

        return result.sort_values(
            ["symbol", "snapshot_date"],
            ignore_index=True,
        )

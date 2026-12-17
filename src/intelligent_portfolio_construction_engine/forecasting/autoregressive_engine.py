from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from intelligent_portfolio_construction_engine.forecasting.temporal_sequence_dataset import (
    FEATURE_COLUMNS,
    TemporalSequenceSample,
)
from intelligent_portfolio_construction_engine.models.clustering_model_artifact import (
    ClusteringModelArtifact,
)


@dataclass(frozen=True)
class TemporalSequenceContext:
    """Known and recursively predicted observations available at one forecast step."""

    features: np.ndarray
    cluster_ids: tuple[int, ...]
    dates: tuple[pd.Timestamp, ...]
    model_versions: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.features.ndim != 2:
            raise ValueError("Context features must be a two-dimensional array.")
        if self.features.shape[1] != len(FEATURE_COLUMNS):
            raise ValueError("Context must contain all seven behavioral features.")
        row_count = self.features.shape[0]
        if row_count == 0:
            raise ValueError("Forecast context cannot be empty.")
        if not (
            row_count == len(self.cluster_ids)
            == len(self.dates)
            == len(self.model_versions)
        ):
            raise ValueError("Context features, IDs, dates, and versions must align.")
        if not np.isfinite(self.features).all():
            raise ValueError("Context contains non-finite feature values.")
        if any(right <= left for left, right in zip(self.dates, self.dates[1:])):
            raise ValueError("Context dates must be strictly increasing.")


class NextStepFeatureForecaster(Protocol):
    """Interface implemented by each trainable next-week feature model."""

    def fit(self, samples: Sequence[TemporalSequenceSample]) -> None:
        """Fit using observable next-week training samples only."""

    def predict_next(self, context: TemporalSequenceContext) -> np.ndarray:
        """Return the seven predicted features for the next observation."""


@dataclass(frozen=True)
class AutoregressiveForecastResult:
    predictions: pd.DataFrame
    origin_date: pd.Timestamp
    clustering_model_version: str
    steps: int

    def __post_init__(self) -> None:
        required = {
            "symbol",
            "forecast_step",
            "snapshot_date",
            "clustering_model_version",
            "raw_cluster_id",
            "cluster_id",
            *FEATURE_COLUMNS,
        }
        missing = required.difference(self.predictions.columns)
        if missing:
            raise ValueError(f"Forecast output is missing columns: {sorted(missing)}")
        if self.predictions.empty:
            raise ValueError("Forecast output cannot be empty.")
        if self.steps < 1:
            raise ValueError("Forecast steps must be positive.")
        if self.predictions.isna().any().any():
            raise ValueError("Forecast output cannot contain missing values.")
        if self.predictions.duplicated(["symbol", "forecast_step"]).any():
            raise ValueError("Forecast output contains duplicate symbol/step rows.")


class AutoregressiveForecastingEngine:
    """Train a next-step forecaster and recursively generate a weekly feature/cluster path.

    The clustering artifact is deliberately fixed for the complete rollout. Actual
    observations after ``origin_date`` are never passed to ``forecast``.
    """

    REQUIRED_HISTORY_COLUMNS = {
        "symbol",
        "snapshot_date",
        "model_version",
        "cluster_id",
        *FEATURE_COLUMNS,
    }

    def __init__(
        self,
        forecaster: NextStepFeatureForecaster,
        clustering_artifact: ClusteringModelArtifact,
        expected_interval: str | pd.Timedelta = "7D",
    ) -> None:
        self.forecaster = forecaster
        self.clustering_artifact = clustering_artifact
        self.expected_interval = pd.Timedelta(expected_interval)
        if self.expected_interval <= pd.Timedelta(0):
            raise ValueError("Expected interval must be positive.")
        if tuple(self.clustering_artifact.feature_columns) != tuple(FEATURE_COLUMNS):
            raise ValueError(
                "Clustering artifact feature order must match the seven forecasting features."
            )
        self._is_fitted = False

    def fit(
        self,
        training_samples: Sequence[TemporalSequenceSample],
        training_cutoff: str | pd.Timestamp,
    ) -> None:
        cutoff = self._as_timestamp(training_cutoff)
        if not training_samples:
            raise ValueError("Training samples cannot be empty.")
        future_targets = [sample.target_date for sample in training_samples if sample.target_date > cutoff]
        if future_targets:
            raise ValueError(
                "Training samples contain targets after the training cutoff."
            )
        if self.clustering_artifact.training_cutoff > cutoff:
            raise ValueError(
                "Clustering artifact was trained after the forecasting cutoff."
            )
        self.forecaster.fit(tuple(training_samples))
        self._is_fitted = True

    def forecast(
        self,
        initial_history: pd.DataFrame,
        origin_date: str | pd.Timestamp,
        steps: int = 26,
    ) -> AutoregressiveForecastResult:
        if not self._is_fitted:
            raise RuntimeError("The forecasting engine must be fitted before forecasting.")
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError("Forecast steps must be a positive integer.")

        origin = self._as_timestamp(origin_date)
        history = self._validate_history(initial_history)
        if (history["snapshot_date"] > origin).any():
            raise ValueError("Initial history contains observations after forecast origin.")
        if self.clustering_artifact.training_cutoff > origin:
            raise ValueError("Clustering artifact contains information after forecast origin.")

        rows: list[dict[str, object]] = []
        for symbol, symbol_history in history.groupby("symbol", sort=False):
            known_context = self._last_contiguous_context(symbol_history)
            context = known_context

            for step in range(1, steps + 1):
                predicted_features = np.asarray(
                    self.forecaster.predict_next(context),
                    dtype=float,
                )
                if predicted_features.shape != (len(FEATURE_COLUMNS),):
                    raise ValueError(
                        "Forecaster must return exactly seven feature values per step."
                    )
                if not np.isfinite(predicted_features).all():
                    raise ValueError("Forecaster returned non-finite feature values.")

                feature_frame = pd.DataFrame(
                    [predicted_features],
                    columns=FEATURE_COLUMNS,
                )
                assigned = self.clustering_artifact.predict_with_ids(feature_frame)
                raw_cluster_id = int(assigned.iloc[0]["raw_cluster_id"])
                canonical_cluster_id = int(assigned.iloc[0]["cluster_id"])
                forecast_date = context.dates[-1] + self.expected_interval

                row: dict[str, object] = {
                    "symbol": str(symbol),
                    "forecast_step": step,
                    "snapshot_date": forecast_date,
                    "clustering_model_version": self.clustering_artifact.model_version,
                    "raw_cluster_id": raw_cluster_id,
                    "cluster_id": canonical_cluster_id,
                }
                row.update(
                    {
                        feature: float(value)
                        for feature, value in zip(
                            FEATURE_COLUMNS,
                            predicted_features,
                            strict=True,
                        )
                    }
                )
                rows.append(row)

                context = self._append_prediction(
                    context=context,
                    features=predicted_features,
                    cluster_id=canonical_cluster_id,
                    forecast_date=forecast_date,
                )

        predictions = pd.DataFrame(rows)
        return AutoregressiveForecastResult(
            predictions=predictions,
            origin_date=origin,
            clustering_model_version=self.clustering_artifact.model_version,
            steps=steps,
        )

    @classmethod
    def _validate_history(cls, history: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(history, pd.DataFrame):
            raise TypeError("Initial history must be a pandas DataFrame.")
        missing = cls.REQUIRED_HISTORY_COLUMNS.difference(history.columns)
        if missing:
            raise ValueError(f"Initial history is missing columns: {sorted(missing)}")
        if history.empty:
            raise ValueError("Initial history cannot be empty.")

        result = history.copy()
        result["snapshot_date"] = pd.to_datetime(result["snapshot_date"], errors="raise")
        if result["snapshot_date"].isna().any():
            raise ValueError("Snapshot dates cannot be missing.")
        if result["snapshot_date"].dt.tz is not None:
            raise ValueError("Snapshot dates must be timezone-naive.")
        if result[["symbol", "model_version", "cluster_id"]].isna().any().any():
            raise ValueError("Symbol, model version, and cluster ID cannot be missing.")
        try:
            values = result[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("All seven behavioral features must be numeric.") from exc
        if not np.isfinite(values).all():
            raise ValueError("Initial history contains non-finite feature values.")
        if result.duplicated(["symbol", "snapshot_date"]).any():
            raise ValueError("Duplicate symbol/snapshot-date rows detected.")
        return result.sort_values(["symbol", "snapshot_date"], ignore_index=True)

    def _last_contiguous_context(self, symbol_history: pd.DataFrame) -> TemporalSequenceContext:
        ordered = symbol_history.sort_values("snapshot_date", ignore_index=True)
        dates = ordered["snapshot_date"].tolist()
        segment_start = 0
        for position in range(1, len(dates)):
            if dates[position] - dates[position - 1] != self.expected_interval:
                segment_start = position
        segment = ordered.iloc[segment_start:]
        return TemporalSequenceContext(
            features=segment[list(FEATURE_COLUMNS)].to_numpy(dtype=float, copy=True),
            cluster_ids=tuple(int(value) for value in segment["cluster_id"]),
            dates=tuple(pd.Timestamp(value) for value in segment["snapshot_date"]),
            model_versions=tuple(str(value) for value in segment["model_version"]),
        )

    @staticmethod
    def _append_prediction(
        context: TemporalSequenceContext,
        features: np.ndarray,
        cluster_id: int,
        forecast_date: pd.Timestamp,
    ) -> TemporalSequenceContext:
        return TemporalSequenceContext(
            features=np.vstack([context.features, features]),
            cluster_ids=(*context.cluster_ids, cluster_id),
            dates=(*context.dates, forecast_date),
            model_versions=(
                *context.model_versions,
                "autoregressive_prediction",
            ),
        )

    @staticmethod
    def _as_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp) or timestamp.tz is not None:
            raise ValueError("Dates must be valid timezone-naive timestamps.")
        return timestamp

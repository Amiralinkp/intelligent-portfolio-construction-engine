from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intelligent_portfolio_construction_engine.forecasting.autoregressive_engine import (
    AutoregressiveForecastingEngine,
    TemporalSequenceContext,
)
from intelligent_portfolio_construction_engine.forecasting.temporal_sequence_dataset import (
    FEATURE_COLUMNS,
    TemporalSequenceSample,
)
from intelligent_portfolio_construction_engine.models.clustering_model_artifact import (
    ClusteringModelArtifact,
)


class DummyForecaster:
    def __init__(self) -> None:
        self.fitted_samples = None
        self.calls = 0

    def fit(self, samples) -> None:
        self.fitted_samples = tuple(samples)

    def predict_next(self, context: TemporalSequenceContext) -> np.ndarray:
        self.calls += 1
        return context.features[-1] + 0.01


class DummyScaler:
    scale_ = np.ones(len(FEATURE_COLUMNS))

    def transform(self, values):
        return np.asarray(values)


class DummyEstimator:
    def predict(self, values):
        return np.zeros(len(values), dtype=int)


def make_artifact() -> ClusteringModelArtifact:
    return ClusteringModelArtifact(
        estimator=DummyEstimator(),
        scaler=DummyScaler(),
        feature_columns=tuple(FEATURE_COLUMNS),
        model_name="dummy",
        n_clusters=2,
        training_cutoff=pd.Timestamp("2024-12-31"),
        model_version="wf-v1",
        metadata={"cluster_id_mapping": {0: 7, 1: 8}},
    )


def make_sample(target_date: str = "2024-12-29") -> TemporalSequenceSample:
    features = np.zeros((2, len(FEATURE_COLUMNS)), dtype=float)
    return TemporalSequenceSample(
        symbol="AAA",
        source_date=pd.Timestamp("2024-12-22"),
        target_date=pd.Timestamp(target_date),
        input_features=features,
        input_cluster_ids=(7, 7),
        input_dates=(pd.Timestamp("2024-12-15"), pd.Timestamp("2024-12-22")),
        input_model_versions=("wf-v1", "wf-v1"),
        target_features=np.zeros(len(FEATURE_COLUMNS)),
        source_cluster_id=7,
        target_cluster_id=7,
        source_model_version="wf-v1",
        target_model_version="wf-v1",
    )


def make_history() -> pd.DataFrame:
    dates = pd.date_range("2024-12-03", periods=5, freq="7D")
    data = {
        "symbol": ["AAA"] * len(dates),
        "snapshot_date": dates,
        "model_version": ["wf-v1"] * len(dates),
        "cluster_id": [7] * len(dates),
    }
    for feature in FEATURE_COLUMNS:
        data[feature] = np.arange(len(dates), dtype=float)
    return pd.DataFrame(data)


def make_engine() -> tuple[AutoregressiveForecastingEngine, DummyForecaster]:
    forecaster = DummyForecaster()
    engine = AutoregressiveForecastingEngine(
        forecaster=forecaster,
        clustering_artifact=make_artifact(),
    )
    return engine, forecaster


def test_rollout_recursively_generates_weekly_canonical_cluster_path() -> None:
    engine, forecaster = make_engine()
    engine.fit([make_sample()], training_cutoff="2024-12-31")

    result = engine.forecast(
        initial_history=make_history(),
        origin_date="2024-12-31",
        steps=4,
    )

    assert len(result.predictions) == 4
    assert result.predictions["forecast_step"].tolist() == [1, 2, 3, 4]
    assert result.predictions["cluster_id"].tolist() == [7, 7, 7, 7]
    assert result.predictions["snapshot_date"].tolist() == list(
        pd.date_range("2025-01-07", periods=4, freq="7D")
    )
    assert forecaster.calls == 4
    assert result.clustering_model_version == "wf-v1"


def test_rollout_supports_full_six_month_weekly_horizon() -> None:
    engine, forecaster = make_engine()
    engine.fit([make_sample()], training_cutoff="2024-12-31")

    result = engine.forecast(
        initial_history=make_history(),
        origin_date="2024-12-31",
        steps=26,
    )

    assert len(result.predictions) == 26
    assert result.predictions["forecast_step"].iloc[-1] == 26
    assert result.predictions["snapshot_date"].iloc[-1] == pd.Timestamp("2025-07-01")
    assert forecaster.calls == 26


def test_fit_rejects_training_targets_after_cutoff() -> None:
    engine, _ = make_engine()
    with pytest.raises(ValueError, match="after the training cutoff"):
        engine.fit([make_sample("2025-01-05")], training_cutoff="2024-12-31")


def test_fit_rejects_clustering_artifact_trained_after_cutoff() -> None:
    engine, _ = make_engine()
    with pytest.raises(ValueError, match="after the forecasting cutoff"):
        engine.fit([make_sample()], training_cutoff="2024-12-30")


def test_forecast_rejects_future_observations_in_initial_history() -> None:
    engine, _ = make_engine()
    engine.fit([make_sample()], training_cutoff="2024-12-31")
    history = make_history()
    history.loc[history.index[-1], "snapshot_date"] = pd.Timestamp("2025-01-01")

    with pytest.raises(ValueError, match="after forecast origin"):
        engine.forecast(history, origin_date="2024-12-31", steps=2)


def test_forecast_requires_fit() -> None:
    engine, _ = make_engine()
    with pytest.raises(RuntimeError, match="must be fitted"):
        engine.forecast(make_history(), origin_date="2024-12-31", steps=2)


def test_forecast_rejects_invalid_predicted_feature_shape() -> None:
    class InvalidForecaster(DummyForecaster):
        def predict_next(self, context):
            return np.zeros(3)

    forecaster = InvalidForecaster()
    engine = AutoregressiveForecastingEngine(forecaster, make_artifact())
    engine.fit([make_sample()], training_cutoff="2024-12-31")
    with pytest.raises(ValueError, match="exactly seven"):
        engine.forecast(make_history(), origin_date="2024-12-31", steps=1)

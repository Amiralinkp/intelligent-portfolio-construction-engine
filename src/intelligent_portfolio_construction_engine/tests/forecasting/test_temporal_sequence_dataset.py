import numpy as np
import pandas as pd
import pytest

from intelligent_portfolio_construction_engine.forecasting.temporal_sequence_dataset import (
    FEATURE_COLUMNS,
    TemporalSequenceDatasetBuilder,
)


def make_history(dates: pd.DatetimeIndex) -> pd.DataFrame:
    records = []
    for position, date in enumerate(dates):
        record = {
            "symbol": "AAA",
            "snapshot_date": date,
            "model_version": "wf-v1",
            "cluster_id": position % 3,
        }
        record.update({feature: float(position + index) for index, feature in enumerate(FEATURE_COLUMNS)})
        records.append(record)
    return pd.DataFrame(records)


def test_builder_creates_expanding_sequences_and_next_step_targets() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="7D")
    dataset = TemporalSequenceDatasetBuilder().build(make_history(dates))

    assert len(dataset.samples) == 4
    assert dataset.samples[0].input_features.shape == (1, 7)
    assert dataset.samples[-1].input_features.shape == (4, 7)
    assert dataset.samples[-1].source_date == dates[-2]
    assert dataset.samples[-1].target_date == dates[-1]
    np.testing.assert_array_equal(
        dataset.samples[-1].target_features,
        make_history(dates).iloc[-1][list(FEATURE_COLUMNS)].to_numpy(dtype=float),
    )


def test_builder_starts_new_sequence_after_large_gap() -> None:
    dates = pd.DatetimeIndex(
        ["2024-01-01", "2024-01-08", "2024-01-15", "2024-02-15", "2024-02-22"]
    )
    dataset = TemporalSequenceDatasetBuilder().build(make_history(dates))

    assert len(dataset.samples) == 3
    assert dataset.samples[-1].input_features.shape == (1, 7)


def test_builder_rejects_duplicate_snapshots() -> None:
    history = make_history(pd.date_range("2024-01-01", periods=2, freq="7D"))
    history = pd.concat([history, history.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate"):
        TemporalSequenceDatasetBuilder().build(history)

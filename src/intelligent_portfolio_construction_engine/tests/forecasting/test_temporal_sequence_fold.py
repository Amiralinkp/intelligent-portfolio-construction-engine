from datetime import datetime

import pandas as pd
import pytest

from intelligent_portfolio_construction_engine.forecasting.evaluation.temporal_sequence_fold import (
    TemporalSequenceFoldGenerator,
    TemporalSequenceFoldSplitter,
)
from intelligent_portfolio_construction_engine.forecasting.temporal_sequence_dataset import (
    FEATURE_COLUMNS,
    TemporalSequenceDatasetBuilder,
)


def make_history() -> pd.DataFrame:
    dates = pd.date_range("2020-01-06", "2023-12-25", freq="7D")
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


def test_generator_uses_two_year_initial_train_and_six_month_windows() -> None:
    history = make_history()
    folds = TemporalSequenceFoldGenerator().generate(history)

    assert len(folds) >= 3
    assert folds[0].training_start == datetime(2020, 1, 6)
    assert folds[0].training_cutoff == datetime(2022, 1, 6)
    assert folds[0].test_end == datetime(2022, 7, 6)
    assert folds[1].training_cutoff == datetime(2022, 7, 6)
    assert folds[1].test_end == datetime(2023, 1, 6)


def test_splitter_excludes_unobservable_targets_from_training() -> None:
    history = make_history()
    dataset = TemporalSequenceDatasetBuilder().build(history)
    fold = TemporalSequenceFoldGenerator().generate(history)[0]
    split = TemporalSequenceFoldSplitter().split(history, dataset, fold)

    cutoff = pd.Timestamp(fold.training_cutoff)
    assert all(sample.target_date <= cutoff for sample in split.training_samples)
    assert (split.initial_history["snapshot_date"] <= cutoff).all()
    assert (split.actual_test_path["snapshot_date"] > cutoff).all()
    assert (split.actual_test_path["snapshot_date"] <= pd.Timestamp(fold.test_end)).all()
    assert split.initial_history["snapshot_date"].max() <= cutoff
    assert (cutoff - split.initial_history["snapshot_date"].max()).days <= 7


def test_fold_generator_rejects_duplicate_asset_dates() -> None:
    history = make_history()
    history = pd.concat([history, history.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate"):
        TemporalSequenceFoldGenerator().generate(history)

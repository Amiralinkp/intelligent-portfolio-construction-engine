
import pandas as pd
import pytest

from intelligent_portfolio_construction_engine.forecasting.dataset_builder import (
    DATASET_COLUMNS,
    ForecastingDatasetBuilder,
)


FEATURE_COLUMNS = [
    "volatility",
    "current_drawdown",
    "cagr",
    "momentum_factor",
    "beta",
    "sharpe_ratio",
    "sortino_ratio",
]


def create_history(
    dates: pd.DatetimeIndex,
    symbol: str = "BTC",
) -> pd.DataFrame:
    records = []

    for index, date in enumerate(dates):
        record = {
            "symbol": symbol,
            "snapshot_date": date,
            "model_version": "v1",
            "cluster_id": index % 3,
        }

        record.update(
            {
                feature: float(index + 1)
                for feature in FEATURE_COLUMNS
            }
        )

        records.append(record)

    return pd.DataFrame(records)


def test_builder_generates_calendar_month_targets() -> None:
    dates = pd.date_range(
        "2024-01-01",
        "2024-07-01",
        freq="7D",
    )

    history = create_history(dates)

    builder = ForecastingDatasetBuilder(
        forecast_horizon_months=3,
    )

    dataset = builder.build(history)

    assert not dataset.empty
    assert (
        dataset["forecast_horizon_months"] == 3
    ).all()

    first_row = dataset.iloc[0]

    assert first_row["snapshot_date"] == pd.Timestamp(
        "2024-01-01"
    )

    assert first_row["forecast_target_date"] == pd.Timestamp(
        "2024-04-01"
    )

    assert first_row["target_date"] >= first_row[
        "forecast_target_date"
    ]

    assert first_row["actual_horizon_days"] >= 91


def test_builder_supports_multiple_forecast_horizons() -> None:
    dates = pd.date_range(
        "2024-01-01",
        "2025-07-01",
        freq="7D",
    )

    history = create_history(dates)

    short_dataset = ForecastingDatasetBuilder(
        forecast_horizon_months=3,
    ).build(history)

    long_dataset = ForecastingDatasetBuilder(
        forecast_horizon_months=6,
    ).build(history)

    assert (
        short_dataset["forecast_horizon_months"] == 3
    ).all()

    assert (
        long_dataset["forecast_horizon_months"] == 6
    ).all()

    assert (
        short_dataset["forecast_target_date"].iloc[0]
        < long_dataset["forecast_target_date"].iloc[0]
    )


def test_builder_preserves_model_version_metadata() -> None:
    dates = pd.date_range(
        "2024-01-01",
        "2024-07-01",
        freq="7D",
    )

    history = create_history(dates)

    history.loc[
        history["snapshot_date"] >= pd.Timestamp("2024-04-01"),
        "model_version",
    ] = "v2"

    dataset = ForecastingDatasetBuilder(
        forecast_horizon_months=3,
    ).build(history)

    assert not dataset.empty

    first_row = dataset.loc[
    dataset["snapshot_date"] == pd.Timestamp("2024-01-01")].iloc[0]

    assert first_row["model_version"] == "v1"
    assert first_row["target_model_version"] == "v2"


def test_builder_skips_missing_snapshots() -> None:
    dates = pd.date_range(
        "2024-01-01",
        "2024-07-01",
        freq="7D",
    )

    history = create_history(dates)

    missing_date = pd.Timestamp("2024-02-05")

    history = history[
        history["snapshot_date"] != missing_date
    ]

    builder = ForecastingDatasetBuilder(
        forecast_horizon_months=3,
    )

    dataset = builder.build(history)

    affected_source = pd.Timestamp("2024-01-29")

    assert affected_source not in set(
        dataset["snapshot_date"]
    )


def test_builder_skips_when_target_is_too_far_from_expected_date() -> None:
    dates = pd.date_range(
        "2024-01-01",
        "2024-07-01",
        freq="7D",
    )

    history = create_history(dates)
    history = history[
    ~history["snapshot_date"].isin(
        [
            pd.Timestamp("2024-04-01"),
            pd.Timestamp("2024-04-08"),
        ]
    )
]

    dataset = ForecastingDatasetBuilder(
        forecast_horizon_months=3,
    ).build(history)

    source_date = pd.Timestamp("2024-01-01")

    assert source_date not in set(
        dataset["snapshot_date"]
    )


def test_builder_skips_when_future_data_is_unavailable() -> None:
    dates = pd.date_range(
        "2024-01-01",
        "2024-02-01",
        freq="7D",
    )

    history = create_history(dates)

    dataset = ForecastingDatasetBuilder(
        forecast_horizon_months=3,
    ).build(history)

    assert dataset.empty
    assert list(dataset.columns) == DATASET_COLUMNS


def test_builder_rejects_invalid_forecast_horizon() -> None:
    with pytest.raises(ValueError):
        ForecastingDatasetBuilder(
            forecast_horizon_months=0,
        )

    with pytest.raises(ValueError):
        ForecastingDatasetBuilder(
            forecast_horizon_months=-3,
        )


def test_builder_rejects_non_integer_forecast_horizon() -> None:
    with pytest.raises(ValueError):
        ForecastingDatasetBuilder(
            forecast_horizon_months=3.5,
        )


def test_builder_rejects_invalid_interval() -> None:
    with pytest.raises(ValueError):
        ForecastingDatasetBuilder(
            forecast_horizon_months=3,
            expected_interval="0D",
        )


def test_builder_rejects_duplicate_snapshots() -> None:
    dates = pd.date_range(
        "2024-01-01",
        "2024-07-01",
        freq="7D",
    )

    history = create_history(dates)

    history = pd.concat(
        [history, history.iloc[[0]]],
        ignore_index=True,
    )

    builder = ForecastingDatasetBuilder(
        forecast_horizon_months=3,
    )

    with pytest.raises(ValueError):
        builder.build(history)


def test_builder_rejects_missing_features() -> None:
    dates = pd.date_range(
        "2024-01-01",
        "2024-07-01",
        freq="7D",
    )

    history = create_history(dates)

    history = history.drop(
        columns=["volatility"]
    )

    builder = ForecastingDatasetBuilder(
        forecast_horizon_months=3,
    )

    with pytest.raises(ValueError):
        builder.build(history)


def test_builder_rejects_non_finite_features() -> None:
    dates = pd.date_range(
        "2024-01-01",
        "2024-07-01",
        freq="7D",
    )

    history = create_history(dates)

    history.loc[0, "volatility"] = float("inf")

    builder = ForecastingDatasetBuilder(
        forecast_horizon_months=3,
    )

    with pytest.raises(ValueError):
        builder.build(history)

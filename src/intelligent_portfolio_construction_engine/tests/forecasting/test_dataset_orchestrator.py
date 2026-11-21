
from unittest.mock import MagicMock

import pandas as pd
import pytest

from intelligent_portfolio_construction_engine.config.setting import Settings
from intelligent_portfolio_construction_engine.forecasting.forecasting_dataset_orchestrator import (
    ForecastingDatasetOrchestrator,
)
from intelligent_portfolio_construction_engine.models.forecasting_dataset_run import (
    ForecastingDatasetRun,
)
from intelligent_portfolio_construction_engine.models.investment_horizon import (
    InvestmentHorizon,
)


def test_orchestrator_uses_default_investment_horizon():
    orchestrator = ForecastingDatasetOrchestrator()

    assert orchestrator.investment_horizon == Settings.INVESTMENT_HORIZON
    assert orchestrator.forecast_horizons == Settings.get_forecast_horizons(
        Settings.INVESTMENT_HORIZON
    )


@pytest.mark.parametrize(
    ("investment_horizon", "expected_horizons"),
    [
        (InvestmentHorizon.SHORT, (3, 6)),
        (InvestmentHorizon.MEDIUM, (6, 12)),
        (InvestmentHorizon.LONG, (12, 24)),
    ],
)
def test_orchestrator_uses_configured_forecast_horizons(
    investment_horizon,
    expected_horizons,
):
    orchestrator = ForecastingDatasetOrchestrator(
        investment_horizon=investment_horizon,
    )

    assert orchestrator.forecast_horizons == expected_horizons


def test_orchestrator_supports_manual_forecast_horizons():
    orchestrator = ForecastingDatasetOrchestrator(
        forecast_horizons=(3, 12),
    )

    assert orchestrator.forecast_horizons == (3, 12)


def test_orchestrator_rejects_invalid_investment_horizon():
    with pytest.raises(TypeError):
        ForecastingDatasetOrchestrator(
            investment_horizon="short",
        )


@pytest.mark.parametrize(
    "forecast_horizons",
    [
        (),
        (0,),
        (-3,),
        (3, 3),
        (3, 6.0),
        [3, 6],
    ],
)
def test_orchestrator_rejects_invalid_forecast_horizons(
    forecast_horizons,
):
    with pytest.raises(ValueError):
        ForecastingDatasetOrchestrator(
            forecast_horizons=forecast_horizons,
        )


def test_orchestrator_runs_independent_pipelines(monkeypatch, tmp_path):
    history = pd.DataFrame({"symbol": ["BTC-USD"]})
    captured_pipelines = []

    def fake_pipeline_init(
        self,
        forecast_horizon_months,
        expected_interval=None,
        output_dir="artifacts/forecasting/dataset_analysis",
    ):
        self.forecast_horizon_months = forecast_horizon_months
        self.output_dir = output_dir
        captured_pipelines.append(self)

    def fake_pipeline_run(self, behavioral_history):
        assert behavioral_history is history

        dataset = pd.DataFrame(
            {"forecast_horizon_months": [self.forecast_horizon_months]}
        )
        analysis = MagicMock()
        report_path = tmp_path / f"horizon_{self.forecast_horizon_months}"
        report_path.mkdir()

        return dataset, analysis, report_path

    monkeypatch.setattr(
        "intelligent_portfolio_construction_engine.forecasting.forecasting_dataset_orchestrator.ForecastingDatasetPipeline.__init__",
        fake_pipeline_init,
    )
    monkeypatch.setattr(
        "intelligent_portfolio_construction_engine.forecasting.forecasting_dataset_orchestrator.ForecastingDatasetPipeline.run",
        fake_pipeline_run,
    )

    orchestrator = ForecastingDatasetOrchestrator(
        forecast_horizons=(3, 6),
        output_dir=tmp_path,
    )

    results = orchestrator.run(history)

    assert set(results) == {3, 6}
    assert len(captured_pipelines) == 2

    assert isinstance(results[3], ForecastingDatasetRun)
    assert isinstance(results[6], ForecastingDatasetRun)

    assert results[3].forecast_horizon_months == 3
    assert results[6].forecast_horizon_months == 6

    assert results[3].report_path != results[6].report_path
    assert results[3].dataset["forecast_horizon_months"].iloc[0] == 3
    assert results[6].dataset["forecast_horizon_months"].iloc[0] == 6

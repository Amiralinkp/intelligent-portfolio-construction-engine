
from pathlib import Path

import pandas as pd

from intelligent_portfolio_construction_engine.config.setting import Settings
from intelligent_portfolio_construction_engine.forecasting.forecasting_dataset_pipeline import (
    ForecastingDatasetPipeline,
)
from intelligent_portfolio_construction_engine.models.forecasting_dataset_run import (
    ForecastingDatasetRun,
)
from intelligent_portfolio_construction_engine.models.investment_horizon import (
    InvestmentHorizon,
)


class ForecastingDatasetOrchestrator:
    def __init__(
        self,
        investment_horizon: InvestmentHorizon | None = None,
        forecast_horizons: tuple[int, ...] | None = None,
        expected_interval: str | pd.Timedelta | None = None,
        output_dir: str | Path = "artifacts/forecasting/dataset_analysis",
    ) -> None:
        if investment_horizon is None:
            investment_horizon = Settings.INVESTMENT_HORIZON

        if not isinstance(investment_horizon, InvestmentHorizon):
            raise TypeError(
                "Investment horizon must be an InvestmentHorizon."
            )

        if forecast_horizons is None:
            forecast_horizons = Settings.get_forecast_horizons(
                investment_horizon
            )

        self._validate_forecast_horizons(forecast_horizons)

        self.investment_horizon = investment_horizon
        self.forecast_horizons = forecast_horizons
        self.expected_interval = expected_interval
        self.output_dir = Path(output_dir)

    @staticmethod
    def _validate_forecast_horizons(
        forecast_horizons: tuple[int, ...],
    ) -> None:
        if not isinstance(forecast_horizons, tuple) or not forecast_horizons:
            raise ValueError(
                "Forecast horizons must be a non-empty tuple."
            )

        if any(
            not isinstance(months, int)
            or isinstance(months, bool)
            or months <= 0
            for months in forecast_horizons
        ):
            raise ValueError(
                "Forecast horizons must contain positive integers."
            )

        if len(set(forecast_horizons)) != len(forecast_horizons):
            raise ValueError(
                "Forecast horizons cannot contain duplicates."
            )

    def run(
        self,
        behavioral_history: pd.DataFrame,
    ) -> dict[int, ForecastingDatasetRun]:
        results = {}

        for forecast_horizon_months in self.forecast_horizons:
            pipeline = ForecastingDatasetPipeline(
                forecast_horizon_months=forecast_horizon_months,
                expected_interval=self.expected_interval,
                output_dir=(
                    self.output_dir
                    / f"horizon_{forecast_horizon_months}_months"
                ),
            )

            dataset, analysis, report_path = pipeline.run(
                behavioral_history
            )

            results[forecast_horizon_months] = ForecastingDatasetRun(
                forecast_horizon_months=forecast_horizon_months,
                dataset=dataset,
                analysis=analysis,
                report_path=report_path,
            )

        return results

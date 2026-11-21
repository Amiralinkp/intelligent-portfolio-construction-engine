
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from intelligent_portfolio_construction_engine.models.forecasting_dataset_analysis import (
    ForecastingDatasetAnalysis,
)


@dataclass(frozen=True)
class ForecastingDatasetRun:
    forecast_horizon_months: int
    dataset: pd.DataFrame
    analysis: ForecastingDatasetAnalysis
    report_path: Path

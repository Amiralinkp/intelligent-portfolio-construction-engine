from intelligent_portfolio_construction_engine.models.investment_horizon import InvestmentHorizon
from dataclasses import dataclass
from typing import ClassVar

@dataclass(frozen=True)
class ForecastHorizonConfig:
    forecast_horizon_months: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.forecast_horizon_months:
            raise ValueError(
                "At least one forecast horizon must be configured."
            )

        if any(
            not isinstance(months, int)
            or isinstance(months, bool)
            or months <= 0
            for months in self.forecast_horizon_months
        ):
            raise ValueError(
                "Forecast horizons must be positive integers."
            )

        if len(set(self.forecast_horizon_months)) != len(
            self.forecast_horizon_months
        ):
            raise ValueError(
                "Forecast horizons cannot contain duplicates."
            )

        
@dataclass(frozen=True)
class Settings:
    RSI_WINDOW: int = 14
    ROC_WINDOW: int = 20
    ATR_WINDOW: int = 14
    MACD_FAST: int = 12
    MACD_SLOW: int = 26
    MACD_SIGNAL: int = 9

    HISTORICAL_LOOKBACK_YEARS: int = 6
    BETA_WINDOW: int = 252
    MOMENTUM_WINDOW: int = 126

    CLUSTERING_MIN_K: int = 2
    CLUSTERING_MAX_K: int = 6

    INVESTMENT_HORIZON = InvestmentHorizon.MEDIUM

    # Historical Behavioral Intelligence
    BEHAVIORAL_HISTORY_START_DATE: str = "2018-01-01"
    BEHAVIORAL_HISTORY_END_DATE: str | None = None
    BEHAVIORAL_SNAPSHOT_FREQUENCY: str = "W"

        # Forecasting
    FORECAST_CONFIGS: ClassVar[
        dict[InvestmentHorizon, ForecastHorizonConfig]] = {
        InvestmentHorizon.SHORT: ForecastHorizonConfig(
            forecast_horizon_months=(3, 6),
        ),
        InvestmentHorizon.MEDIUM: ForecastHorizonConfig(
            forecast_horizon_months=(6, 12),
        ),
        InvestmentHorizon.LONG: ForecastHorizonConfig(
            forecast_horizon_months=(12, 24),
        ),
    }

    @classmethod
    def get_forecast_horizons(
        cls,
        investment_horizon: InvestmentHorizon,
    ) -> tuple[int, ...]:
        if not isinstance(
            investment_horizon,
            InvestmentHorizon,
        ):
            raise TypeError(
                "Investment horizon must be an InvestmentHorizon."
            )

        try:
            config = cls.FORECAST_CONFIGS[investment_horizon]
        except KeyError as exc:
            raise ValueError(
                f"No forecasting configuration found for "
                f"{investment_horizon.value}."
            ) from exc

        return config.forecast_horizon_months

    @classmethod
    def get_behavioral_expected_interval(cls) -> str:
        frequency = cls.BEHAVIORAL_SNAPSHOT_FREQUENCY

        frequency_mapping = {
            "D": "1D",
            "W": "7D",
        }

        try:
            return frequency_mapping[frequency]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported behavioral snapshot frequency: {frequency}"
            ) from exc
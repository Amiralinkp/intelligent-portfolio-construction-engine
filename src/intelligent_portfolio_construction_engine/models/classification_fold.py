
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class ClassificationFold:
    fold_id: int
    training_start: datetime
    training_cutoff: datetime
    test_start: datetime
    test_end: datetime
    forecast_horizon_months: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.fold_id, int)
            or isinstance(self.fold_id, bool)
            or self.fold_id < 1
        ):
            raise ValueError(
                "Fold ID must be a positive integer."
            )

        if (
            not isinstance(self.forecast_horizon_months, int)
            or isinstance(self.forecast_horizon_months, bool)
            or self.forecast_horizon_months < 1
        ):
            raise ValueError(
                "Forecast horizon must be a positive integer."
            )

        date_fields = (
            "training_start",
            "training_cutoff",
            "test_start",
            "test_end",
        )

        date_values = []

        for field_name in date_fields:
            value = getattr(self, field_name)

            if not isinstance(value, datetime):
                raise TypeError(
                    f"{field_name} must be a datetime."
                )

            date_values.append(value)

        timezone_awareness = {
            value.utcoffset() is not None
            for value in date_values
        }

        if len(timezone_awareness) > 1:
            raise ValueError(
                "All Fold dates must use consistent "
                "timezone awareness."
            )

        if self.training_start >= self.training_cutoff:
            raise ValueError(
                "Training start must be before the training cutoff."
            )

        if self.training_cutoff != self.test_start:
            raise ValueError(
                "Training cutoff must equal the test start date."
            )

        if self.test_start >= self.test_end:
            raise ValueError(
                "Test start must be before test end."
            )

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ClusteringModelArtifact:
    estimator: Any
    scaler: Any
    feature_columns: tuple[str, ...]
    model_name: str
    n_clusters: int
    training_cutoff: pd.Timestamp
    model_version: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.feature_columns:
            raise ValueError("Feature columns cannot be empty.")

        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("Feature columns must be unique.")

        if self.n_clusters < 2:
            raise ValueError("The number of clusters must be at least 2.")

        if not self.model_version:
            raise ValueError("Model version cannot be empty.")

        object.__setattr__(
            self,
            "training_cutoff",
            pd.Timestamp(self.training_cutoff),
        )

    def predict(self, data: pd.DataFrame) -> pd.Series:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        if data.empty:
            raise ValueError("Input data cannot be empty.")

        missing = set(self.feature_columns).difference(data.columns)
        extra = set(data.columns).difference(self.feature_columns)

        if missing or extra:
            raise ValueError(
                f"Feature mismatch. Missing: {sorted(missing)}; "
                f"unexpected: {sorted(extra)}."
            )

        features = data.loc[:, list(self.feature_columns)]

        if not np.isfinite(features.to_numpy(dtype=float)).all():
            raise ValueError("Input features must contain finite numeric values.")

        scaled_values = self.scaler.transform(features)

        scaled_features = pd.DataFrame(
            scaled_values,
            columns=self.feature_columns,
            index=data.index,
        )

        labels = self.estimator.predict(scaled_features)

        return pd.Series(
            labels,
            index=data.index,
            name="cluster",
        )

    @property
    def cluster_id_mapping(self) -> dict[int, int]:
        """Return the artifact's raw-to-canonical cluster ID mapping."""
        raw_mapping = self.metadata.get("cluster_id_mapping")

        if not isinstance(raw_mapping, dict) or not raw_mapping:
            raise RuntimeError(
                f"Model {self.model_version} has no canonical cluster mapping."
            )

        try:
            mapping = {
                int(raw_id): int(canonical_id)
                for raw_id, canonical_id in raw_mapping.items()
            }
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Canonical cluster mapping must contain integer IDs."
            ) from exc

        if len(mapping) != len(raw_mapping):
            raise ValueError(
                "Canonical cluster mapping contains duplicate raw IDs."
            )

        expected_raw_ids = set(range(self.n_clusters))
        if set(mapping) != expected_raw_ids:
            missing = expected_raw_ids - set(mapping)
            unexpected = set(mapping) - expected_raw_ids
            raise ValueError(
                "Canonical cluster mapping does not cover the model's raw "
                f"cluster IDs. Missing: {sorted(missing)}; "
                f"unexpected: {sorted(unexpected)}."
            )

        if len(set(mapping.values())) != len(mapping):
            raise ValueError(
                "Canonical cluster IDs must be unique within a model version."
            )

        return mapping

    def predict_with_ids(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return both raw and canonical IDs for each input observation."""
        raw_predictions = self.predict(data)
        mapping = self.cluster_id_mapping

        unknown_ids = {int(value) for value in raw_predictions.unique()} - set(
            mapping
        )
        if unknown_ids:
            raise RuntimeError(
                "The estimator returned raw cluster IDs without a canonical "
                f"mapping: {sorted(unknown_ids)}."
            )

        canonical_predictions = raw_predictions.map(mapping).astype(int)

        return pd.DataFrame(
            {
                "raw_cluster_id": raw_predictions.to_numpy(),
                "cluster_id": canonical_predictions.to_numpy(),
            },
            index=data.index,
        )

    def predict_canonical(self, data: pd.DataFrame) -> pd.Series:
        """Predict stable cluster IDs using this artifact's saved mapping."""
        predictions = self.predict_with_ids(data)["cluster_id"]
        predictions.name = "cluster_id"
        return predictions
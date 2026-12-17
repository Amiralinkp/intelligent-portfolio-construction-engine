import numpy as np
import pandas as pd
import pytest

from intelligent_portfolio_construction_engine.models.clustering_model_artifact import (
    ClusteringModelArtifact,
)


class IdentityScaler:
    def transform(self, features: pd.DataFrame) -> np.ndarray:
        return features.to_numpy(dtype=float)


class ThresholdEstimator:
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return (features.iloc[:, 0].to_numpy() >= 0.0).astype(int)


def make_artifact(metadata: dict | None = None) -> ClusteringModelArtifact:
    return ClusteringModelArtifact(
        estimator=ThresholdEstimator(),
        scaler=IdentityScaler(),
        feature_columns=("feature_a",),
        model_name="threshold",
        n_clusters=2,
        training_cutoff=pd.Timestamp("2024-01-01"),
        model_version="wf-v1",
        metadata=(
            {"cluster_id_mapping": {"0": 12, "1": 7}}
            if metadata is None
            else metadata
        ),
    )


def make_features() -> pd.DataFrame:
    return pd.DataFrame(
        {"feature_a": [-1.0, 1.0]},
        index=[10, 20],
    )


def test_predict_with_ids_returns_raw_and_canonical_ids() -> None:
    artifact = make_artifact()

    result = artifact.predict_with_ids(make_features())

    assert result.index.tolist() == [10, 20]
    assert result["raw_cluster_id"].tolist() == [0, 1]
    assert result["cluster_id"].tolist() == [12, 7]


def test_predict_canonical_returns_canonical_ids() -> None:
    artifact = make_artifact()

    result = artifact.predict_canonical(make_features())

    assert result.name == "cluster_id"
    assert result.tolist() == [12, 7]


def test_predict_remains_raw_cluster_prediction() -> None:
    artifact = make_artifact()

    result = artifact.predict(make_features())

    assert result.tolist() == [0, 1]
    assert result.name == "cluster"


def test_canonical_assignment_requires_saved_mapping() -> None:
    artifact = make_artifact(metadata={})

    with pytest.raises(RuntimeError, match="no canonical cluster mapping"):
        artifact.predict_canonical(make_features())


def test_canonical_assignment_requires_complete_raw_mapping() -> None:
    artifact = make_artifact(
        metadata={"cluster_id_mapping": {"0": 12}}
    )

    with pytest.raises(ValueError, match="does not cover"):
        artifact.predict_canonical(make_features())


def test_canonical_ids_must_be_unique() -> None:
    artifact = make_artifact(
        metadata={"cluster_id_mapping": {"0": 12, "1": 12}}
    )

    with pytest.raises(ValueError, match="must be unique"):
        artifact.predict_canonical(make_features())

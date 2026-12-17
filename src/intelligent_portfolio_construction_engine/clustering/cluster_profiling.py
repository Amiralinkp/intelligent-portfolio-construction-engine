import numpy as np
import pandas as pd

from intelligent_portfolio_construction_engine.models.cluster_profile import (
    ClusterProfile,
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


def build_cluster_profiles(features, labels) -> list[ClusterProfile]:
    clustered_features = features.copy()
    clustered_features["cluster_id"] = labels.to_numpy()

    profiles = []

    for cluster_id, cluster_data in clustered_features.groupby("cluster_id"):
        feature_data = cluster_data[FEATURE_COLUMNS]

        profile = ClusterProfile(
            cluster_id=int(cluster_id),
            asset_count=len(cluster_data),
            centroid={
                column: float(feature_data[column].mean())
                for column in FEATURE_COLUMNS
            },
            median_profile={
                column: float(feature_data[column].median())
                for column in FEATURE_COLUMNS
            },
        )

        profiles.append(profile)

    return profiles

def normalized_profile_distance(
    first_centroid,
    second_centroid,
    first_median,
    second_median,
    reference_scale: pd.Series,
) -> float:
    """Return a distance that gives equal weight to mean and median profiles."""
    scale = reference_scale.loc[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    if not pd.notna(scale).all() or (scale <= 0).any():
        raise ValueError("Reference scale must contain finite positive values.")

    centroid_delta = np.array(
        [first_centroid[column] - second_centroid[column] for column in FEATURE_COLUMNS],
        dtype=float,
    ) / scale
    median_delta = np.array(
        [first_median[column] - second_median[column] for column in FEATURE_COLUMNS],
        dtype=float,
    ) / scale

    if not np.isfinite(centroid_delta).all() or not np.isfinite(median_delta).all():
        raise ValueError("Cluster profile values must be finite.")

    return float(
        np.sqrt(
            (np.dot(centroid_delta, centroid_delta)
             + np.dot(median_delta, median_delta))
            / 2.0
        )
    )

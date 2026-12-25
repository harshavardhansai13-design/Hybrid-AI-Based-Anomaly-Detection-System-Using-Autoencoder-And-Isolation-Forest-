"""Hybrid anomaly detector: Autoencoder + Isolation Forest.

How the hybrid works
--------------------
1. Autoencoder: a neural network with a narrow bottleneck layer
   (features -> 32 -> 8 -> 32 -> features) trained to reconstruct *normal*
   traffic. Attack traffic does not fit the learned normal pattern, so its
   reconstruction error is high.
2. Isolation Forest: isolates unusual points in feature space. Points that
   are isolated in few splits are likely anomalies.
3. Hybrid score: both scores are normalised using normal validation traffic
   and averaged. A sample is flagged when the hybrid score passes a
   threshold set at the 95th percentile of normal validation scores, so no
   attack labels are needed for training or thresholding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


@dataclass
class HybridAnomalyDetector:
    feature_names: list[str]
    scaler: StandardScaler = field(default_factory=StandardScaler)
    autoencoder: MLPRegressor | None = None
    isolation_forest: IsolationForest | None = None
    # Normalisation stats from normal validation traffic: (mean, std) per score
    _ae_stats: tuple[float, float] = (0.0, 1.0)
    _if_stats: tuple[float, float] = (0.0, 1.0)
    threshold: float = 0.0

    def fit(self, x_normal_train: np.ndarray, x_normal_val: np.ndarray) -> "HybridAnomalyDetector":
        x_train = self.scaler.fit_transform(x_normal_train)
        x_val = self.scaler.transform(x_normal_val)

        self.autoencoder = MLPRegressor(
            hidden_layer_sizes=(32, 8, 32),  # 8-unit bottleneck forces compression
            activation="relu",
            solver="adam",
            max_iter=300,
            random_state=42,
        )
        self.autoencoder.fit(x_train, x_train)

        self.isolation_forest = IsolationForest(
            n_estimators=200, contamination=0.05, random_state=42
        )
        self.isolation_forest.fit(x_train)

        ae_val = self._reconstruction_error(x_val)
        if_val = self._isolation_score(x_val)
        self._ae_stats = (float(ae_val.mean()), float(ae_val.std() or 1.0))
        self._if_stats = (float(if_val.mean()), float(if_val.std() or 1.0))

        hybrid_val = self._hybrid_from_raw(ae_val, if_val)
        self.threshold = float(np.percentile(hybrid_val, 95))
        return self

    def _reconstruction_error(self, x_scaled: np.ndarray) -> np.ndarray:
        reconstructed = self.autoencoder.predict(x_scaled)
        return np.mean((x_scaled - reconstructed) ** 2, axis=1)

    def _isolation_score(self, x_scaled: np.ndarray) -> np.ndarray:
        # score_samples is higher for normal points; flip it so higher = anomalous
        return -self.isolation_forest.score_samples(x_scaled)

    def _hybrid_from_raw(self, ae: np.ndarray, iso: np.ndarray) -> np.ndarray:
        ae_z = (ae - self._ae_stats[0]) / self._ae_stats[1]
        if_z = (iso - self._if_stats[0]) / self._if_stats[1]
        return 0.5 * ae_z + 0.5 * if_z

    def anomaly_score(self, x: np.ndarray) -> np.ndarray:
        x_scaled = self.scaler.transform(x)
        return self._hybrid_from_raw(
            self._reconstruction_error(x_scaled), self._isolation_score(x_scaled)
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return 1 for anomalous, 0 for normal."""
        return (self.anomaly_score(x) > self.threshold).astype(int)

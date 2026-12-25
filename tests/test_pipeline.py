"""Smoke test: the hybrid detector should separate demo normal/attack traffic."""

from src.generate_sample_data import FEATURES, generate
from src.model import HybridAnomalyDetector


def test_detector_flags_attack_traffic():
    data = generate(n_normal=800, n_attack=150, seed=7)
    normal = data[data["label"] == 0]
    attack = data[data["label"] == 1]

    detector = HybridAnomalyDetector(feature_names=FEATURES)
    detector.fit(
        normal.iloc[:600][FEATURES].to_numpy(dtype=float),
        normal.iloc[600:][FEATURES].to_numpy(dtype=float),
    )

    attack_flagged = detector.predict(attack[FEATURES].to_numpy(dtype=float)).mean()
    normal_flagged = detector.predict(normal[FEATURES].to_numpy(dtype=float)).mean()
    assert attack_flagged > 0.8
    assert normal_flagged < 0.2

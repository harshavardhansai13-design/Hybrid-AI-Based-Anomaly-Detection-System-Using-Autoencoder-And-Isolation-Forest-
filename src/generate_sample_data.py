"""Generate synthetic IoMT network-traffic data for a runnable demo.

This is *demo data only*. It mimics the shape of device telemetry traffic
(regular, predictable) versus attack traffic (scanning / flooding patterns)
so the pipeline can be run end to end. Replace it with a real, licensed
dataset (for example a public IoMT/IIoT intrusion dataset) for real results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "duration_sec",
    "packet_count",
    "byte_count",
    "packets_per_sec",
    "bytes_per_packet",
    "inter_arrival_mean_ms",
    "inter_arrival_std_ms",
    "syn_flag_ratio",
    "ack_flag_ratio",
    "unique_ports",
    "failed_connections",
]


def _normal_traffic(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Regular medical-device telemetry: steady rate, few ports, few failures."""
    packet_count = rng.normal(120, 25, n).clip(20)
    bytes_per_packet = rng.normal(180, 30, n).clip(60)
    duration = rng.normal(60, 8, n).clip(10)
    return pd.DataFrame(
        {
            "duration_sec": duration,
            "packet_count": packet_count,
            "byte_count": packet_count * bytes_per_packet,
            "packets_per_sec": packet_count / duration,
            "bytes_per_packet": bytes_per_packet,
            "inter_arrival_mean_ms": rng.normal(500, 60, n).clip(50),
            "inter_arrival_std_ms": rng.normal(45, 12, n).clip(5),
            "syn_flag_ratio": rng.beta(2, 40, n),
            "ack_flag_ratio": rng.beta(30, 6, n),
            "unique_ports": rng.poisson(2, n) + 1,
            "failed_connections": rng.poisson(0.3, n),
            "label": 0,
        }
    )


def _attack_traffic(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Mixed attack patterns: port scans and flooding."""
    packet_count = rng.normal(900, 350, n).clip(150)
    bytes_per_packet = rng.normal(90, 35, n).clip(40)
    duration = rng.normal(25, 12, n).clip(2)
    return pd.DataFrame(
        {
            "duration_sec": duration,
            "packet_count": packet_count,
            "byte_count": packet_count * bytes_per_packet,
            "packets_per_sec": packet_count / duration,
            "bytes_per_packet": bytes_per_packet,
            "inter_arrival_mean_ms": rng.normal(30, 20, n).clip(1),
            "inter_arrival_std_ms": rng.normal(90, 40, n).clip(5),
            "syn_flag_ratio": rng.beta(18, 8, n),
            "ack_flag_ratio": rng.beta(4, 18, n),
            "unique_ports": rng.poisson(45, n) + 5,
            "failed_connections": rng.poisson(18, n),
            "label": 1,
        }
    )


def generate(n_normal: int = 4000, n_attack: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = pd.concat(
        [_normal_traffic(rng, n_normal), _attack_traffic(rng, n_attack)],
        ignore_index=True,
    )
    return data.sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/sample_traffic.csv")
    parser.add_argument("--normal", type=int, default=4000)
    parser.add_argument("--attack", type=int, default=600)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = generate(args.normal, args.attack)
    data.to_csv(output, index=False)
    print(f"Wrote {len(data)} rows ({int(data['label'].sum())} attack) to {output}")


if __name__ == "__main__":
    main()

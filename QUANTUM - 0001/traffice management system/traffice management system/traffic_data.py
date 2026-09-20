"""Generate reproducible traffic data for the urban road network."""

import random

import pandas as pd

from network import G


# These values provide a simple baseline until real road measurements are added.
ROAD_LENGTH_KM = 1.0
ROAD_CAPACITY = 40
RANDOM_SEED = 42


def calculate_density(vehicle_count: int) -> float:
    """Return vehicles per kilometre for a road."""
    return round(vehicle_count / ROAD_LENGTH_KM, 2)


def calculate_queue_length(vehicle_count: int) -> int:
    """Estimate the queued vehicles once road capacity has been exceeded."""
    return max(0, vehicle_count - ROAD_CAPACITY)


def generate_traffic_data(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate traffic measurements for every road in the network."""
    generator = random.Random(seed)
    traffic_rows = []

    for start, end in G.edges:
        vehicle_count = generator.randint(10, 100)
        traffic_rows.append(
            {
                "Road": f"{start} - {end}",
                "Vehicle Count": vehicle_count,
                "Traffic Density": calculate_density(vehicle_count),
                "Queue Length": calculate_queue_length(vehicle_count),
            }
        )

    return pd.DataFrame(traffic_rows)


if __name__ == "__main__":
    traffic_data = generate_traffic_data()
    print(traffic_data.to_string(index=False))
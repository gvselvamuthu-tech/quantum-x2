"""Classical adaptive traffic signal decisions for the road network."""

import os
import warnings

# network.py displays a graph when imported. Use a non-interactive backend so
# this backend module can run cleanly from the terminal.
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings(
    "ignore",
    message="FigureCanvasAgg is non-interactive, and thus cannot be shown",
)

import pandas as pd

try:
    from network import G
    from traffic_data import generate_traffic_data
except ImportError as error:
    G = None
    generate_traffic_data = None
    IMPORT_ERROR = error


MIN_GREEN_TIME = 20
MAX_GREEN_TIME = 60
SIGNAL_COLUMNS = [
    "Intersection",
    "Road",
    "Queue Length",
    "Traffic Density",
    "Green Time",
    "Signal Status",
]


def connected_road_names(intersection: str) -> list[str]:
    """Return graph edge labels for every road connected to an intersection."""
    return [
        road_name(start, end)
        for start, end in G.edges
        if intersection in (start, end)
    ]


def road_name(start: str, end: str) -> str:
    """Return a road label in the same format as traffic_data.py."""
    return f"{start} - {end}"


def calculate_green_time(queue_length: int, maximum_queue: int) -> int:
    """Scale green time from 20 to 60 seconds using queue length."""
    if maximum_queue <= 0:
        return MIN_GREEN_TIME

    queue_ratio = queue_length / maximum_queue
    return round(MIN_GREEN_TIME + queue_ratio * (MAX_GREEN_TIME - MIN_GREEN_TIME))


def create_signal_decisions(traffic_data: pd.DataFrame) -> pd.DataFrame:
    """Create one adaptive signal decision for every road at every junction."""
    if G is None:
        raise RuntimeError(f"Road network is unavailable: {IMPORT_ERROR}")

    required_columns = {"Road", "Queue Length", "Traffic Density"}
    missing_columns = required_columns.difference(traffic_data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Traffic data is missing required columns: {missing}")

    maximum_queue = int(traffic_data["Queue Length"].max())
    decisions = []

    for intersection in G.nodes:
        connected_roads = connected_road_names(intersection)
        local_data = traffic_data[traffic_data["Road"].isin(connected_roads)].copy()
        if local_data.empty:
            continue

        # Queue is the primary priority; density makes the tie-break deterministic.
        priority_road = local_data.sort_values(
            by=["Queue Length", "Traffic Density", "Road"],
            ascending=[False, False, True],
        ).iloc[0]["Road"]

        for _, road_data in local_data.sort_values("Road").iterrows():
            is_priority_road = road_data["Road"] == priority_road
            queue_length = int(road_data["Queue Length"])
            decisions.append(
                {
                    "Intersection": intersection,
                    "Road": road_data["Road"],
                    "Queue Length": queue_length,
                    "Traffic Density": road_data["Traffic Density"],
                    "Green Time": calculate_green_time(queue_length, maximum_queue)
                    if is_priority_road
                    else 0,
                    "Signal Status": "GREEN" if is_priority_road else "RED",
                }
            )

    return pd.DataFrame(decisions, columns=SIGNAL_COLUMNS)


def main() -> None:
    """Generate and print the current adaptive signal decisions."""
    if generate_traffic_data is None:
        print(f"Unable to load traffic data: {IMPORT_ERROR}")
        return

    try:
        traffic_data = generate_traffic_data()
        signal_decisions = create_signal_decisions(traffic_data)
    except (RuntimeError, ValueError, KeyError) as error:
        print(f"Unable to create signal decisions: {error}")
        return

    print(signal_decisions.to_string(index=False))


if __name__ == "__main__":
    main()
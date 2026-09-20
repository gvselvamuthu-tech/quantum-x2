"""Deterministic emergency green-corridor simulation."""

import argparse
import os
import sys
import warnings

# network.py draws a graph when imported. Keep this command-line demo non-interactive.
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings(
    "ignore",
    message="FigureCanvasAgg is non-interactive, and thus cannot be shown",
)

import networkx as nx
import pandas as pd

from network import G
from traffic_data import generate_traffic_data
from traffic_signals import create_signal_decisions


NORMAL_TRAVEL_TIME = 60
EMERGENCY_TRAVEL_TIME = 30
EMERGENCY_GREEN_TIME = 90
SIGNAL_COLUMNS = [
    "Intersection",
    "Road",
    "Normal Signal",
    "Emergency Signal",
    "Priority",
    "Green Time",
]


def road_name(start: str, end: str) -> str:
    """Return the road label used by traffic_data.py."""
    return f"{start} - {end}"


def graph_road_name(first: str, second: str) -> str:
    """Return the label for an undirected graph edge in its stored orientation."""
    for start, end in G.edges:
        if {start, end} == {first, second}:
            return road_name(start, end)
    raise ValueError(f"Road does not exist: {first} - {second}")


def shortest_route(start: str, destination: str) -> list[str]:
    """Return the shortest route, or raise a clear error for invalid inputs."""
    if start not in G:
        raise ValueError(f"Unknown start intersection: {start}")
    if destination not in G:
        raise ValueError(f"Unknown destination intersection: {destination}")

    try:
        return nx.shortest_path(G, source=start, target=destination)
    except nx.NetworkXNoPath as error:
        raise ValueError(f"No route exists from {start} to {destination}") from error


def route_road_names(route: list[str]) -> set[str]:
    """Return every road used by the ambulance route."""
    return {
        graph_road_name(start, end)
        for start, end in zip(route, route[1:])
    }


def connected_road_names(intersection: str) -> list[str]:
    """Return all roads that can receive a signal at an intersection."""
    return [
        graph_road_name(start, end)
        for start, end in G.edges
        if intersection in (start, end)
    ]


def create_emergency_signals(
    route: list[str], normal_signals: pd.DataFrame
) -> pd.DataFrame:
    """Override normal signals for route roads at route intersections."""
    route_roads = route_road_names(route)
    normal_lookup = normal_signals.set_index(["Intersection", "Road"])["Signal Status"]
    decisions = []

    for intersection in route:
        for road in sorted(connected_road_names(intersection)):
            is_corridor_road = road in route_roads
            decisions.append(
                {
                    "Intersection": intersection,
                    "Road": road,
                    "Normal Signal": normal_lookup.get((intersection, road), "RED"),
                    "Emergency Signal": "GREEN" if is_corridor_road else "RED",
                    "Priority": "EMERGENCY" if is_corridor_road else "NORMAL",
                    "Green Time": EMERGENCY_GREEN_TIME if is_corridor_road else 0,
                }
            )

    return pd.DataFrame(decisions, columns=SIGNAL_COLUMNS)


def estimate_travel_time(route: list[str]) -> tuple[int, int, int]:
    """Estimate normal time, emergency time, and the difference in seconds."""
    road_count = max(0, len(route) - 1)
    normal_time = road_count * NORMAL_TRAVEL_TIME
    emergency_time = road_count * EMERGENCY_TRAVEL_TIME
    return normal_time, emergency_time, normal_time - emergency_time


def run_simulation(start: str, destination: str) -> None:
    """Run and print one emergency corridor scenario."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        route = shortest_route(start, destination)
        normal_signals = create_signal_decisions(generate_traffic_data())
        emergency_signals = create_emergency_signals(route, normal_signals)
    except (ValueError, KeyError, nx.NetworkXException) as error:
        print(f"Unable to create emergency corridor: {error}")
        return

    normal_time, emergency_time, time_saved = estimate_travel_time(route)
    print("Emergency Vehicle")
    print(f"Start: {start}")
    print(f"Destination: {destination}")
    print("\nRoute:")
    print(" -> ".join(route).replace(" -> ", " → "))
    for route_start, route_end in zip(route, route[1:]):
        print(f"{route_start} → {route_end} : GREEN")
    print("\nEmergency Priority: ACTIVE")
    print(f"Normal ETA: {normal_time} sec")
    print(f"Emergency ETA: {emergency_time} sec")
    print(f"Time Saved: {time_saved} sec")
    print("\nEmergency signal decisions:")
    print(emergency_signals.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate an emergency green corridor.")
    parser.add_argument("start", nargs="?", default="J1", help="Ambulance start intersection")
    parser.add_argument(
        "destination",
        nargs="?",
        default="J4",
        help="Ambulance destination intersection",
    )
    arguments = parser.parse_args()
    run_simulation(arguments.start, arguments.destination)


if __name__ == "__main__":
    main()
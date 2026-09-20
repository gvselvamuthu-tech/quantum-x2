"""Run the complete Team 1 traffic simulation and backend workflow."""

import os
import sys
import warnings

# network.py opens a Matplotlib window when imported; the backend does not need one.
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings(
    "ignore",
    message="FigureCanvasAgg is non-interactive, and thus cannot be shown",
)

import pandas as pd


def print_section(number: int, title: str) -> None:
    """Print a consistent section heading for the terminal demo."""
    print(f"\n[{number}] {title}")
    print("-" * 40)


def run_team_one(start: str = "J1", destination: str = "J4") -> None:
    """Run all classical Team 1 stages using one deterministic data snapshot."""
    try:
        from emergency import (
            create_emergency_signals,
            estimate_travel_time,
            shortest_route,
        )
        from network import G
        from traffic_data import generate_traffic_data
        from traffic_signals import create_signal_decisions
    except Exception as error:
        print(f"TEAM 1 startup error: unable to import backend module: {error}")
        return

    try:
        traffic_data = generate_traffic_data()
        signal_decisions = create_signal_decisions(traffic_data)
        route = shortest_route(start, destination)
        emergency_signals = create_emergency_signals(route, signal_decisions)
        normal_time, emergency_time, time_saved = estimate_travel_time(route)
    except Exception as error:
        print(f"TEAM 1 runtime error: {error}")
        return

    sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 40)
    print("TEAM 1 TRAFFIC MANAGEMENT SYSTEM")
    print("=" * 40)

    print_section(1, "ROAD NETWORK")
    print(f"Intersections: {', '.join(str(node) for node in G.nodes)}")
    print("Connected roads:")
    for first, second in G.edges:
        print(f"  {first} - {second}")

    print_section(2, "TRAFFIC DATA")
    print(traffic_data.to_string(index=False))

    print_section(3, "ADAPTIVE SIGNALS")
    signal_output = signal_decisions.rename(
        columns={
            "Queue Length": "Queue",
            "Signal Status": "Signal",
        }
    )[["Intersection", "Road", "Queue", "Green Time", "Signal"]]
    print(signal_output.to_string(index=False))

    print_section(4, "EMERGENCY GREEN CORRIDOR")
    print(f"Emergency start: {start}")
    print(f"Destination: {destination}")
    print(f"Route: {' → '.join(route)}")
    print("Emergency priority: ACTIVE")
    emergency_output = emergency_signals[
        emergency_signals["Emergency Signal"] == "GREEN"
    ][["Intersection", "Road", "Green Time"]]
    print("Emergency green signals:")
    print(emergency_output.to_string(index=False))

    highest_traffic = traffic_data.loc[
        traffic_data["Vehicle Count"].idxmax(), "Road"
    ]
    total_vehicles = int(traffic_data["Vehicle Count"].sum())

    print_section(5, "FINAL SUMMARY")
    print(f"Total intersections: {G.number_of_nodes()}")
    print(f"Total roads: {G.number_of_edges()}")
    print(f"Total simulated vehicles: {total_vehicles}")
    print(f"Highest traffic road: {highest_traffic}")
    print(f"Emergency route: {' → '.join(route)}")
    print("Emergency status: ACTIVE")
    print(f"Normal ETA: {normal_time} sec")
    print(f"Emergency ETA: {emergency_time} sec")
    print(f"Time saved: {time_saved} sec")


if __name__ == "__main__":
    run_team_one()
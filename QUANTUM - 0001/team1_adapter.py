"""Adapt Team 1 traffic signals to the Team 2 optimizer schema."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

from optimizer import validate_input


# Import the existing Team 1 modules without copying or recreating their data.
os.environ.setdefault("MPLBACKEND", "Agg")
TEAM1_DIRECTORY = Path(__file__).resolve().parent / "traffice management system" / "traffice management system"
if str(TEAM1_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEAM1_DIRECTORY))

from emergency import shortest_route as team1_shortest_route
from network import G as TEAM1_GRAPH
from traffic_data import generate_traffic_data
from traffic_signals import create_signal_decisions


def _phase_id(intersection: object, road: object) -> str:
    """Use the source signal row identity as a deterministic candidate ID.

    Team 1 has no independent phase identifier. A signal-decision row is for
    one intersection and one connected road, so that existing identity is
    retained rather than replaced with an invented phase name.
    """
    if not isinstance(intersection, str) or not intersection.strip():
        raise ValueError("Team 1 signal data has a missing intersection identity.")
    if not isinstance(road, str) or not road.strip():
        raise ValueError("Team 1 signal data has a missing road identity.")
    return f"{intersection.strip()}::{road.strip()}"


def adapt_team1_data() -> pd.DataFrame:
    """Generate Team 1 data and return feasible candidates for Team 2.

    Team 1 emits one signal decision per intersection/road pair. Red rows have
    ``Green Time == 0`` and are not feasible signal candidates for Team 2,
    whose contract requires a positive green duration. Only source rows marked
    ``GREEN`` are selected; their values are validated without filling or
    fabricating any missing data.
    """
    traffic_data = generate_traffic_data()
    signal_decisions = create_signal_decisions(traffic_data)
    required_signal_columns = {
        "Intersection",
        "Road",
        "Queue Length",
        "Green Time",
        "Signal Status",
    }
    missing_columns = required_signal_columns.difference(signal_decisions.columns)
    if missing_columns:
        raise ValueError(
            "Team 1 signal data is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    candidates = signal_decisions[
        signal_decisions["Signal Status"].eq("GREEN")
    ].copy()
    if candidates.empty:
        raise ValueError("Team 1 produced no GREEN signal candidates.")
    if candidates["Intersection"].isna().any():
        raise ValueError("Team 1 signal data has a missing intersection ID.")
    if candidates["Road"].isna().any():
        raise ValueError("Team 1 signal data has a missing phase identity source.")

    queue_lengths = pd.to_numeric(candidates["Queue Length"], errors="coerce")
    if queue_lengths.isna().any() or (queue_lengths < 0).any():
        raise ValueError("Team 1 queue length values must be finite and non-negative.")
    green_times = pd.to_numeric(candidates["Green Time"], errors="coerce")
    if green_times.isna().any() or (green_times <= 0).any():
        raise ValueError("Team 1 GREEN candidates must have positive green time.")

    adapted = pd.DataFrame(
        {
            "intersection_id": candidates["Intersection"].map(str).str.strip(),
            "phase_id": [
                _phase_id(intersection, road)
                for intersection, road in zip(
                    candidates["Intersection"], candidates["Road"]
                )
            ],
            "queue_length": queue_lengths,
            "green_time_seconds": green_times,
        }
    )
    if adapted["intersection_id"].eq("").any() or adapted["phase_id"].eq("").any():
        raise ValueError("Team 1 produced an empty intersection or phase identity.")
    if adapted["phase_id"].duplicated().any():
        raise ValueError("Team 1 produced duplicate signal row identities.")

    validate_input(adapted)
    return adapted.reset_index(drop=True)

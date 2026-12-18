"""Classical traffic-signal optimization and shared QUBO construction.

Team 1 supplies one row per feasible signal phase. This module does not run a
traffic simulation; it optimizes the candidate data it receives.
"""

from __future__ import annotations

from itertools import product
from math import isfinite
from typing import Mapping

import pandas as pd

REQUIRED_COLUMNS = {
    "intersection_id",
    "phase_id",
    "queue_length",
    "green_time_seconds",
}


def validate_input(data: pd.DataFrame) -> None:
    """Validate the candidate-phase table supplied by Team 1."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Traffic data must contain at least one candidate phase.")
    if data[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Required traffic fields cannot contain null values.")
    if data["intersection_id"].map(lambda value: not isinstance(value, str) or not value.strip()).any():
        raise ValueError("intersection_id values must be non-empty strings.")
    if data["phase_id"].map(lambda value: not isinstance(value, str) or not value.strip()).any():
        raise ValueError("phase_id values must be non-empty strings.")
    numeric_columns: dict[str, pd.Series] = {}
    for column in ("queue_length", "green_time_seconds"):
        numeric_values = pd.to_numeric(data[column], errors="coerce")
        if numeric_values.isnull().any() or not numeric_values.map(isfinite).all():
            raise ValueError(f"{column} values must be finite numbers.")
        numeric_columns[column] = numeric_values
    if (numeric_columns["queue_length"] < 0).any():
        raise ValueError("queue_length cannot contain negative values.")
    if (numeric_columns["green_time_seconds"] <= 0).any():
        raise ValueError("green_time_seconds must be positive.")


def _waiting_time(row: Mapping[str, object]) -> float:
    """Estimate waiting time in seconds for one candidate phase."""
    queue = float(row["queue_length"])
    green_time = float(row["green_time_seconds"])
    return 60.0 * queue / green_time


def _candidate_cost(
    row: Mapping[str, object],
    timing_penalty: float = 0.1,
    target_green_time_seconds: float = 30.0,
) -> float:
    """Return the traffic cost for one candidate phase.

    The objective for phase ``p`` is:

        cost(p) = queue(p) * waiting_time(p)
                  + timing_penalty * ((green_time(p) - target_green_time) /
                                      target_green_time) ** 2

    where waiting_time(p) = 60 * queue(p) / green_time(p). The first term
    penalizes queued vehicles that wait longer; the second optionally discourages
    signal timings far from the configured target. Lower cost is better.
    """
    if target_green_time_seconds <= 0:
        raise ValueError("target_green_time_seconds must be positive.")
    queue = float(row["queue_length"])
    green_time = float(row["green_time_seconds"])
    waiting_time = _waiting_time(row)
    normalized_timing_error = (green_time - target_green_time_seconds) / target_green_time_seconds
    return queue * waiting_time + timing_penalty * normalized_timing_error**2


def compute_constraint_penalty(
    data: pd.DataFrame,
    base_penalty: float = 1000.0,
    timing_penalty: float = 0.1,
    target_green_time_seconds: float = 30.0,
) -> float:
    """Compute a dynamically scaled constraint penalty that guarantees
    feasible assignments have lower energy than infeasible ones.

    If any candidate cost c_i exceeds the penalty P, an unconstrained QUBO
    favors setting x_i = 0 (infeasible state with 0 phases). Ensuring
    P >= 2 * max(c_i) + 100 guarantees that feasible one-hot configurations
    are strictly lower in energy than any infeasible bitstrings.
    """
    if data.empty:
        return max(base_penalty, 1000.0)
    costs = [
        _candidate_cost(row, timing_penalty, target_green_time_seconds)
        for _, row in data.iterrows()
    ]
    max_cost = max(costs) if costs else 0.0
    return max(base_penalty, 2.0 * max_cost + 100.0)


def build_qubo(
    data: pd.DataFrame,
    constraint_penalty: float = 1000.0,
    timing_penalty: float = 0.1,
    target_green_time_seconds: float = 30.0,
) -> dict[tuple[int, int], float]:
    """Build a QUBO dictionary with keys ``(i, j)`` and coefficients ``Q[i,j]``.

    One binary variable is created for every candidate phase. The one-hot
    penalty forces exactly one phase to be selected for each intersection.
    Constant terms are omitted because they do not change the optimum.
    """
    validate_input(data)
    penalty = compute_constraint_penalty(
        data,
        base_penalty=constraint_penalty,
        timing_penalty=timing_penalty,
        target_green_time_seconds=target_green_time_seconds,
    )
    qubo: dict[tuple[int, int], float] = {}
    groups: dict[object, list[int]] = {}

    for variable, (_, row) in enumerate(data.reset_index(drop=True).iterrows()):
        groups.setdefault(row["intersection_id"], []).append(variable)
        qubo[(variable, variable)] = _candidate_cost(
            row, timing_penalty, target_green_time_seconds
        )

    for variables in groups.values():
        for variable in variables:
            qubo[(variable, variable)] = qubo.get((variable, variable), 0.0) - penalty
        for left, right in product(variables, repeat=2):
            if left < right:
                qubo[(left, right)] = qubo.get((left, right), 0.0) + 2.0 * penalty
    return qubo



def qubo_value(bitstring: str, qubo: Mapping[tuple[int, int], float]) -> float:
    """Return the QUBO objective for a bitstring such as ``0101``."""
    bits = [int(bit) for bit in bitstring]
    return sum(coefficient * bits[i] * bits[j] for (i, j), coefficient in qubo.items())


def optimize_classical(
    data: pd.DataFrame,
    timing_penalty: float = 0.1,
    target_green_time_seconds: float = 30.0,
) -> dict:
    """Select exactly one phase per intersection with deterministic enumeration."""
    validate_input(data)
    indexed = data.reset_index(drop=True)
    groups = [list(group.index) for _, group in indexed.groupby("intersection_id", sort=False)]
    best_bits: str | None = None
    best_value = float("inf")

    for selected in product(*groups):
        value = sum(
            _candidate_cost(indexed.loc[variable], timing_penalty, target_green_time_seconds)
            for variable in selected
        )
        bits = ["0"] * len(indexed)
        for variable in selected:
            bits[variable] = "1"
        candidate = "".join(bits)
        if value < best_value:
            best_bits, best_value = candidate, value

    assert best_bits is not None
    selected_rows = _selected_rows(indexed, best_bits)
    waiting_times = [_waiting_time(row) for row in selected_rows]
    return {
        "method": "classical_exhaustive",
        "selected_phases": selected_rows,
        "objective_value": best_value,
        "total_queue": sum(float(row["queue_length"]) for row in selected_rows),
        "average_waiting_time": sum(waiting_times) / len(waiting_times),
        "signal_timings": {
            str(row["intersection_id"]): {
                "phase_id": row["phase_id"],
                "green_time_seconds": float(row["green_time_seconds"]),
            }
            for row in selected_rows
        },
        "bitstring": best_bits,
    }


def optimize_classically(data: pd.DataFrame, constraint_penalty: float = 1000.0) -> dict:
    """Backward-compatible alias for callers using the original function name."""
    del constraint_penalty
    return optimize_classical(data)


def _selected_rows(data: pd.DataFrame, bitstring: str) -> list[dict]:
    return data.loc[[bit == "1" for bit in bitstring]].to_dict(orient="records")


def compare_results(classical_result: dict, quantum_result: dict) -> dict:
    """Create a dashboard-friendly comparison from two optimizer results."""
    return {
        "classical": classical_result,
        "quantum": quantum_result,
        "objective_gap": quantum_result["objective_value"] - classical_result["objective_value"],
        "quantum_matches_classical": quantum_result["bitstring"] == classical_result["bitstring"],
    }


if __name__ == "__main__":
    example = pd.DataFrame(
        [
            {"intersection_id": "A", "phase_id": "A_NS", "queue_length": 12, "green_time_seconds": 35},
            {"intersection_id": "A", "phase_id": "A_EW", "queue_length": 20, "green_time_seconds": 25},
            {"intersection_id": "B", "phase_id": "B_NS", "queue_length": 8, "green_time_seconds": 30},
            {"intersection_id": "B", "phase_id": "B_EW", "queue_length": 15, "green_time_seconds": 20},
        ]
    )
    result = optimize_classical(example)
    print("## CLASSICAL OPTIMIZATION")
    for phase in result["selected_phases"]:
        print(f"Intersection {phase['intersection_id']} -> {phase['phase_id']}")
    print(f"\nTotal Queue: {result['total_queue']:.0f}")
    print(f"Average Waiting Time: {result['average_waiting_time']:.2f} sec")
    print(f"Objective: {result['objective_value']:.2f}")

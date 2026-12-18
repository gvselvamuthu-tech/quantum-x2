"""QUBO-to-QAOA implementation using the Qiskit Aer simulator.

This module consumes candidate phases from Team 1. It does not simulate
traffic; it optimizes the feasible phase choices provided in the DataFrame.
"""

from __future__ import annotations

from math import pi
from typing import Mapping

import pandas as pd

try:
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
except Exception as exc:  # pragma: no cover - environment-specific import guard
    QuantumCircuit = None
    transpile = None
    AerSimulator = None
    QISKIT_IMPORT_ERROR = exc
else:
    QISKIT_IMPORT_ERROR = None

from optimizer import (
    build_qubo,
    compute_constraint_penalty,
    qubo_value,
    _selected_rows,
    validate_input,
    optimize_classical,
)


def prepare_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Assign one stable binary-variable index to every candidate phase."""
    validate_input(data)
    variables = data.reset_index(drop=True).copy()
    variables.insert(0, "variable_index", range(len(variables)))
    return variables


def _number_of_intersections(data: pd.DataFrame) -> int:
    return int(data["intersection_id"].nunique())


def _is_feasible(bitstring: str, data: pd.DataFrame) -> bool:
    """Check that a bitstring selects exactly one phase per intersection."""
    if len(bitstring) != len(data) or any(bit not in "01" for bit in bitstring):
        return False
    selected = data.loc[[bit == "1" for bit in bitstring]]
    return len(selected) == _number_of_intersections(data) and (
        selected.groupby("intersection_id").size() == 1
    ).all()


def _variable_order_bitstring(measured_bitstring: str) -> str:
    """Convert Qiskit's classical display order to variable-index order.

    Qiskit prints classical bit ``c[n-1]`` on the left. Our QUBO uses the
    left-to-right string order for variables ``x[0]`` through ``x[n-1]``.
    """
    return measured_bitstring[::-1]


def _qaoa_circuit(
    qubo: Mapping[tuple[int, int], float],
    gamma: float,
    beta: float,
) -> QuantumCircuit:
    """Build a one-layer QAOA circuit for the supplied QUBO.

    Qubit ``i`` represents binary variable ``x_i``: measuring ``1`` means
    selecting the phase at row ``i`` of the prepared traffic DataFrame.
    """
    number_of_qubits = 1 + max(max(pair) for pair in qubo)
    circuit = QuantumCircuit(number_of_qubits, number_of_qubits)

    # Start in an equal superposition of all possible phase assignments.
    circuit.h(range(number_of_qubits))

    # For C(x) = sum_i Qii*x_i + sum_i<j Qij*x_i*x_j, P and CP apply
    # exp(-i * gamma * C(x)) exactly in the computational basis.
    for (left, right), coefficient in qubo.items():
        if left == right:
            circuit.p(-gamma * coefficient, left)
        else:
            circuit.cp(-gamma * coefficient, left, right)

    # The mixer moves probability between assignments using beta.
    for qubit in range(number_of_qubits):
        circuit.rx(2.0 * beta, qubit)
    circuit.measure(range(number_of_qubits), range(number_of_qubits))
    return circuit


def optimize_quantum(
    data: pd.DataFrame,
    constraint_penalty: float = 1000.0,
    parameter_steps: int = 5,
    shots: int = 1024,
    seed: int | None = 42,
    timing_penalty: float = 0.1,
    target_green_time_seconds: float = 30.0,
) -> dict:
    """Run the quantum optimizer when Qiskit is available; otherwise fall back.

    On Windows, Qiskit can fail to import if the compiled native extension is
    blocked by an Application Control policy. In that case the dashboard should
    still work using the deterministic classical optimizer instead of crashing.
    """
    if QuantumCircuit is None or AerSimulator is None or transpile is None:
        fallback = optimize_classical(
            data,
            timing_penalty=timing_penalty,
            target_green_time_seconds=target_green_time_seconds,
        )
        return {
            "method": "classical_fallback",
            "backend": "Unavailable (Qiskit import blocked)",
            "bitstring": fallback["bitstring"],
            "selected_phases": fallback["selected_phases"],
            "objective_value": fallback["objective_value"],
            "qubo_objective": fallback["objective_value"],
            "expected_value": fallback["objective_value"],
            "counts": {"fallback": 1},
            "gamma": None,
            "beta": None,
            "constraint_penalty": constraint_penalty,
            "fallback_reason": str(QISKIT_IMPORT_ERROR),
        }

    variables = prepare_variables(data)
    if constraint_penalty <= 0:
        raise ValueError("constraint_penalty must be positive.")
    if parameter_steps < 1:
        raise ValueError("parameter_steps must be at least 1.")
    if shots < 1:
        raise ValueError("shots must be at least 1.")

    penalty = compute_constraint_penalty(
        variables,
        base_penalty=constraint_penalty,
        timing_penalty=timing_penalty,
        target_green_time_seconds=target_green_time_seconds,
    )
    qubo = build_qubo(
        variables,
        constraint_penalty=penalty,
        timing_penalty=timing_penalty,
        target_green_time_seconds=target_green_time_seconds,
    )
    backend = AerSimulator()
    best: dict | None = None

    # Search gamma and beta using measured QUBO expectations from Aer.
    for gamma_index in range(parameter_steps):
        gamma = 2.0 * pi * gamma_index / parameter_steps
        for beta_index in range(parameter_steps):
            beta = pi * beta_index / parameter_steps
            circuit = transpile(
                _qaoa_circuit(qubo, gamma, beta),
                backend,
                seed_transpiler=seed,
            )
            run_seed = None if seed is None else seed + gamma_index * parameter_steps + beta_index
            counts = backend.run(
                circuit,
                shots=shots,
                seed_simulator=run_seed,
            ).result().get_counts()
            expected_value = sum(
                count * qubo_value(_variable_order_bitstring(bitstring), qubo)
                for bitstring, count in counts.items()
            ) / shots
            if best is None or expected_value < best["expected_value"]:
                best = {
                    "gamma": gamma,
                    "beta": beta,
                    "expected_value": expected_value,
                    "counts": counts,
                }

    assert best is not None
    feasible_counts = {
        measured: count
        for measured, count in best["counts"].items()
        if _is_feasible(_variable_order_bitstring(measured), variables)
    }
    if not feasible_counts:
        raise RuntimeError(
            "Aer produced no feasible one-hot bitstring in the selected shots. "
            "Increase shots or adjust parameter_steps."
        )

    measured_bitstring = min(
        feasible_counts,
        key=lambda value: (
            qubo_value(_variable_order_bitstring(value), qubo),
            _variable_order_bitstring(value),
        ),
    )
    bitstring = _variable_order_bitstring(measured_bitstring)
    qubo_objective = qubo_value(bitstring, qubo)
    # For a feasible one-hot assignment, each intersection contributes exactly
    # -penalty to the QUBO. Add that omitted constant back so the
    # reported objective matches optimizer.optimize_classical().
    traffic_objective = qubo_objective + penalty * _number_of_intersections(variables)
    return {
        "method": "qaoa_aer_simulator",
        "backend": "AerSimulator",
        "bitstring": bitstring,
        "selected_phases": _selected_rows(variables, bitstring),
        "objective_value": traffic_objective,
        "qubo_objective": qubo_objective,
        "expected_value": best["expected_value"],
        "counts": best["counts"],
        "gamma": best["gamma"],
        "beta": best["beta"],
        "constraint_penalty": penalty,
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
    result = optimize_quantum(example, parameter_steps=3, shots=256)
    print("## QUANTUM OPTIMIZATION")
    print(f"Backend: {result['backend']}\n")
    print("Measured counts:")
    print(result["counts"])
    print("\nSelected phases:")
    for phase in result["selected_phases"]:
        print(f"Intersection {phase['intersection_id']} -> {phase['phase_id']}")
    print(f"\nQuantum objective: {result['objective_value']:.2f}")

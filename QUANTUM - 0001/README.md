# Quantum traffic signal optimization

## Team 1 -> Team 2 Integration

Team 1 generates traffic measurements and signal decisions as pandas
DataFrames. `team1_adapter.py` converts the actual Team 1 `GREEN` signal
decisions into Team 2's required schema: `intersection_id`, `phase_id`,
`queue_length`, and `green_time_seconds`.

Team 1 does not define an independent phase identifier. The adapter therefore
uses the existing signal-decision identity, `Intersection` plus `Road`, as the
deterministic `phase_id`. Red decisions have zero green time and are excluded
because Team 2 requires positive green-time candidates; no values are filled or
fabricated.

The dashboard reuses Team 1's NetworkX graph for the real road network. The
demo dataset has a separate demo network fallback, while arbitrary uploaded
CSV data is not assigned fabricated connectivity. Waiting time is calculated
by Team 2's optimizer rather than added to the adapter input.

Quantum optimization runs locally through Qiskit `AerSimulator` unless real
quantum hardware is explicitly configured. No fabricated quantum results are
used.
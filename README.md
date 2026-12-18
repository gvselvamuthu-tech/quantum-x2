# SYNTRA — Quantum Traffic Signal Optimization

**Live demo:** https://syntra-traffic.streamlit.app

**Intelligent Traffic Signal Optimization Using Classical and Quantum Computing**

Built for the **Quantexa 24 Hours Hackathon** (HackHere · SNS Innovation Hub, Coimbatore · 19–20 Sep 2026).

SYNTRA is a Streamlit control-room dashboard that selects the best green-signal phase
for every intersection in a road network. It formulates the problem as a **QUBO** and
solves it with a deterministic **classical optimizer** and a **QAOA quantum circuit**
simulated on Qiskit `AerSimulator`, then compares both results side by side.

## Features

- **Classical + Quantum optimization** — exhaustive classical search and one-layer QAOA
  grid search on a real Aer simulation; every count and objective comes from the run.
- **Graceful fallback** — if Qiskit cannot load (for example a blocked native DLL), the
  app automatically uses the classical optimizer and shows a clear notice instead of crashing.
- **Team 1 → Team 2 integration** — Team 1's NetworkX road graph, traffic generator and
  signal decisions are adapted into the optimizer schema (`team1_adapter.py`).
- **Live traffic control view** — animated four-way junction with queue meters, signal
  phases, emergency corridor highlighting and a network topology graph.
- **Tamil Nadu map** — interactive Folium map with location search and click-to-pin road
  topology detection.
- **Accident intelligence & SOS** — manual simulated accident, video-based motion test
  (OpenCV), priority green corridor routing and optional Twilio SMS alerts.
- **Modern dark UI** — glass cards, KPI snapshot, optimization result cards and charts.
  Input controls live in a collapsible side panel opened with the floating ⚙ icon.

## Project structure

```
dashboard.py            Streamlit UI (control room, map, SOS, results)
optimizer.py            QUBO construction + classical optimizer + validation
quantum.py              QAOA circuit + Aer simulation + classical fallback
team1_adapter.py        Adapts Team 1 traffic data to the Team 2 schema
team1_traffic_system/   Team 1 modules (network, traffic data, signals, emergency)
.streamlit/config.toml  Dark theme configuration
requirements.txt        Python dependencies
```

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
streamlit run dashboard.py
```

Open <http://localhost:8501>.

## Optional secrets

SMS alerts are optional. Create `.streamlit/secrets.toml` (git-ignored) only if you
want real SMS delivery:

```toml
EMERGENCY_PHONE_NUMBER = "10-digit-number"
TWILIO_ACCOUNT_SID = ""
TWILIO_AUTH_TOKEN = ""
TWILIO_FROM_NUMBER = ""
```

Without these values the SOS workflow still runs and reports `SMS provider not configured`.

## Team 1 integration notes

Team 1 generates traffic measurements and signal decisions as pandas DataFrames.
`team1_adapter.py` converts Team 1 `GREEN` signal decisions into Team 2's schema:
`intersection_id`, `phase_id`, `queue_length`, `green_time_seconds`. Team 1 has no
independent phase identifier, so the adapter uses the existing signal-decision identity
(`Intersection` + `Road`). Red decisions have zero green time and are excluded; no
values are filled or fabricated. The dashboard reuses Team 1's NetworkX graph for the
road network; demo or uploaded CSV data does not get fabricated connectivity.

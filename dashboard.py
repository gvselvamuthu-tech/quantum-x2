"""Streamlit dashboard for the Team 2 traffic optimization pipeline."""

from __future__ import annotations

from io import StringIO
from datetime import datetime
import json
import math
import urllib.parse
import urllib.request
import base64
import os
import tempfile
import time

try:
    import cv2
except ImportError:
    cv2 = None

import folium
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium


from optimizer import compare_results, optimize_classical, validate_input
from quantum import optimize_quantum
from team1_adapter import (
    TEAM1_GRAPH,
    adapt_team1_data,
    create_signal_decisions,
    generate_traffic_data,
    team1_shortest_route,
)

REQUIRED_COLUMNS = [
    "intersection_id",
    "phase_id",
    "queue_length",
    "green_time_seconds",
]

DEMO_CSV = """intersection_id,phase_id,queue_length,green_time_seconds
A,A_NS,12,35
A,A_EW,20,25
B,B_NS,8,30
B,B_EW,15,20
"""

VIDEO_MOTION_THRESHOLD = 35.0
VIDEO_SCENE_CHANGE_THRESHOLD = 0.30


def configured_emergency_phone_number() -> str | None:
    """Read the emergency destination from Streamlit secrets without exposing it."""
    try:
        number = st.secrets["EMERGENCY_PHONE_NUMBER"]
    except (KeyError, FileNotFoundError, TypeError):
        return None
    return str(number).strip() or None


def configured_twilio_value(name: str) -> str | None:
    """Read a Twilio provider value from Streamlit secrets without exposing it."""
    try:
        value = st.secrets[name]
    except (KeyError, FileNotFoundError, TypeError):
        return None
    return str(value).strip() or None


def send_sos_notification(
    location: str,
    alert_time: str,
    message: str | None = None,
) -> tuple[bool, str]:
    """Send the SOS alert through Twilio when its secrets are configured."""
    account_sid = configured_twilio_value("TWILIO_ACCOUNT_SID")
    auth_token = configured_twilio_value("TWILIO_AUTH_TOKEN")
    sender_number = configured_twilio_value("TWILIO_FROM_NUMBER")
    destination_number = configured_emergency_phone_number()
    if not all((account_sid, auth_token, sender_number)):
        return False, "SMS provider not configured"
    if not destination_number:
        return False, "Emergency phone number is not configured in Streamlit secrets."

    message = message or (
        f"🚨 ACCIDENT ALERT\nLocation: {location}\nTimestamp: {alert_time}"
    )
    form_data = urllib.parse.urlencode(
        {
            "To": f"+91{destination_number}",
            "From": sender_number,
            "Body": message,
        }
    ).encode("utf-8")
    credentials = base64.b64encode(f"{account_sid}:{auth_token}".encode("utf-8")).decode("ascii")
    request = urllib.request.Request(
        f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Messages.json",
        data=form_data,
        headers={"Authorization": f"Basic {credentials}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10):
            return True, "Emergency SOS sent to configured emergency contact."
    except Exception as error:
        return False, f"SOS notification could not be sent: {error}"


def trigger_sos_workflow(location: str, source: str = "Manual Simulation") -> tuple[bool, str]:
    """Activate the existing SOS corridor and notification workflow."""
    event_key = f"{source}:{location}"
    if st.session_state.get("sos_event_key") == event_key:
        return (
            bool(st.session_state.get("sos_notification_sent")),
            st.session_state.get("sos_notification_status", "SMS provider not configured"),
        )

    alert_time = datetime.now().strftime("%H:%M:%S IST")
    selected_map_location = st.session_state.get("selected_map_location", "Unavailable")
    traffic_summary = "Traffic information unavailable"
    traffic_data = st.session_state.get("traffic_data")
    if traffic_data is not None and not traffic_data.empty:
        queue = int(traffic_data["queue_length"].sum())
        traffic_summary = f"Vehicles/queue data: {len(traffic_data)} phases, {queue} queued vehicles"

    # Build one context-rich alert for both manual and video-triggered SOS events.
    destination = "J4" if location != "J4" else "J1"
    emergency_route = f"{location} -> {destination}"
    alert_message = (
        f"🚨 ACCIDENT ALERT\n"
        f"source: {source}\n"
        f"location: {location}\n"
        f"Selected map location: {selected_map_location}\n"
        f"{traffic_summary}\n"
        f"emergency route: {emergency_route.replace(' -> ', ' → ')}\n"
        f"timestamp: {alert_time}"
    )
    st.session_state.sos_active = True
    st.session_state.sos_location = location
    st.session_state.sos_incident = "Vehicle Accident Detected"
    st.session_state.sos_time = alert_time
    st.session_state.sos_detection_source = source
    st.session_state.sos_event_key = event_key
    st.session_state.incident_id = f"INC-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    st.session_state.incident_vehicles_involved = 2
    st.session_state.incident_timeline = [
        "Vehicle collision detected",
        "Accident classified",
        "SOS workflow activated",
        "Emergency route calculated",
        "SMS notification attempted",
        "Incident response active",
    ]
    sos_sent, sos_message = send_sos_notification(location, alert_time, alert_message)
    st.session_state.sos_notification_status = sos_message
    st.session_state.sos_notification_sent = sos_sent
    st.session_state.incident_sms_status = (
        "SMS SENT"
        if sos_sent
        else "NOT CONFIGURED"
        if sos_message == "SMS provider not configured"
        else "FAILED"
    )

    # Keep the existing project-network destination convention unchanged.
    st.session_state.emergency_start = location
    st.session_state.emergency_dest = destination
    st.session_state.emergency_start_selector = location
    st.session_state.emergency_dest_selector = destination
    st.session_state.user_manual_route = True
    st.session_state.selected_map_location = "Dharmapuri (Project Reference)"
    return sos_sent, sos_message


def render_accident_intelligence() -> None:
    """Render the active incident state without creating another SOS workflow."""
    st.markdown(
        "<div class='section-label'>🚨 ACCIDENT INTELLIGENCE</div>",
        unsafe_allow_html=True,
    )
    incident_id = st.session_state.get("incident_id")
    if not incident_id:
        with st.container(border=True):
            st.info("No active accident incident.")
        return

    sms_status = st.session_state.get("incident_sms_status", "NOT CONFIGURED")
    sms_detail = st.session_state.get("sos_notification_status", "SMS provider not configured")
    response_status = "ACTIVE" if st.session_state.get("sos_active") else "CLEARED"
    route = f"{st.session_state.get('emergency_start', 'J2')} → {st.session_state.get('emergency_dest', 'J4')}"
    timeline = st.session_state.get("incident_timeline", [])

    with st.container(border=True):
        st.markdown(
            "<div style='border-left:5px solid #ef4444; background:rgba(239,68,68,.12); border-radius:8px; padding:.75rem 1rem; margin-bottom:.8rem;'>"
            "<strong style='color:#fca5a5; font-size:1.15rem;'>🚨 ACCIDENT DETECTED</strong>"
            "<div style='color:#cbd5e1; margin-top:.25rem;'>Live incident response telemetry from the shared SOS workflow.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        summary_columns = st.columns(4)
        with summary_columns[0]:
            st.metric("Incident ID", incident_id)
        with summary_columns[1]:
            st.metric("Severity", "CRITICAL")
        with summary_columns[2]:
            st.metric("Vehicles involved", st.session_state.get("incident_vehicles_involved", 2))
        with summary_columns[3]:
            st.metric("Response Status", response_status)

        detail_columns = st.columns(2)
        with detail_columns[0]:
            st.markdown(
                f"**Detection source:** {st.session_state.get('sos_detection_source', 'Startup Accident Simulation')}  \n"
                f"**Location:** {st.session_state.get('sos_location', 'J2')}  \n"
                f"**Detection timestamp:** {st.session_state.get('sos_time', 'Unavailable')}  \n"
                f"**SOS Workflow:** {'ACTIVE' if st.session_state.get('sos_active') else 'CLEARED'}"
            )
        with detail_columns[1]:
            st.markdown(
                f"**Emergency route:** {route}  \n"
                f"**Accident Detection:** DETECTED  \n"
                f"**SMS:** {sms_status}  \n"
                f"**SMS provider status:** {sms_detail}"
            )
            if sms_status == "NOT CONFIGURED":
                st.warning("SMS provider not configured")
            elif sms_status == "SMS SENT":
                st.success("SMS SENT")
            else:
                st.error(sms_detail)

        st.markdown("**Live event timeline**")
        st.markdown(
            "\n".join(
                f"{index}. {'✅' if index < len(timeline) else '○'} {event}"
                for index, event in enumerate(timeline, start=1)
            )
        )


def analyze_video_file(video_path: str, progress_callback=None) -> dict:
    """Run a lightweight motion/scene-change accident prototype on video frames."""
    if cv2 is None:
        raise RuntimeError("OpenCV is not installed. Install the project requirements and try again.")

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("OpenCV could not decode this video file.")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    previous_gray = None
    processed_frames = 0
    event_frames = 0
    max_score = 0.0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            processed_frames += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if previous_gray is not None:
                frame_delta = cv2.absdiff(previous_gray, gray)
                motion_mean = float(frame_delta.mean())
                changed_ratio = float((frame_delta > 30).mean())
                score = max(
                    motion_mean / VIDEO_MOTION_THRESHOLD,
                    changed_ratio / VIDEO_SCENE_CHANGE_THRESHOLD,
                )
                max_score = max(max_score, score)
                if score >= 1.0:
                    event_frames += 1
            previous_gray = gray
            if progress_callback and frame_count > 0 and processed_frames % 5 == 0:
                progress_callback(min(processed_frames / frame_count, 1.0))
    finally:
        capture.release()

    if processed_frames == 0:
        raise RuntimeError("OpenCV could not read any frames from this video.")

    duration = processed_frames / fps if fps > 0 else 0.0
    return {
        "accident_detected": event_frames >= 2 or max_score >= 1.5,
        "confidence": min(max_score / 2.0, 1.0),
        "frames_processed": processed_frames,
        "duration_seconds": duration,
        "event_frames": event_frames,
    }


st.set_page_config(
    page_title="Smart Traffic Signal Optimization",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def demo_data() -> pd.DataFrame:
    """Return the small dataset used for the first hackathon demonstration."""
    return pd.read_csv(StringIO(DEMO_CSV))


@st.cache_data(show_spinner=False)
def run_classical(data: pd.DataFrame) -> dict:
    return optimize_classical(data)


@st.cache_data(show_spinner=False)
def run_quantum(data: pd.DataFrame, shots: int, parameter_steps: int, seed: int) -> dict:
    return optimize_quantum(data, shots=shots, parameter_steps=parameter_steps, seed=seed)


def format_error(error: Exception) -> str:
    return str(error) or error.__class__.__name__


def selected_status(result: dict | None) -> pd.DataFrame:
    if not result:
        return pd.DataFrame(columns=["Intersection", "Selected Phase", "Green Time", "Queue"])
    rows = pd.DataFrame(result["selected_phases"])
    return rows.rename(
        columns={
            "intersection_id": "Intersection",
            "phase_id": "Selected Phase",
            "green_time_seconds": "Green Time",
            "queue_length": "Queue",
        }
    )[["Intersection", "Selected Phase", "Green Time", "Queue"]]


def draw_network(
    data: pd.DataFrame,
    result: dict | None = None,
    route: list[str] | None = None,
    graph: nx.Graph | None = None,
    network_label: str = "Demo network",
    accident_node: str | None = None,
) -> None:
    """Draw the supplied graph, or the demo chain for the demo dataset only."""
    intersections = data["intersection_id"].drop_duplicates().astype(str).tolist()
    if graph is None and network_label != "Demo network":
        st.info("No network graph is available for this uploaded dataset.")
        return
    if graph is None:
        graph = nx.Graph()
        graph.add_nodes_from(intersections)
        graph.add_edges_from(zip(intersections, intersections[1:]))
    else:
        graph = graph.copy()
    st.caption(f"{network_label}  |  {graph.number_of_nodes()} nodes  |  {graph.number_of_edges()} roads")

    selected_by_intersection = {}
    if result:
        selected_by_intersection = {
            str(row["intersection_id"]): row for row in result["selected_phases"]
        }

    labels = {}
    for intersection in intersections:
        rows = data[data["intersection_id"].astype(str) == intersection]
        queue = rows["queue_length"].astype(float).sum()
        selected = selected_by_intersection.get(intersection)
        phase = selected["phase_id"] if selected else " / ".join(rows["phase_id"].astype(str))
        acc_tag = " [ACCIDENT]" if intersection == accident_node else ""
        labels[intersection] = f"{intersection}{acc_tag}\nQueue: {queue:.0f}\nPhase: {phase}"

    if set(graph.nodes) == {"J1", "J2", "J3", "J4"}:
        positions = {
            "J1": (0.0, 1.2),
            "J2": (2.0, 1.2),
            "J3": (0.0, 0.0),
            "J4": (2.0, 0.0),
        }
    elif graph is not None and len(graph.nodes) > 2:
        positions = nx.spring_layout(graph, seed=42)
    else:
        positions = {intersection: (index, 0) for index, intersection in enumerate(intersections)}

    route = route or []
    route_edges = set(zip(route, route[1:])) | set(zip(route[1:], route))
    traffic_by_road = {}
    for _, row in data.iterrows():
        traffic_by_road[str(row["phase_id"]).split("::", 1)[-1]] = float(row["queue_length"])
    node_colors = [
        "#ef4444" if node == accident_node
        else "#22c55e" if node in route
        else "#20d9ff"
        for node in graph.nodes
    ]
    edge_colors = []
    edge_widths = []
    for first, second in graph.edges:
        edge = f"{first} - {second}"
        reverse_edge = f"{second} - {first}"
        queue = traffic_by_road.get(edge, traffic_by_road.get(reverse_edge, 0))
        is_route_edge = (first, second) in route_edges
        edge_colors.append(
            "#22c55e"
            if is_route_edge
            else "#f59e0b"
            if queue > 35
            else "#3b82f6"
        )
        edge_widths.append(5.0 if is_route_edge else 2.5)

    figure, axis = plt.subplots(figsize=(max(8, len(intersections) * 2.3), 3.5))
    figure.patch.set_facecolor("#14263d")
    axis.set_facecolor("#14263d")
    nx.draw_networkx_edges(graph, positions, edge_color=edge_colors, width=edge_widths, ax=axis)
    nx.draw_networkx_nodes(
        graph,
        positions,
        node_color=node_colors,
        node_size=3200,
        edgecolors="#f8fafc",
        linewidths=1.8,
        ax=axis,
    )
    nx.draw_networkx_labels(
        graph,
        positions,
        labels=labels,
        font_size=9,
        font_color="#ecfaff",
        font_weight="bold",
        ax=axis,
    )
    axis.set_axis_off()
    st.pyplot(figure, clear_figure=True, width="stretch")


DEFAULT_LOCATION_KEY = "Dharmapuri (Project Reference)"


TAMIL_NADU_LOCATIONS = {
    "Dharmapuri (Project Reference)": {
        "coords": [12.1277, 78.1579],
        "name": "Dharmapuri",
        "description": "Four Roads Junction — Project Reference Junction (Team 1 J1-J4 Network)",
        "junction": "Four Roads Junction",
        "topology": "FOUR-WAY",
        "is_reference": True,
        "osm_highway": "primary / secondary crossroad",
        "connected_arms": ["NORTH", "EAST", "SOUTH", "WEST"],
        "road_names": {
            "NORTH": "J1 - J2 (Pennagaram Main Road)",
            "EAST": "J1 - J3 (Harur Road)",
            "SOUTH": "J2 - J4 (Salem Bypass)",
            "WEST": "J2 - J3 (Netaji Bypass)",
        },
    },
    "Chennai (Anna Salai — One-Way)": {
        "coords": [13.0604, 80.2496],
        "name": "Chennai",
        "description": "Anna Salai Metro Corridor — Verified OSM oneway: yes",
        "junction": "Anna Salai One-Way Corridor",
        "topology": "ONE-WAY",
        "is_reference": False,
        "osm_highway": "primary",
        "oneway": True,
        "connected_arms": ["WEST"],
        "road_names": {
            "WEST": "Anna Salai (One-Way West ➡ East)",
        },
    },
    "Salem (Omalur Main Road — Two-Way)": {
        "coords": [11.6643, 78.1460],
        "name": "Salem",
        "description": "Omalur Main Road Arterial — Verified OSM 2-lane bidirectional road",
        "junction": "Omalur Main Road Corridor",
        "topology": "TWO-WAY",
        "is_reference": False,
        "osm_highway": "primary",
        "oneway": False,
        "connected_arms": ["WEST", "EAST"],
        "road_names": {
            "WEST": "Omalur Main Road (Eastbound ➡)",
            "EAST": "Omalur Main Road (Westbound ⬅)",
        },
    },
    "Coimbatore (Cross Cut Road — T-Junction)": {
        "coords": [11.0168, 76.9558],
        "name": "Coimbatore",
        "description": "Gandhipuram Cross Cut — Verified OSM 3-way T-junction",
        "junction": "Gandhipuram Cross Cut T-Junction",
        "topology": "THREE-WAY",
        "is_reference": False,
        "osm_highway": "secondary / tertiary",
        "oneway": False,
        "connected_arms": ["NORTH", "WEST", "EAST"],
        "road_names": {
            "NORTH": "Cross Cut Road Stem",
            "WEST": "Dr. Nanjappa Road (West arm)",
            "EAST": "Dr. Nanjappa Road (East arm)",
        },
    },
    "Madurai (Goripalayam — Four-Way)": {
        "coords": [9.9252, 78.1198],
        "name": "Madurai",
        "description": "Goripalayam Crossroad — Verified OSM 4-way cross junction",
        "junction": "Goripalayam Junction",
        "topology": "FOUR-WAY",
        "is_reference": False,
        "osm_highway": "primary / secondary",
        "oneway": False,
        "connected_arms": ["NORTH", "EAST", "SOUTH", "WEST"],
        "road_names": {
            "NORTH": "Alagarkoil Road",
            "EAST": "Panagal Road",
            "SOUTH": "AV Bridge Road",
            "WEST": "Sellur Road",
        },
    },
    "Tiruppur (Pushpa Theatre — T-Junction)": {
        "coords": [11.1085, 77.3411],
        "name": "Tiruppur",
        "description": "Pushpa Theatre Junction — Verified OSM 3-way T-junction",
        "junction": "Pushpa Theatre Junction",
        "topology": "THREE-WAY",
        "is_reference": False,
        "osm_highway": "tertiary / secondary",
        "oneway": False,
        "connected_arms": ["WEST", "EAST", "SOUTH"],
        "road_names": {
            "WEST": "Kumaran Road (West)",
            "EAST": "Kumaran Road (East)",
            "SOUTH": "Avinashi Road Stem",
        },
    },
}

# Backward compatibility alias lookups
TAMIL_NADU_LOCATIONS["Chennai"] = TAMIL_NADU_LOCATIONS["Chennai (Anna Salai — One-Way)"]
TAMIL_NADU_LOCATIONS["Salem"] = TAMIL_NADU_LOCATIONS["Salem (Omalur Main Road — Two-Way)"]
TAMIL_NADU_LOCATIONS["Coimbatore"] = TAMIL_NADU_LOCATIONS["Coimbatore (Cross Cut Road — T-Junction)"]
TAMIL_NADU_LOCATIONS["Madurai"] = TAMIL_NADU_LOCATIONS["Madurai (Goripalayam — Four-Way)"]
TAMIL_NADU_LOCATIONS["Tiruppur"] = TAMIL_NADU_LOCATIONS["Tiruppur (Pushpa Theatre — T-Junction)"]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_osm_road_data(lat: float, lon: float, radius: int = 65) -> dict | None:
    """Fetch nearby OpenStreetMap road ways around coordinates using Overpass API."""
    query = f"""[out:json][timeout:3];
way(around:{radius}, {lat}, {lon})["highway"];
out tags geom;
"""
    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]
    for endpoint in endpoints:
        try:
            url = endpoint + "?data=" + urllib.parse.quote(query)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "SmartTrafficSignalOptimization/1.0 (Student Project)"},
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode())
                if "elements" in data:
                    return data
        except Exception:
            continue
    return None


def detect_road_topology(
    location_name: str,
    custom_coords: list[float] | None = None,
    coords: list[float] | None = None,
) -> dict:
    """Detect road topology using OpenStreetMap metadata, oneway tags, and geometry.
    
    Returns topology classification: ONE-WAY, TWO-WAY, THREE-WAY, or FOUR-WAY.
    """
    # 1. Preset verified location check
    if location_name in TAMIL_NADU_LOCATIONS:
        preset = TAMIL_NADU_LOCATIONS[location_name]
        return {
            "topology": preset["topology"],
            "title": f"🚦 {preset['topology']} TRAFFIC CONTROL",
            "road_name": preset["junction"],
            "description": preset["description"],
            "is_reference": preset.get("is_reference", False),
            "connected_arms": preset["connected_arms"],
            "road_names": preset["road_names"],
            "status": "verified_preset",
            "message": None,
        }

    # 2. Coordinates lookup for custom pin
    pin_coords = custom_coords or coords
    if not pin_coords and location_name.startswith("Pinned:"):
        try:
            parts = location_name.replace("Pinned:", "").replace("°", "").replace("N", "").replace("E", "").split(",")
            pin_coords = [float(parts[0].strip()), float(parts[1].strip())]
        except Exception:
            pin_coords = None

    if not pin_coords:
        return {
            "topology": "FOUR-WAY",
            "title": "🚦 FOUR-WAY TRAFFIC CONTROL",
            "road_name": "Default Intersection",
            "description": "Fallback simulation",
            "is_reference": False,
            "connected_arms": ["NORTH", "EAST", "SOUTH", "WEST"],
            "road_names": {"NORTH": "Approach North", "EAST": "Approach East", "SOUTH": "Approach South", "WEST": "Approach West"},
            "status": "unavailable",
            "message": "Road topology unavailable for this location",
        }

    # 3. Boundary check for valid land coordinate in Tamil Nadu
    lat, lon = pin_coords
    if not (8.0 <= lat <= 13.6 and 76.0 <= lon <= 80.5):
        return {
            "topology": "FOUR-WAY",
            "title": "🚦 FOUR-WAY TRAFFIC CONTROL",
            "road_name": f"Coordinates ({lat:.4f}, {lon:.4f})",
            "description": "Location outside supported Tamil Nadu road network",
            "is_reference": False,
            "connected_arms": ["NORTH", "EAST", "SOUTH", "WEST"],
            "road_names": {"NORTH": "Approach North", "EAST": "Approach East", "SOUTH": "Approach South", "WEST": "Approach West"},
            "status": "unavailable",
            "message": "Road topology unavailable for this location",
        }

    # 4. Live OpenStreetMap Overpass Query
    osm_data = fetch_osm_road_data(lat, lon)
    if not osm_data or not osm_data.get("elements"):
        return {
            "topology": "FOUR-WAY",
            "title": "🚦 FOUR-WAY TRAFFIC CONTROL",
            "road_name": f"Pin at {lat:.4f}° N, {lon:.4f}° E",
            "description": "No nearby OpenStreetMap road data found",
            "is_reference": False,
            "connected_arms": ["NORTH", "EAST", "SOUTH", "WEST"],
            "road_names": {"NORTH": "Approach North", "EAST": "Approach East", "SOUTH": "Approach South", "WEST": "Approach West"},
            "status": "unavailable",
            "message": "Road topology unavailable for this location",
        }

    valid_ways = []
    for el in osm_data["elements"]:
        if el.get("type") == "way":
            hw = el.get("tags", {}).get("highway")
            if hw not in ("footway", "path", "steps", "pedestrian", "cycleway", "service", "track", None):
                valid_ways.append(el)

    if not valid_ways:
        return {
            "topology": "FOUR-WAY",
            "title": "🚦 FOUR-WAY TRAFFIC CONTROL",
            "road_name": f"Pin at {lat:.4f}° N, {lon:.4f}° E",
            "description": "No drivable road segments found nearby",
            "is_reference": False,
            "connected_arms": ["NORTH", "EAST", "SOUTH", "WEST"],
            "road_names": {"NORTH": "Approach North", "EAST": "Approach East", "SOUTH": "Approach South", "WEST": "Approach West"},
            "status": "unavailable",
            "message": "Road topology unavailable for this location",
        }

    is_any_oneway = any(w.get("tags", {}).get("oneway") in ("yes", "true", "1", "-1") for w in valid_ways)
    primary_name = None
    for w in valid_ways:
        name = w.get("tags", {}).get("name")
        if name:
            primary_name = name
            break
    if not primary_name:
        primary_name = f"OSM Road ({valid_ways[0].get('tags', {}).get('highway', 'road')})"

    directions = set()
    for w in valid_ways:
        geom = w.get("geom", [])
        if len(geom) >= 2:
            dists = [math.hypot(pt["lat"] - lat, pt["lon"] - lon) for pt in geom]
            closest_idx = dists.index(min(dists))
            if closest_idx > 0:
                p_out = (geom[0]["lat"], geom[0]["lon"])
                p_c = (geom[closest_idx]["lat"], geom[closest_idx]["lon"])
                dlat = math.radians(p_out[0] - p_c[0])
                dlon = math.radians(p_out[1] - p_c[1])
                b = (math.degrees(math.atan2(math.sin(dlon)*math.cos(math.radians(p_out[0])), math.cos(math.radians(p_c[0]))*math.sin(math.radians(p_out[0])) - math.sin(math.radians(p_c[0]))*math.cos(math.radians(p_out[0]))*math.cos(dlon))) + 360) % 360
                d = "EAST" if 45 <= b < 135 else "SOUTH" if 135 <= b < 225 else "WEST" if 225 <= b < 315 else "NORTH"
                directions.add(d)
            if closest_idx < len(geom) - 1:
                p_out = (geom[-1]["lat"], geom[-1]["lon"])
                p_c = (geom[closest_idx]["lat"], geom[closest_idx]["lon"])
                dlat = math.radians(p_out[0] - p_c[0])
                dlon = math.radians(p_out[1] - p_c[1])
                b = (math.degrees(math.atan2(math.sin(dlon)*math.cos(math.radians(p_out[0])), math.cos(math.radians(p_c[0]))*math.sin(math.radians(p_out[0])) - math.sin(math.radians(p_c[0]))*math.cos(math.radians(p_out[0]))*math.cos(dlon))) + 360) % 360
                d = "EAST" if 45 <= b < 135 else "SOUTH" if 135 <= b < 225 else "WEST" if 225 <= b < 315 else "NORTH"
                directions.add(d)

    branch_count = len(directions)
    if branch_count <= 2:
        if is_any_oneway:
            top_type = "ONE-WAY"
            arms = ["WEST"]
        else:
            top_type = "TWO-WAY"
            arms = ["WEST", "EAST"]
    elif branch_count == 3:
        top_type = "THREE-WAY"
        arms = sorted(list(directions)) if len(directions) == 3 else ["NORTH", "WEST", "EAST"]
    else:
        top_type = "FOUR-WAY"
        arms = ["NORTH", "EAST", "SOUTH", "WEST"]

    return {
        "topology": top_type,
        "title": f"🚦 {top_type} TRAFFIC CONTROL",
        "road_name": primary_name,
        "description": f"Detected from OpenStreetMap ({len(valid_ways)} connected segments)",
        "is_reference": False,
        "connected_arms": arms,
        "road_names": {arm: f"{primary_name} ({arm})" for arm in arms},
        "status": "detected_osm",
        "message": None,
    }


def render_tamil_nadu_map(
    selected_location_name: str,
    active_route: list[str] | None = None,
) -> None:
    """Render an interactive Folium map for Tamil Nadu with OpenStreetMap tiles and pin selection."""
    st.markdown("<div class='section-label'>🗺️ TAMIL NADU TRAFFIC MAP</div>", unsafe_allow_html=True)
    st.markdown("<div class='map-disclaimer'>MAP REFERENCE — NOT LIVE TRAFFIC DATA</div>", unsafe_allow_html=True)

    with st.container(border=True):
        map_col1, map_col2 = st.columns([1.1, 2.0], gap="medium")
        with map_col1:
            st.markdown("<div class='card-kicker'>LOCATION SEARCH & SELECTOR</div>", unsafe_allow_html=True)
            primary_keys = [k for k in TAMIL_NADU_LOCATIONS.keys() if "(" in k]
            if st.session_state.get("custom_pin_name") and st.session_state.custom_pin_name not in primary_keys:
                primary_keys.append(st.session_state.custom_pin_name)

            curr_idx = primary_keys.index(selected_location_name) if selected_location_name in primary_keys else 0
            selected = st.selectbox(
                "Search / Select Tamil Nadu monitoring location:",
                primary_keys,
                index=curr_idx,
                key="tn_loc_selectbox",
            )
            if selected != st.session_state.get("selected_map_location"):
                st.session_state.selected_map_location = selected
                st.rerun()

            loc_info = TAMIL_NADU_LOCATIONS.get(
                selected,
                {
                    "coords": st.session_state.get("custom_pin_coords", [12.1277, 78.1579]),
                    "name": "Custom Location",
                    "junction": selected,
                    "description": "User selected pin on Tamil Nadu map",
                    "topology": "FOUR-WAY",
                    "is_reference": False,
                }
            )
            st.markdown(f"**Location:** `{loc_info['name']}`")
            st.markdown(f"**Junction:** {loc_info['junction']}")
            st.caption(f"Coordinates: {loc_info['coords'][0]:.4f}° N, {loc_info['coords'][1]:.4f}° E")
            st.caption(f"Context: {loc_info['description']}")

            if loc_info.get("is_reference"):
                st.markdown(
                    "<div style='background:rgba(34,197,94,0.15); border:1px solid #22c55e; border-radius:8px; padding:0.45rem 0.65rem; color:#86efac; font-size:0.75rem; font-weight:800; margin-top:0.4rem;'>"
                    "★ PROJECT REFERENCE LOCATION: Four Roads Junction, Dharmapuri, Tamil Nadu"
                    "</div>",
                    unsafe_allow_html=True,
                )
                if active_route:
                    if st.session_state.get("sos_active"):
                        st.markdown(
                            f"<div style='background:rgba(239,68,68,0.22); border:1px solid #ef4444; border-radius:8px; padding:0.45rem 0.65rem; color:#fca5a5; font-size:0.75rem; font-weight:800; margin-top:0.4rem;'>"
                            f"🚨 SOS ACCIDENT ALERT @ {st.session_state.get('sos_location', 'J2')} · Priority Corridor: {' → '.join(active_route)}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"<div style='background:rgba(239,68,68,0.15); border:1px solid #ef4444; border-radius:8px; padding:0.45rem 0.65rem; color:#fca5a5; font-size:0.75rem; font-weight:700; margin-top:0.4rem;'>"
                            f"🚑 Active Corridor: {' → '.join(active_route)}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
            else:
                st.markdown(
                    "<div style='background:rgba(59,130,246,0.15); border:1px solid #3b82f6; border-radius:8px; padding:0.45rem 0.65rem; color:#93c5fd; font-size:0.75rem; margin-top:0.4rem;'>"
                    "📍 Regional Node · Map Reference Only (Not Live Traffic)"
                    "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div style='background:rgba(148,163,184,0.12); border:1px solid #475569; border-radius:8px; padding:0.45rem 0.65rem; color:#cbd5e1; font-size:0.75rem; margin-top:0.4rem;'>"
                    "🚑 Emergency corridor available only for the project network."
                    "</div>",
                    unsafe_allow_html=True,
                )

            st.caption("💡 Click anywhere on the map to pin a location and detect its road topology.")

        with map_col2:
            zoom_level = 15 if loc_info.get("is_reference") else 13
            tn_map = folium.Map(
                location=loc_info["coords"],
                zoom_start=zoom_level,
                tiles="OpenStreetMap",
                control_scale=True,
            )

            ref_info = TAMIL_NADU_LOCATIONS["Dharmapuri (Project Reference)"]
            folium.Marker(
                location=ref_info["coords"],
                popup="<b>PROJECT REFERENCE JUNCTION</b><br>Four Roads Junction, Dharmapuri, Tamil Nadu",
                tooltip="Project Reference: Four Roads Junction, Dharmapuri, Tamil Nadu",
                icon=folium.Icon(color="green", icon="star", prefix="fa"),
            ).add_to(tn_map)

            if selected != "Dharmapuri (Project Reference)":
                folium.Marker(
                    location=loc_info["coords"],
                    popup=f"<b>{loc_info['name']}</b><br>{loc_info['junction']}",
                    tooltip=f"Selected: {loc_info['name']}",
                    icon=folium.Icon(color="red", icon="crosshairs", prefix="fa"),
                ).add_to(tn_map)

            for k in primary_keys:
                if k in (selected, "Dharmapuri (Project Reference)") or k not in TAMIL_NADU_LOCATIONS:
                    continue
                v = TAMIL_NADU_LOCATIONS[k]
                folium.Marker(
                    location=v["coords"],
                    popup=f"<b>{v['name']}</b><br>{v['junction']}",
                    tooltip=f"{v['name']} ({v['junction']})",
                    icon=folium.Icon(color="blue", icon="info-sign"),
                ).add_to(tn_map)

            if loc_info.get("is_reference") and active_route:
                is_sos = st.session_state.get("sos_active", False)
                sos_loc = st.session_state.get("sos_location", "J2")
                tip_text = (
                    f"🚨 SOS ACCIDENT ALERT @ {sos_loc} | Priority Corridor: {' → '.join(active_route)}"
                    if is_sos
                    else f"Emergency Green Corridor Active: {' → '.join(active_route)}"
                )
                folium.Circle(
                    location=ref_info["coords"],
                    radius=900 if is_sos else 800,
                    color="#ef4444",
                    weight=4 if is_sos else 3,
                    fill=True,
                    fill_color="#ef4444",
                    fill_opacity=0.35 if is_sos else 0.2,
                    tooltip=tip_text,
                ).add_to(tn_map)

            map_data = st_folium(
                tn_map,
                height=380,
                returned_objects=["last_clicked"],
                use_container_width=True,
                key="tn_interactive_map",
            )

            if map_data and map_data.get("last_clicked"):
                click_lat = round(float(map_data["last_clicked"]["lat"]), 4)
                click_lng = round(float(map_data["last_clicked"]["lng"]), 4)
                prev_click = st.session_state.get("last_recorded_click")
                if prev_click != (click_lat, click_lng):
                    st.session_state.last_recorded_click = (click_lat, click_lng)
                    pin_name = f"Pinned: {click_lat:.4f}° N, {click_lng:.4f}° E"
                    st.session_state.custom_pin_name = pin_name
                    st.session_state.custom_pin_coords = [click_lat, click_lng]
                    st.session_state.selected_map_location = pin_name
                    st.session_state.tn_loc_selectbox = pin_name
                    st.rerun()


def _build_dynamic_traffic_control_html(
    approaches: dict,
    network_label: str,
    is_animated: bool,
    route: list[str],
    topology_info: dict,
) -> str:
    """Generate responsive SVG/HTML diagram dynamically based on detected topology."""
    topology_type = topology_info.get("topology", "FOUR-WAY")
    is_reference = topology_info.get("is_reference", False)
    road_title = topology_info.get("road_name", "Traffic Junction")
    paused_cls = "" if is_animated else "paused"
    route_text = " → ".join(route) if route and is_reference else "None"

    n = approaches.get("NORTH", {"road": "Approach North", "queue": 0, "volume": 0, "density": 0.0, "status": "RED", "green_time": 0, "is_emergency": False, "intersection": "J1"})
    e = approaches.get("EAST", {"road": "Approach East", "queue": 0, "volume": 0, "density": 0.0, "status": "RED", "green_time": 0, "is_emergency": False, "intersection": "J2"})
    s = approaches.get("SOUTH", {"road": "Approach South", "queue": 0, "volume": 0, "density": 0.0, "status": "RED", "green_time": 0, "is_emergency": False, "intersection": "J3"})
    w = approaches.get("WEST", {"road": "Approach West", "queue": 0, "volume": 0, "density": 0.0, "status": "RED", "green_time": 0, "is_emergency": False, "intersection": "J4"})

    def badge_html(app):
        if app["status"] == "GREEN":
            return f'<span class="badge badge-green">🟢 GREEN · {app["green_time"]}s</span>'
        return '<span class="badge badge-red">🔴 RED · 0s</span>'

    def emerg_html(app):
        if is_reference and app.get("is_emergency"):
            return '<div class="emerg-pill">🚑 AMBULANCE ROUTE (GREEN PRIORITY)</div>'
        return ""

    def queue_meter_html(q):
        pct = min(100, int((q / 60) * 100))
        color = "#22c55e" if q <= 10 else "#f59e0b" if q <= 35 else "#ef4444"
        return f'''
        <div style="background:#1e293b; border-radius:4px; height:6px; width:100%; margin-top:4px; overflow:hidden;">
            <div style="background:{color}; width:{pct}%; height:100%; border-radius:4px;"></div>
        </div>
        '''

    sig_n_green = n["status"] == "GREEN"
    sig_e_green = e["status"] == "GREEN"
    sig_s_green = s["status"] == "GREEN"
    sig_w_green = w["status"] == "GREEN"

    css_header = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
    <meta charset="UTF-8">
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ background: #0c1829; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #f8fafc; overflow: hidden; }}
        .container {{ position: relative; width: 100%; height: 580px; background: #0c1829; border-radius: 12px; overflow: hidden; border: 1px solid #1e3a5f; }}
        .paused, .paused * {{ animation-play-state: paused !important; }}
        .hud-card {{
            position: absolute;
            background: rgba(15, 23, 42, 0.94);
            border: 1px solid #334e68;
            border-radius: 10px;
            padding: 10px 14px;
            width: 250px;
            box-shadow: 0 6px 18px rgba(0,0,0,0.5);
            backdrop-filter: blur(8px);
            z-index: 20;
        }}
        .hud-card.emerg-card {{ border-color: #ef4444; box-shadow: 0 0 16px rgba(239,68,68,0.35); }}
        .hud-title {{ font-size: 10px; font-weight: 800; color: #38bdf8; letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 2px; display: flex; justify-content: space-between; }}
        .hud-road {{ font-size: 12px; font-weight: 800; color: #ffffff; margin-bottom: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
        .hud-row {{ display: flex; justify-content: space-between; font-size: 11px; color: #cbd5e1; margin-top: 3px; }}
        .hud-row strong {{ color: #ffffff; }}
        .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 800; letter-spacing: 0.03em; }}
        .badge-green {{ background: rgba(34, 197, 94, 0.2); border: 1px solid #22c55e; color: #4ade80; }}
        .badge-red {{ background: rgba(239, 68, 68, 0.2); border: 1px solid #ef4444; color: #f87171; }}
        .badge-blue {{ background: rgba(56, 189, 248, 0.2); border: 1px solid #38bdf8; color: #7dd3fc; }}
        .emerg-pill {{ background: rgba(239, 68, 68, 0.25); border: 1px solid #ef4444; color: #fca5a5; font-size: 9px; font-weight: 800; padding: 3px 6px; border-radius: 6px; margin-top: 5px; text-align: center; animation: pulseAlert 1.2s infinite alternate; }}
        @keyframes pulseAlert {{ 0% {{ opacity: 0.7; }} 100% {{ opacity: 1.0; }} }}
        .center-hub {{
            position: absolute;
            background: rgba(15, 23, 42, 0.95);
            border: 2px solid #38bdf8;
            border-radius: 10px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            z-index: 15;
            box-shadow: 0 0 20px rgba(56, 189, 248, 0.25);
            text-align: center;
            padding: 5px 8px;
        }}
        .center-hub-title {{ font-size: 9px; font-weight: 900; color: #38bdf8; letter-spacing: 0.05em; }}
        .center-hub-sub {{ font-size: 8px; color: #94a3b8; margin-top: 2px; }}
        .hud-nw {{ top: 12px; left: 12px; }}
        .hud-ne {{ top: 12px; right: 12px; }}
        .hud-sw {{ bottom: 12px; left: 12px; }}
        .hud-se {{ bottom: 12px; right: 12px; }}

        @keyframes flowNorth {{
            0% {{ transform: translateY(0px); opacity: 0; }}
            15% {{ opacity: 1; }}
            85% {{ opacity: 1; }}
            100% {{ transform: translateY(280px); opacity: 0; }}
        }}
        @keyframes flowSouth {{
            0% {{ transform: translateY(0px); opacity: 0; }}
            15% {{ opacity: 1; }}
            85% {{ opacity: 1; }}
            100% {{ transform: translateY(-280px); opacity: 0; }}
        }}
        @keyframes flowEast {{
            0% {{ transform: translateX(0px); opacity: 0; }}
            15% {{ opacity: 1; }}
            85% {{ opacity: 1; }}
            100% {{ transform: translateX(-400px); opacity: 0; }}
        }}
        @keyframes flowWest {{
            0% {{ transform: translateX(0px); opacity: 0; }}
            15% {{ opacity: 1; }}
            85% {{ opacity: 1; }}
            100% {{ transform: translateX(400px); opacity: 0; }}
        }}
        @keyframes flowOneWayL1 {{
            0% {{ transform: translateX(0px); opacity: 0; }}
            10% {{ opacity: 1; }}
            90% {{ opacity: 1; }}
            100% {{ transform: translateX(960px); opacity: 0; }}
        }}
        @keyframes flowOneWayL2 {{
            0% {{ transform: translateX(0px); opacity: 0; }}
            10% {{ opacity: 1; }}
            90% {{ opacity: 1; }}
            100% {{ transform: translateX(960px); opacity: 0; }}
        }}
        @keyframes flowEastbound {{
            0% {{ transform: translateX(0px); opacity: 0; }}
            10% {{ opacity: 1; }}
            90% {{ opacity: 1; }}
            100% {{ transform: translateX(960px); opacity: 0; }}
        }}
        @keyframes flowWestbound {{
            0% {{ transform: translateX(0px); opacity: 0; }}
            10% {{ opacity: 1; }}
            90% {{ opacity: 1; }}
            100% {{ transform: translateX(-960px); opacity: 0; }}
        }}
        .anim-car-n {{ animation: flowNorth 3.2s cubic-bezier(0.4, 0, 0.2, 1) infinite; }}
        .anim-car-n2 {{ animation: flowNorth 3.2s cubic-bezier(0.4, 0, 0.2, 1) infinite 1.6s; }}
        .anim-car-s {{ animation: flowSouth 3.2s cubic-bezier(0.4, 0, 0.2, 1) infinite; }}
        .anim-car-s2 {{ animation: flowSouth 3.2s cubic-bezier(0.4, 0, 0.2, 1) infinite 1.6s; }}
        .anim-car-w {{ animation: flowWest 3.8s cubic-bezier(0.4, 0, 0.2, 1) infinite; }}
        .anim-car-w2 {{ animation: flowWest 3.8s cubic-bezier(0.4, 0, 0.2, 1) infinite 1.9s; }}
        .anim-car-e {{ animation: flowEast 3.8s cubic-bezier(0.4, 0, 0.2, 1) infinite; }}
        .anim-car-e2 {{ animation: flowEast 3.8s cubic-bezier(0.4, 0, 0.2, 1) infinite 1.9s; }}
        .anim-oneway-1 {{ animation: flowOneWayL1 3.2s cubic-bezier(0.4, 0, 0.2, 1) infinite; }}
        .anim-oneway-2 {{ animation: flowOneWayL1 3.2s cubic-bezier(0.4, 0, 0.2, 1) infinite 1.6s; }}
        .anim-oneway-3 {{ animation: flowOneWayL2 3.6s cubic-bezier(0.4, 0, 0.2, 1) infinite 0.8s; }}
        .anim-oneway-4 {{ animation: flowOneWayL2 3.6s cubic-bezier(0.4, 0, 0.2, 1) infinite 2.4s; }}
        .anim-twoway-eb1 {{ animation: flowEastbound 3.4s cubic-bezier(0.4, 0, 0.2, 1) infinite; }}
        .anim-twoway-eb2 {{ animation: flowEastbound 3.4s cubic-bezier(0.4, 0, 0.2, 1) infinite 1.7s; }}
        .anim-twoway-wb1 {{ animation: flowWestbound 3.4s cubic-bezier(0.4, 0, 0.2, 1) infinite; }}
        .anim-twoway-wb2 {{ animation: flowWestbound 3.4s cubic-bezier(0.4, 0, 0.2, 1) infinite 1.7s; }}
        .emerg-veh-n {{ animation: flowNorth 2.4s linear infinite; filter: drop-shadow(0 0 8px #ef4444); }}
        .emerg-veh-s {{ animation: flowSouth 2.4s linear infinite; filter: drop-shadow(0 0 8px #ef4444); }}
        .emerg-veh-w {{ animation: flowWest 2.6s linear infinite; filter: drop-shadow(0 0 8px #ef4444); }}
        .emerg-veh-e {{ animation: flowEast 2.6s linear infinite; filter: drop-shadow(0 0 8px #ef4444); }}
    </style>
    </head>
    <body>
    <div class="container {paused_cls}">
    """

    if topology_type == "ONE-WAY":
        sig_green = sig_w_green or sig_n_green
        oneway_cars = f"""
        <g class="anim-oneway-1"><rect x="20" y="235" width="34" height="20" rx="4" fill="#38bdf8" /><rect x="24" y="238" width="8" height="14" rx="2" fill="#0f172a" /><circle cx="50" cy="238" r="2.5" fill="#fef08a" /><circle cx="50" cy="252" r="2.5" fill="#fef08a" /></g>
        <g class="anim-oneway-2"><rect x="20" y="235" width="34" height="20" rx="4" fill="#60a5fa" /><rect x="24" y="238" width="8" height="14" rx="2" fill="#0f172a" /><circle cx="50" cy="238" r="2.5" fill="#fef08a" /><circle cx="50" cy="252" r="2.5" fill="#fef08a" /></g>
        <g class="anim-oneway-3"><rect x="20" y="315" width="34" height="20" rx="4" fill="#38bdf8" /><rect x="24" y="318" width="8" height="14" rx="2" fill="#0f172a" /><circle cx="50" cy="318" r="2.5" fill="#fef08a" /><circle cx="50" cy="332" r="2.5" fill="#fef08a" /></g>
        <g class="anim-oneway-4"><rect x="20" y="315" width="34" height="20" rx="4" fill="#818cf8" /><rect x="24" y="318" width="8" height="14" rx="2" fill="#0f172a" /><circle cx="50" cy="318" r="2.5" fill="#fef08a" /><circle cx="50" cy="332" r="2.5" fill="#fef08a" /></g>
        """ if sig_green else """
        <g><rect x="510" y="235" width="32" height="20" rx="4" fill="#64748b" /><circle cx="511" cy="238" r="2" fill="#ef4444" /><circle cx="511" cy="252" r="2" fill="#ef4444" /></g>
        <g><rect x="470" y="235" width="32" height="20" rx="4" fill="#475569" /></g>
        <g><rect x="510" y="315" width="32" height="20" rx="4" fill="#64748b" /><circle cx="511" cy="318" r="2" fill="#ef4444" /><circle cx="511" cy="332" r="2" fill="#ef4444" /></g>
        <g><rect x="470" y="315" width="32" height="20" rx="4" fill="#475569" /></g>
        """

        svg_body = f"""
        <svg viewBox="0 0 1000 580" width="100%" height="100%">
            <!-- Road Asphalt One-Way -->
            <rect x="0" y="210" width="1000" height="160" fill="#1e293b" />
            <line x1="0" y1="210" x2="1000" y2="210" stroke="#475569" stroke-width="3" />
            <line x1="0" y1="370" x2="1000" y2="370" stroke="#475569" stroke-width="3" />
            <line x1="0" y1="290" x2="1000" y2="290" stroke="#ffffff" stroke-width="2" stroke-dasharray="16,14" />
            <line x1="560" y1="210" x2="560" y2="370" stroke="#ffffff" stroke-width="5" />
            <text x="140" y="260" fill="#38bdf8" font-size="20" font-weight="900" opacity="0.6">➡ ONE-WAY LANE 1</text>
            <text x="140" y="340" fill="#38bdf8" font-size="20" font-weight="900" opacity="0.6">➡ ONE-WAY LANE 2</text>
            <text x="680" y="300" fill="#38bdf8" font-size="20" font-weight="900" opacity="0.6">➡ ONE-WAY FORWARD</text>
            
            <!-- Signal Light -->
            <rect x="548" y="152" width="24" height="42" rx="4" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
            <circle cx="560" cy="163" r="6" fill="{'#ef4444' if not sig_green else '#331010'}" />
            <circle cx="560" cy="182" r="6" fill="{'#22c55e' if sig_green else '#052210'}" filter="{'drop-shadow(0 0 6px #22c55e)' if sig_green else 'none'}" />
            {oneway_cars}
        </svg>

        <div class="center-hub" style="left:430px; top:60px; width:140px; height:80px;">
            <div class="center-hub-title">ONE-WAY ROAD</div>
            <div class="center-hub-sub">{road_title}</div>
            <div style="font-size:8px; color:#38bdf8; font-weight:800; margin-top:2px;">DIRECTION: WEST ➡ EAST</div>
        </div>

        <div class="hud-card hud-nw">
            <div class="hud-title"><span>WEST INBOUND APPROACH</span>{badge_html(w)}</div>
            <div class="hud-road">{w['road']}</div>
            <div class="hud-row"><span>Vehicles: <strong>{w['volume']}</strong></span><span>Density: <strong>{w['density']:.1f}</strong></span></div>
            <div class="hud-row"><span>Queue: <strong>{w['queue']} veh</strong></span><span>Green: <strong>{w['green_time']}s</strong></span></div>
            {queue_meter_html(w['queue'])}
            <div class="badge badge-blue" style="margin-top:6px;">OSM REGULATION: oneway=yes</div>
        </div>
        """
        return css_header + svg_body + "</div></body></html>"

    elif topology_type == "TWO-WAY":
        eb_cars = f"""
        <g class="anim-twoway-eb1"><rect x="20" y="240" width="34" height="20" rx="4" fill="#38bdf8" /><circle cx="50" cy="242" r="2.5" fill="#fef08a" /><circle cx="50" cy="256" r="2.5" fill="#fef08a" /></g>
        <g class="anim-twoway-eb2"><rect x="20" y="240" width="34" height="20" rx="4" fill="#60a5fa" /><circle cx="50" cy="242" r="2.5" fill="#fef08a" /><circle cx="50" cy="256" r="2.5" fill="#fef08a" /></g>
        """ if sig_w_green else """
        <g><rect x="500" y="240" width="32" height="20" rx="4" fill="#64748b" /><circle cx="501" cy="242" r="2" fill="#ef4444" /><circle cx="501" cy="256" r="2" fill="#ef4444" /></g>
        """

        wb_cars = f"""
        <g class="anim-twoway-wb1"><rect x="940" y="320" width="34" height="20" rx="4" fill="#38bdf8" /><circle cx="943" cy="322" r="2.5" fill="#fef08a" /><circle cx="943" cy="336" r="2.5" fill="#fef08a" /></g>
        <g class="anim-twoway-wb2"><rect x="940" y="320" width="34" height="20" rx="4" fill="#60a5fa" /><circle cx="943" cy="322" r="2.5" fill="#fef08a" /><circle cx="943" cy="336" r="2.5" fill="#fef08a" /></g>
        """ if sig_e_green else """
        <g><rect x="470" y="320" width="32" height="20" rx="4" fill="#64748b" /><circle cx="501" cy="322" r="2" fill="#ef4444" /><circle cx="501" cy="336" r="2" fill="#ef4444" /></g>
        """

        svg_body = f"""
        <svg viewBox="0 0 1000 580" width="100%" height="100%">
            <!-- Road Asphalt Two-Way -->
            <rect x="0" y="210" width="1000" height="160" fill="#1e293b" />
            <line x1="0" y1="210" x2="1000" y2="210" stroke="#475569" stroke-width="3" />
            <line x1="0" y1="370" x2="1000" y2="370" stroke="#475569" stroke-width="3" />
            <line x1="0" y1="288" x2="1000" y2="288" stroke="#eab308" stroke-width="2.5" />
            <line x1="0" y1="292" x2="1000" y2="292" stroke="#eab308" stroke-width="2.5" stroke-dasharray="12,10" />
            <line x1="540" y1="210" x2="540" y2="288" stroke="#ffffff" stroke-width="5" />
            <line x1="460" y1="292" x2="460" y2="370" stroke="#ffffff" stroke-width="5" />
            <text x="200" y="258" fill="#94a3b8" font-size="18" font-weight="bold">➡ EASTBOUND LANE</text>
            <text x="660" y="338" fill="#94a3b8" font-size="18" font-weight="bold">⬅ WESTBOUND LANE</text>
            
            <!-- Signals -->
            <rect x="528" y="152" width="24" height="42" rx="4" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
            <circle cx="540" cy="163" r="6" fill="{'#ef4444' if not sig_w_green else '#331010'}" />
            <circle cx="540" cy="182" r="6" fill="{'#22c55e' if sig_w_green else '#052210'}" />
            
            <rect x="448" y="385" width="24" height="42" rx="4" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
            <circle cx="460" cy="396" r="6" fill="{'#ef4444' if not sig_e_green else '#331010'}" />
            <circle cx="460" cy="415" r="6" fill="{'#22c55e' if sig_e_green else '#052210'}" />
            {eb_cars}
            {wb_cars}
        </svg>

        <div class="center-hub" style="left:430px; top:60px; width:140px; height:80px;">
            <div class="center-hub-title">TWO-WAY ROAD</div>
            <div class="center-hub-sub">{road_title}</div>
            <div style="font-size:8px; color:#22c55e; font-weight:800; margin-top:2px;">BIDIRECTIONAL TRAFFIC</div>
        </div>

        <div class="hud-card hud-nw">
            <div class="hud-title"><span>EASTBOUND APPROACH (➡)</span>{badge_html(w)}</div>
            <div class="hud-road">{w['road']}</div>
            <div class="hud-row"><span>Vehicles: <strong>{w['volume']}</strong></span><span>Density: <strong>{w['density']:.1f}</strong></span></div>
            <div class="hud-row"><span>Queue: <strong>{w['queue']} veh</strong></span><span>Green: <strong>{w['green_time']}s</strong></span></div>
            {queue_meter_html(w['queue'])}
        </div>

        <div class="hud-card hud-se">
            <div class="hud-title"><span>WESTBOUND APPROACH (⬅)</span>{badge_html(e)}</div>
            <div class="hud-road">{e['road']}</div>
            <div class="hud-row"><span>Vehicles: <strong>{e['volume']}</strong></span><span>Density: <strong>{e['density']:.1f}</strong></span></div>
            <div class="hud-row"><span>Queue: <strong>{e['queue']} veh</strong></span><span>Green: <strong>{e['green_time']}s</strong></span></div>
            {queue_meter_html(e['queue'])}
        </div>
        """
        return css_header + svg_body + "</div></body></html>"

    elif topology_type == "THREE-WAY":
        n_cars = f"""
        <g class="anim-car-n"><rect x="445" y="20" width="20" height="34" rx="4" fill="#38bdf8" /><circle cx="448" cy="50" r="2.5" fill="#fef08a" /><circle cx="462" cy="50" r="2.5" fill="#fef08a" /></g>
        <g class="anim-car-n2"><rect x="445" y="20" width="20" height="34" rx="4" fill="#60a5fa" /><circle cx="448" cy="50" r="2.5" fill="#fef08a" /><circle cx="462" cy="50" r="2.5" fill="#fef08a" /></g>
        """ if sig_n_green else """
        <g><rect x="445" y="150" width="20" height="32" rx="4" fill="#64748b" /><circle cx="448" cy="151" r="2" fill="#ef4444" /><circle cx="462" cy="151" r="2" fill="#ef4444" /></g>
        """
        w_cars = f"""
        <g class="anim-car-w"><rect x="20" y="325" width="34" height="20" rx="4" fill="#38bdf8" /><circle cx="50" cy="328" r="2.5" fill="#fef08a" /><circle cx="50" cy="342" r="2.5" fill="#fef08a" /></g>
        <g class="anim-car-w2"><rect x="20" y="325" width="34" height="20" rx="4" fill="#60a5fa" /><circle cx="50" cy="328" r="2.5" fill="#fef08a" /><circle cx="50" cy="342" r="2.5" fill="#fef08a" /></g>
        """ if sig_w_green else """
        <g><rect x="360" y="325" width="32" height="20" rx="4" fill="#64748b" /><circle cx="361" cy="328" r="2" fill="#ef4444" /><circle cx="361" cy="342" r="2" fill="#ef4444" /></g>
        """
        e_cars = f"""
        <g class="anim-car-e"><rect x="940" y="235" width="34" height="20" rx="4" fill="#38bdf8" /><circle cx="943" cy="238" r="2.5" fill="#fef08a" /><circle cx="943" cy="252" r="2.5" fill="#fef08a" /></g>
        <g class="anim-car-e2"><rect x="940" y="235" width="34" height="20" rx="4" fill="#60a5fa" /><circle cx="943" cy="238" r="2.5" fill="#fef08a" /><circle cx="943" cy="252" r="2.5" fill="#fef08a" /></g>
        """ if sig_e_green else """
        <g><rect x="610" y="235" width="32" height="20" rx="4" fill="#64748b" /><circle cx="641" cy="238" r="2" fill="#ef4444" /><circle cx="641" cy="252" r="2" fill="#ef4444" /></g>
        """

        svg_body = f"""
        <svg viewBox="0 0 1000 580" width="100%" height="100%">
            <!-- T-Junction Asphalt -->
            <rect x="0" y="210" width="1000" height="160" fill="#1e293b" />
            <rect x="420" y="0" width="160" height="210" fill="#1e293b" />
            <line x1="0" y1="210" x2="420" y2="210" stroke="#475569" stroke-width="3" />
            <line x1="580" y1="210" x2="1000" y2="210" stroke="#475569" stroke-width="3" />
            <line x1="420" y1="0" x2="420" y2="210" stroke="#475569" stroke-width="3" />
            <line x1="580" y1="0" x2="580" y2="210" stroke="#475569" stroke-width="3" />
            <line x1="0" y1="370" x2="1000" y2="370" stroke="#475569" stroke-width="3" />
            
            <!-- Closed South Terrain -->
            <rect x="0" y="372" width="1000" height="208" fill="#091422" />
            <line x1="0" y1="372" x2="1000" y2="372" stroke="#eab308" stroke-width="4" stroke-dasharray="16,8" />
            <text x="390" y="460" fill="#334e68" font-size="14" font-weight="900" letter-spacing="2px">CLOSED CORRIDOR / NO SOUTH ROAD</text>
            
            <line x1="500" y1="0" x2="500" y2="190" stroke="#eab308" stroke-width="2" stroke-dasharray="12,10" />
            <line x1="0" y1="290" x2="400" y2="290" stroke="#eab308" stroke-width="2" stroke-dasharray="12,10" />
            <line x1="600" y1="290" x2="1000" y2="290" stroke="#eab308" stroke-width="2" stroke-dasharray="12,10" />
            
            <line x1="420" y1="190" x2="500" y2="190" stroke="#ffffff" stroke-width="4" />
            <line x1="400" y1="290" x2="400" y2="370" stroke="#ffffff" stroke-width="4" />
            <line x1="600" y1="210" x2="600" y2="290" stroke="#ffffff" stroke-width="4" />
            
            <text x="455" y="140" fill="#94a3b8" font-size="22" font-weight="bold">⬇</text>
            <text x="320" y="340" fill="#94a3b8" font-size="22" font-weight="bold">➡</text>
            <text x="670" y="260" fill="#94a3b8" font-size="22" font-weight="bold">⬅</text>
            
            <!-- Signal Lights (North, West, East) -->
            <rect x="386" y="150" width="24" height="42" rx="4" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
            <circle cx="398" cy="161" r="6" fill="{'#ef4444' if not sig_n_green else '#331010'}" />
            <circle cx="398" cy="180" r="6" fill="{'#22c55e' if sig_n_green else '#052210'}" />
            
            <rect x="375" y="382" width="42" height="24" rx="4" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
            <circle cx="387" cy="394" r="6" fill="{'#ef4444' if not sig_w_green else '#331010'}" />
            <circle cx="405" cy="394" r="6" fill="{'#22c55e' if sig_w_green else '#052210'}" />
            
            <rect x="583" y="174" width="42" height="24" rx="4" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
            <circle cx="595" cy="186" r="6" fill="{'#ef4444' if not sig_e_green else '#331010'}" />
            <circle cx="613" cy="186" r="6" fill="{'#22c55e' if sig_e_green else '#052210'}" />
            {n_cars}
            {w_cars}
            {e_cars}
        </svg>

        <div class="center-hub" style="left:440px; top:250px; width:120px; height:80px;">
            <div class="center-hub-title">T-JUNCTION</div>
            <div class="center-hub-sub">{road_title}</div>
            <div style="font-size:8px; color:#38bdf8; font-weight:800; margin-top:2px;">3 CONNECTED ARMS</div>
        </div>

        <div class="hud-card hud-nw">
            <div class="hud-title"><span>NORTH APPROACH</span>{badge_html(n)}</div>
            <div class="hud-road">{n['road']}</div>
            <div class="hud-row"><span>Vehicles: <strong>{n['volume']}</strong></span><span>Density: <strong>{n['density']:.1f}</strong></span></div>
            <div class="hud-row"><span>Queue: <strong>{n['queue']} veh</strong></span><span>Green: <strong>{n['green_time']}s</strong></span></div>
            {queue_meter_html(n['queue'])}
        </div>

        <div class="hud-card hud-ne">
            <div class="hud-title"><span>EAST APPROACH</span>{badge_html(e)}</div>
            <div class="hud-road">{e['road']}</div>
            <div class="hud-row"><span>Vehicles: <strong>{e['volume']}</strong></span><span>Density: <strong>{e['density']:.1f}</strong></span></div>
            <div class="hud-row"><span>Queue: <strong>{e['queue']} veh</strong></span><span>Green: <strong>{e['green_time']}s</strong></span></div>
            {queue_meter_html(e['queue'])}
        </div>

        <div class="hud-card hud-sw">
            <div class="hud-title"><span>WEST APPROACH</span>{badge_html(w)}</div>
            <div class="hud-road">{w['road']}</div>
            <div class="hud-row"><span>Vehicles: <strong>{w['volume']}</strong></span><span>Density: <strong>{w['density']:.1f}</strong></span></div>
            <div class="hud-row"><span>Queue: <strong>{w['queue']} veh</strong></span><span>Green: <strong>{w['green_time']}s</strong></span></div>
            {queue_meter_html(w['queue'])}
        </div>
        """
        return css_header + svg_body + "</div></body></html>"

    else:
        # FOUR-WAY
        corridor_overlays = []
        if is_reference and n.get("is_emergency"):
            corridor_overlays.append('<rect x="420" y="0" width="160" height="210" fill="rgba(34, 197, 94, 0.16)" stroke="#22c55e" stroke-width="2" stroke-dasharray="8,6" /><text x="430" y="30" fill="#22c55e" font-size="10" font-weight="900" letter-spacing="1px">AMBULANCE CORRIDOR</text>')
        if is_reference and s.get("is_emergency"):
            corridor_overlays.append('<rect x="420" y="370" width="160" height="210" fill="rgba(34, 197, 94, 0.16)" stroke="#22c55e" stroke-width="2" stroke-dasharray="8,6" /><text x="430" y="565" fill="#22c55e" font-size="10" font-weight="900" letter-spacing="1px">AMBULANCE CORRIDOR</text>')
        if is_reference and e.get("is_emergency"):
            corridor_overlays.append('<rect x="580" y="210" width="420" height="160" fill="rgba(34, 197, 94, 0.16)" stroke="#22c55e" stroke-width="2" stroke-dasharray="8,6" /><text x="760" y="235" fill="#22c55e" font-size="10" font-weight="900" letter-spacing="1px">AMBULANCE CORRIDOR</text>')
        if is_reference and w.get("is_emergency"):
            corridor_overlays.append('<rect x="0" y="210" width="420" height="160" fill="rgba(34, 197, 94, 0.16)" stroke="#22c55e" stroke-width="2" stroke-dasharray="8,6" /><text x="60" y="235" fill="#22c55e" font-size="10" font-weight="900" letter-spacing="1px">AMBULANCE CORRIDOR</text>')
        corridor_svg = "\n".join(corridor_overlays)

        emerg_vehicles = []
        if is_reference and n.get("is_emergency"):
            emerg_vehicles.append("""<g class="emerg-veh-n"><rect x="443" y="10" width="24" height="38" rx="5" fill="#ffffff" stroke="#ef4444" stroke-width="2" /><rect x="447" y="16" width="16" height="8" rx="2" fill="#0f172a" /><circle cx="455" cy="13" r="3" fill="#3b82f6" /></g>""")
        if is_reference and s.get("is_emergency"):
            emerg_vehicles.append("""<g class="emerg-veh-s"><rect x="533" y="530" width="24" height="38" rx="5" fill="#ffffff" stroke="#ef4444" stroke-width="2" /><rect x="537" y="536" width="16" height="8" rx="2" fill="#0f172a" /><circle cx="545" cy="533" r="3" fill="#3b82f6" /></g>""")
        if is_reference and e.get("is_emergency"):
            emerg_vehicles.append("""<g class="emerg-veh-e"><rect x="940" y="233" width="38" height="24" rx="5" fill="#ffffff" stroke="#ef4444" stroke-width="2" /><rect x="964" y="237" width="8" height="16" rx="2" fill="#0f172a" /><circle cx="975" cy="245" r="3" fill="#3b82f6" /></g>""")
        if is_reference and w.get("is_emergency"):
            emerg_vehicles.append("""<g class="emerg-veh-w"><rect x="20" y="323" width="38" height="24" rx="5" fill="#ffffff" stroke="#ef4444" stroke-width="2" /><rect x="26" y="327" width="8" height="16" rx="2" fill="#0f172a" /><circle cx="23" cy="335" r="3" fill="#3b82f6" /></g>""")
        emerg_vehicle = "\n".join(emerg_vehicles)

        n_cars = f"""<g class="anim-car-n"><rect x="445" y="20" width="20" height="34" rx="4" fill="#38bdf8" /><circle cx="448" cy="50" r="2.5" fill="#fef08a" /></g>""" if sig_n_green else """<g><rect x="445" y="150" width="20" height="32" rx="4" fill="#64748b" /></g>"""
        s_cars = f"""<g class="anim-car-s"><rect x="535" y="520" width="20" height="34" rx="4" fill="#38bdf8" /><circle cx="538" cy="524" r="2.5" fill="#fef08a" /></g>""" if sig_s_green else """<g><rect x="535" y="400" width="20" height="32" rx="4" fill="#64748b" /></g>"""
        w_cars = f"""<g class="anim-car-w"><rect x="20" y="325" width="34" height="20" rx="4" fill="#38bdf8" /><circle cx="50" cy="328" r="2.5" fill="#fef08a" /></g>""" if sig_w_green else """<g><rect x="360" y="325" width="32" height="20" rx="4" fill="#64748b" /></g>"""
        e_cars = f"""<g class="anim-car-e"><rect x="940" y="235" width="34" height="20" rx="4" fill="#38bdf8" /><circle cx="943" cy="238" r="2.5" fill="#fef08a" /></g>""" if sig_e_green else """<g><rect x="610" y="235" width="32" height="20" rx="4" fill="#64748b" /></g>"""

        center_status = "CORRIDOR ACTIVE" if is_reference else "4-WAY CROSSROAD"
        center_color = "#22c55e" if is_reference else "#38bdf8"

        svg_body = f"""
        <svg viewBox="0 0 1000 580" width="100%" height="100%">
            <!-- Road Asphalt -->
            <rect x="420" y="0" width="160" height="580" fill="#1e293b" />
            <rect x="0" y="210" width="1000" height="160" fill="#1e293b" />
            {corridor_svg}
            <line x1="420" y1="0" x2="420" y2="210" stroke="#475569" stroke-width="3" />
            <line x1="580" y1="0" x2="580" y2="210" stroke="#475569" stroke-width="3" />
            <line x1="420" y1="370" x2="420" y2="580" stroke="#475569" stroke-width="3" />
            <line x1="580" y1="370" x2="580" y2="580" stroke="#475569" stroke-width="3" />
            <line x1="0" y1="210" x2="420" y2="210" stroke="#475569" stroke-width="3" />
            <line x1="580" y1="210" x2="1000" y2="210" stroke="#475569" stroke-width="3" />
            <line x1="0" y1="370" x2="420" y2="370" stroke="#475569" stroke-width="3" />
            <line x1="580" y1="370" x2="1000" y2="370" stroke="#475569" stroke-width="3" />
            <line x1="500" y1="0" x2="500" y2="190" stroke="#eab308" stroke-width="2" stroke-dasharray="12,10" />
            <line x1="500" y1="390" x2="500" y2="580" stroke="#eab308" stroke-width="2" stroke-dasharray="12,10" />
            <line x1="0" y1="290" x2="400" y2="290" stroke="#eab308" stroke-width="2" stroke-dasharray="12,10" />
            <line x1="600" y1="290" x2="1000" y2="290" stroke="#eab308" stroke-width="2" stroke-dasharray="12,10" />
            <line x1="420" y1="190" x2="500" y2="190" stroke="#ffffff" stroke-width="4" />
            <line x1="500" y1="390" x2="580" y2="390" stroke="#ffffff" stroke-width="4" />
            <line x1="400" y1="290" x2="400" y2="370" stroke="#ffffff" stroke-width="4" />
            <line x1="600" y1="210" x2="600" y2="290" stroke="#ffffff" stroke-width="4" />
            <text x="455" y="140" fill="#94a3b8" font-size="22" font-weight="bold">⬇</text>
            <text x="535" y="470" fill="#94a3b8" font-size="22" font-weight="bold">⬆</text>
            <text x="320" y="340" fill="#94a3b8" font-size="22" font-weight="bold">➡</text>
            <text x="670" y="260" fill="#94a3b8" font-size="22" font-weight="bold">⬅</text>
            
            <!-- Signals -->
            <rect x="386" y="150" width="24" height="42" rx="4" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
            <circle cx="398" cy="161" r="6" fill="{'#ef4444' if not sig_n_green else '#331010'}" />
            <circle cx="398" cy="180" r="6" fill="{'#22c55e' if sig_n_green else '#052210'}" />
            
            <rect x="590" y="388" width="24" height="42" rx="4" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
            <circle cx="602" cy="399" r="6" fill="{'#ef4444' if not sig_s_green else '#331010'}" />
            <circle cx="602" cy="418" r="6" fill="{'#22c55e' if sig_s_green else '#052210'}" />
            
            <rect x="375" y="382" width="42" height="24" rx="4" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
            <circle cx="387" cy="394" r="6" fill="{'#ef4444' if not sig_w_green else '#331010'}" />
            <circle cx="405" cy="394" r="6" fill="{'#22c55e' if sig_w_green else '#052210'}" />
            
            <rect x="583" y="174" width="42" height="24" rx="4" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
            <circle cx="595" cy="186" r="6" fill="{'#ef4444' if not sig_e_green else '#331010'}" />
            <circle cx="613" cy="186" r="6" fill="{'#22c55e' if sig_e_green else '#052210'}" />
            {n_cars}
            {s_cars}
            {w_cars}
            {e_cars}
            {emerg_vehicle}
        </svg>

        <div class="center-hub" style="left:440px; top:250px; width:120px; height:80px;">
            <div class="center-hub-title">FOUR ROADS</div>
            <div class="center-hub-sub">{road_title}</div>
            <div style="font-size:8px; color:{center_color}; font-weight:800; margin-top:2px;">{center_status}</div>
        </div>

        <div class="hud-card hud-nw {'emerg-card' if is_reference and n.get('is_emergency') else ''}">
            <div class="hud-title"><span>NORTH APPROACH ({n['intersection']})</span>{badge_html(n)}</div>
            <div class="hud-road">{n['road']}</div>
            <div class="hud-row"><span>Vehicles: <strong>{n['volume']}</strong></span><span>Density: <strong>{n['density']:.1f}</strong></span></div>
            <div class="hud-row"><span>Queue: <strong>{n['queue']} veh</strong></span><span>Green: <strong>{n['green_time']}s</strong></span></div>
            {queue_meter_html(n['queue'])}
            {emerg_html(n)}
        </div>

        <div class="hud-card hud-ne {'emerg-card' if is_reference and e.get('is_emergency') else ''}">
            <div class="hud-title"><span>EAST APPROACH ({e['intersection']})</span>{badge_html(e)}</div>
            <div class="hud-road">{e['road']}</div>
            <div class="hud-row"><span>Vehicles: <strong>{e['volume']}</strong></span><span>Density: <strong>{e['density']:.1f}</strong></span></div>
            <div class="hud-row"><span>Queue: <strong>{e['queue']} veh</strong></span><span>Green: <strong>{e['green_time']}s</strong></span></div>
            {queue_meter_html(e['queue'])}
            {emerg_html(e)}
        </div>

        <div class="hud-card hud-sw {'emerg-card' if is_reference and w.get('is_emergency') else ''}">
            <div class="hud-title"><span>WEST APPROACH ({w['intersection']})</span>{badge_html(w)}</div>
            <div class="hud-road">{w['road']}</div>
            <div class="hud-row"><span>Vehicles: <strong>{w['volume']}</strong></span><span>Density: <strong>{w['density']:.1f}</strong></span></div>
            <div class="hud-row"><span>Queue: <strong>{w['queue']} veh</strong></span><span>Green: <strong>{w['green_time']}s</strong></span></div>
            {queue_meter_html(w['queue'])}
            {emerg_html(w)}
        </div>

        <div class="hud-card hud-se {'emerg-card' if is_reference and s.get('is_emergency') else ''}">
            <div class="hud-title"><span>SOUTH APPROACH ({s['intersection']})</span>{badge_html(s)}</div>
            <div class="hud-road">{s['road']}</div>
            <div class="hud-row"><span>Vehicles: <strong>{s['volume']}</strong></span><span>Density: <strong>{s['density']:.1f}</strong></span></div>
            <div class="hud-row"><span>Queue: <strong>{s['queue']} veh</strong></span><span>Green: <strong>{s['green_time']}s</strong></span></div>
            {queue_meter_html(s['queue'])}
            {emerg_html(s)}
        </div>
        """
        return css_header + svg_body + "</div></body></html>"


def render_dynamic_traffic_control(
    data: pd.DataFrame,
    source_data: pd.DataFrame | None,
    signal_data: pd.DataFrame | None,
    route: list[str] | None = None,
    graph: nx.Graph | None = None,
    network_label: str = "Demo network",
    is_animated: bool = True,
    selected_location: str = "Dharmapuri (Project Reference)",
    custom_coords: list[float] | None = None,
) -> None:
    """Render dynamic road-topology traffic visualization and vehicle animation."""
    topology_info = detect_road_topology(selected_location, custom_coords)

    # Dynamic Title
    st.markdown(f"<div class='section-label'>{topology_info['title']}</div>", unsafe_allow_html=True)
    
    # Topology and Data Safety Badges
    d_col1, d_col2 = st.columns([1.2, 1.8])
    with d_col1:
        st.markdown("<div class='map-disclaimer'>ROAD TOPOLOGY — OPENSTREETMAP REFERENCE</div>", unsafe_allow_html=True)
    with d_col2:
        st.markdown("<div class='map-disclaimer' style='background:#1e293b; color:#94a3b8; border-color:#334e68;'>MAP REFERENCE — NOT LIVE TRAFFIC DATA</div>", unsafe_allow_html=True)

    if topology_info.get("message"):
        st.warning(f"⚠️ {topology_info['message']}. Safely falling back to default four-way simulation.")

    # Start / Pause Animation controls
    anim_c1, anim_c2, anim_c3 = st.columns([1, 1, 3])
    with anim_c1:
        if st.button("▶ Start Traffic", use_container_width=True, key="btn_start_traffic"):
            st.session_state.traffic_animated = True
            st.rerun()
    with anim_c2:
        if st.button("⏸ Pause Traffic", use_container_width=True, key="btn_pause_traffic"):
            st.session_state.traffic_animated = False
            st.rerun()
    with anim_c3:
        status_text = "🟢 TRAFFIC ANIMATION ACTIVE" if is_animated else "⏸ TRAFFIC ANIMATION PAUSED"
        status_color = "#22c55e" if is_animated else "#f59e0b"
        st.markdown(
            f"<div style='padding-top:0.45rem; font-weight:800; color:{status_color}; font-size:0.86rem;'>"
            f"{status_text} <span style='font-weight:400; color:#94a3b8; font-size:0.76rem;'>· Presentation-Only · Backend Preserved</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    route = route or []
    is_reference = topology_info.get("is_reference", False)
    route_roads = set()
    if is_reference and route:
        route_roads = {f"{first} - {second}" for first, second in zip(route, route[1:])}
        route_roads |= {f"{second} - {first}" for first, second in zip(route, route[1:])}

    measurements = source_data if source_data is not None else data.rename(
        columns={"intersection_id": "Road", "queue_length": "Queue Length"}
    ).copy()
    if "Road" not in measurements.columns:
        measurements["Road"] = measurements["phase_id"].astype(str)
    if "Queue Length" not in measurements.columns:
        measurements["Queue Length"] = measurements["queue_length"]
    if "Vehicle Count" not in measurements.columns:
        measurements["Vehicle Count"] = measurements["Queue Length"] + 20
    if "Traffic Density" not in measurements.columns:
        measurements["Traffic Density"] = measurements["Queue Length"]

    road_rows = measurements.head(4).reset_index(drop=True)
    directions = ["NORTH", "EAST", "SOUTH", "WEST"]
    approaches = {}
    custom_names = topology_info.get("road_names", {})

    for idx, d in enumerate(directions):
        if idx < len(road_rows):
            r = road_rows.iloc[idx]
            raw_road_name = str(r["Road"])
            queue = int(r["Queue Length"])
            vol = int(r.get("Vehicle Count", 0))
            dens = float(r.get("Traffic Density", 0.0))
        else:
            raw_road_name = f"Approach {d}"
            queue, vol, dens = 0, 0, 0.0

        road_display_name = custom_names.get(d, raw_road_name)

        sig_status = "RED"
        gt = 0
        if signal_data is not None:
            sub = signal_data[signal_data["Road"] == raw_road_name]
            if not sub.empty:
                top = sub.sort_values("Green Time", ascending=False).iloc[0]
                sig_status = str(top["Signal Status"])
                gt = int(top["Green Time"])
        elif data is not None and not data.empty:
            sub = data[data["phase_id"].astype(str).str.contains(raw_road_name)]
            if not sub.empty:
                gt = int(sub.iloc[0]["green_time_seconds"])
                sig_status = "GREEN" if gt > 0 else "RED"

        is_emerg = is_reference and (raw_road_name in route_roads)
        node_id = f"J{idx+1}" if idx < 4 else "J1"

        approaches[d] = {
            "road": road_display_name,
            "raw_road": raw_road_name,
            "queue": queue,
            "volume": vol,
            "density": dens,
            "status": sig_status,
            "green_time": gt,
            "is_emergency": is_emerg,
            "intersection": node_id,
        }

    html_code = _build_dynamic_traffic_control_html(
        approaches, network_label, is_animated, route, topology_info
    )
    components.html(html_code, height=600, scrolling=False)


# Backward compatibility alias
render_four_way_traffic_control = render_dynamic_traffic_control


def render_traffic_cctv(selected_loc_key: str = DEFAULT_LOCATION_KEY) -> None:
    loc_info = TAMIL_NADU_LOCATIONS.get(selected_loc_key, TAMIL_NADU_LOCATIONS[DEFAULT_LOCATION_KEY])
    with st.container(border=True):
        st.markdown(f"<div class='card-kicker'>CAMERA SURVEILLANCE FEED · {loc_info['name'].upper()}</div>", unsafe_allow_html=True)
        cctv_col1, cctv_col2 = st.columns([1.7, 1.1], gap="medium")
        with cctv_col1:
            st.markdown(
                f"""
                <div style="background:#0c1829; border: 2px dashed #334e68; border-radius: 12px; padding: 2.5rem 1.5rem; text-align: center; color: #94a3b8;">
                    <div style="font-size: 2.6rem; margin-bottom: 0.6rem;">📹</div>
                    <div style="font-size: 1.15rem; font-weight: 800; color: #f8fafc; margin-bottom: 0.5rem;">
                        No verified CCTV feed available for this location.
                    </div>
                    <div style="font-size: 0.88rem; color: #cbd5e1; max-width: 480px; margin: 0 auto 1.2rem; line-height: 1.4;">
                        Verified public/authorized CCTV source required for live viewing.
                    </div>
                    <div style="display: inline-block; background: rgba(59, 130, 246, 0.12); border: 1px solid #3b82f6; border-radius: 999px; padding: 0.35rem 0.9rem; font-size: 0.74rem; color: #60a5fa; font-weight: 700; letter-spacing: 0.05em;">
                        STANDBY · READY FOR AUTHORIZED MUNICIPAL API INTEGRATION
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cctv_col2:
            st.markdown("<div style='font-size:0.88rem; font-weight:800; color:#f8fafc; margin-bottom:0.5rem;'>Surveillance Status & Policy</div>", unsafe_allow_html=True)
            st.markdown(
                f"""
                - **Monitoring Location:** `{loc_info['name']}`
                - **Reference Site:** {loc_info['junction']}
                - **Live Video Status:** <span style='color:#f87171; font-weight:bold;'>Unavailable (Unverified)</span>
                - **Privacy & Compliance:** Strictly adheres to real-world security standards. No unverified, fabricated, or unauthorized private streams are accessed.
                - **Integration Interface:** Ready to bind authenticated public video endpoints via RTSP / WebRTC when official municipal traffic credentials are provided.
                """,
                unsafe_allow_html=True,
            )



def draw_objective_comparison(comparison: dict) -> None:
    values = [
        comparison["classical"]["objective_value"],
        comparison["quantum"]["objective_value"],
    ]
    figure, axis = plt.subplots(figsize=(7, 3.4))
    figure.patch.set_facecolor("#14263d")
    axis.set_facecolor("#14263d")
    bars = axis.bar(["Classical", "Quantum"], values, color=["#20d9ff", "#9b6cff"])
    axis.set_ylabel("Traffic objective", color="#b8c7d9")
    axis.set_title("Objective value", color="#f8fafc", loc="left", pad=14)
    axis.tick_params(colors="#b8c7d9")
    axis.spines[:].set_visible(False)
    axis.grid(axis="y", color="#31506b", alpha=0.7)
    axis.set_axisbelow(True)
    axis.bar_label(bars, fmt="%.2f", padding=3)
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True, width="stretch")


def draw_measurement_counts(
    counts: dict[str, int], selected_bitstring: str | None = None
) -> None:
    measurement_data = (
        pd.DataFrame(list(counts.items()), columns=["Bitstring", "Count"])
        .sort_values("Count", ascending=False)
        .head(12)
    )
    figure, axis = plt.subplots(figsize=(9, 4.0))
    figure.patch.set_facecolor("#14263d")
    axis.set_facecolor("#14263d")
    selected_measurement = (
        selected_bitstring[::-1]
        if selected_bitstring is not None
        else max(counts, key=counts.get)
    )
    selected = measurement_data["Bitstring"].eq(selected_measurement)
    colors = ["#22c55e" if value else "#3b82f6" for value in selected]
    axis.bar(measurement_data["Bitstring"], measurement_data["Count"], color=colors)
    axis.set_xlabel("Measured bitstring", color="#b8c7d9")
    axis.set_ylabel("Shots", color="#b8c7d9")
    axis.set_title("Measured assignments", color="#f8fafc", loc="left", pad=14)
    axis.tick_params(axis="x", rotation=45, colors="#b8c7d9")
    axis.tick_params(axis="y", colors="#b8c7d9")
    axis.spines[:].set_visible(False)
    axis.grid(axis="y", color="#31506b", alpha=0.7)
    axis.set_axisbelow(True)
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True, width="stretch")


def signal_status_rows(data: pd.DataFrame, result: dict | None) -> pd.DataFrame:
    rows = selected_status(result)
    if rows.empty:
        return rows
    rows["Status"] = rows["Queue"].astype(float).map(
        lambda queue: "ACTIVE" if queue <= 10 else "WARNING" if queue <= 35 else "HIGH CONGESTION"
    )
    return rows[["Intersection", "Status", "Green Time", "Queue"]]


def render_signal_status(data: pd.DataFrame, result: dict | None) -> None:
    rows = signal_status_rows(data, result)
    if rows.empty:
        st.markdown(
            "<div class='empty-state'><span class='empty-icon'>◌</span><strong>Signal telemetry is ready</strong><span>Run Optimization to generate live intersection decisions.</span></div>",
            unsafe_allow_html=True,
        )
        return
    status_classes = {"ACTIVE": "active", "WARNING": "warning", "HIGH CONGESTION": "danger"}
    html_rows = "".join(
        f"<tr><td><strong>{row['Intersection']}</strong></td><td><span class='status-badge {status_classes[row['Status']]}'>{row['Status']}</span></td><td>{float(row['Green Time']):.0f} sec</td><td>{float(row['Queue']):.0f}</td></tr>"
        for _, row in rows.iterrows()
    )
    st.markdown(
        f"<table class='signal-table'><thead><tr><th>Intersection</th><th>Status</th><th>Green time</th><th>Queue</th></tr></thead><tbody>{html_rows}</tbody></table>",
        unsafe_allow_html=True,
    )


def render_result_card(title: str, result: dict | None, quantum: bool = False) -> None:
    st.markdown(f"<div class='card-kicker'>{'⚛️' if quantum else '◈'} {title}</div>", unsafe_allow_html=True)
    if not result:
        st.markdown(
            "<div class='empty-state'><span class='empty-icon'>✦</span><strong>Run Optimization to generate results</strong><span>Classical selection and QAOA measurement details will appear here.</span></div>",
            unsafe_allow_html=True,
        )
        return
    if quantum:
        st.metric("Backend", result.get("backend", "—"))
        st.metric("Objective value", f"{result['objective_value']:.2f}")
        st.metric("Bitstring", result["bitstring"])
        if result.get("gamma") is not None and result.get("beta") is not None:
            st.caption(f"QAOA parameters  γ {result['gamma']:.3f}  ·  β {result['beta']:.3f}")
        else:
            st.warning(
                "Qiskit Aer is unavailable in this environment, so this is the "
                "deterministic classical fallback result. QAOA parameters and "
                "measurement counts are not available."
            )
    else:
        st.metric("Method", result["method"])
        st.metric("Objective value", f"{result['objective_value']:.2f}")
        st.metric("Total queue", f"{result['total_queue']:.0f}")
        st.metric("Average waiting time", f"{result['average_waiting_time']:.2f} sec")
        st.metric("Bitstring", result["bitstring"])
    phase_names = ", ".join(str(row["phase_id"]) for row in result["selected_phases"])
    st.caption(f"Selected phases: {phase_names}")


st.markdown(
    """
    <div class="hero">
        <div class="hero-main">
            <div class="hero-mark">🚦</div>
            <div class="hero-copy">
                <div class="eyebrow">Urban Mobility Intelligence · Control Center</div>
                <h1>Smart Traffic Control</h1>
                <p>Classical + Quantum Optimization for Intelligent Traffic Management</p>
            </div>
        </div>
        <div class="hero-side">
            <div class="online-badge"><span class="online-dot"></span> SYSTEM ONLINE</div>
            <div class="hero-meta">QAOA · QUBO · NetworkX</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root { color-scheme: dark; }
    html, body, .stApp, button, input, textarea, select {
        font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    .stApp {
        background-color: #060b14;
        background-image:
            radial-gradient(1100px 480px at 88% -8%, rgba(56, 189, 248, .12), transparent 62%),
            radial-gradient(900px 500px at -8% 12%, rgba(139, 92, 246, .12), transparent 58%),
            radial-gradient(1000px 620px at 50% 112%, rgba(16, 185, 129, .08), transparent 62%);
        background-attachment: fixed;
        color: #dbe7f5;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"] { display: none !important; }
    [data-testid="stMainBlockContainer"], .block-container {
        max-width: 1560px;
        padding: 1.3rem 2.4rem 2.6rem;
    }
    [data-testid="stMain"] p, [data-testid="stMain"] li { color: #cbd9ea; }
    [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 { color: #f2f8ff; }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #8199b4 !important; }
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: #071020; }
    ::-webkit-scrollbar-thumb { background: rgba(87, 124, 164, .4); border-radius: 999px; border: 2px solid #071020; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(34, 211, 238, .5); }

    /* Hero header */
    .hero {
        position: relative; overflow: hidden;
        display: flex; justify-content: space-between; align-items: center; gap: 1.5rem;
        padding: 1.55rem 1.9rem; margin: 0 0 1rem 3.9rem;
        border-radius: 24px; border: 1px solid rgba(94, 130, 170, .28);
        background:
            radial-gradient(560px 220px at 92% -20%, rgba(139, 92, 246, .3), transparent 62%),
            radial-gradient(520px 240px at 2% 130%, rgba(34, 211, 238, .22), transparent 62%),
            linear-gradient(120deg, #0d1a2e 0%, #091425 55%, #0b1a2d 100%);
        box-shadow: 0 24px 55px rgba(1, 6, 16, .5), inset 0 1px 0 rgba(255, 255, 255, .06);
    }
    .hero::after {
        content: ''; position: absolute; inset: 0; pointer-events: none;
        background-image:
            linear-gradient(rgba(148, 163, 184, .06) 1px, transparent 1px),
            linear-gradient(90deg, rgba(148, 163, 184, .06) 1px, transparent 1px);
        background-size: 30px 30px;
        -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 45%, #000 100%);
        mask-image: linear-gradient(90deg, transparent 0%, #000 45%, #000 100%);
    }
    .hero-main { position: relative; z-index: 2; display: flex; align-items: center; gap: 1.15rem; min-width: 0; }
    .hero-mark {
        flex: 0 0 auto; width: 62px; height: 62px; display: grid; place-items: center;
        font-size: 1.9rem; border-radius: 18px;
        background: linear-gradient(145deg, rgba(34, 211, 238, .18), rgba(15, 28, 46, .85));
        border: 1px solid rgba(34, 211, 238, .35);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .08), 0 10px 24px rgba(0, 0, 0, .35);
    }
    .hero h1 {
        font-family: 'Space Grotesk', 'Inter', 'Segoe UI', sans-serif;
        margin: .3rem 0 .35rem; color: #f3f8ff;
        font-size: clamp(1.55rem, 2.6vw, 2.45rem); font-weight: 700;
        letter-spacing: -.01em; line-height: 1.05;
    }
    .hero p { margin: 0; color: #93a8c1; font-size: .98rem; }
    .hero-side { position: relative; z-index: 2; display: flex; flex-direction: column; align-items: flex-end; gap: .55rem; }
    .eyebrow, .card-kicker { color: #22d3ee; font-size: .7rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
    .online-badge {
        display: inline-flex; align-items: center; gap: .5rem; color: #86efac;
        border: 1px solid rgba(34, 197, 94, .45); background: rgba(34, 197, 94, .1);
        border-radius: 999px; padding: .45rem .85rem; font-size: .7rem; font-weight: 800;
        letter-spacing: .1em; white-space: nowrap; box-shadow: 0 0 20px rgba(34, 197, 94, .12);
    }
    .online-dot { width: 8px; height: 8px; border-radius: 50%; background: #22c55e; animation: pulseDot 1.8s ease-in-out infinite; }
    @keyframes pulseDot {
        0%, 100% { box-shadow: 0 0 0 3px rgba(34, 197, 94, .2); }
        50% { box-shadow: 0 0 0 7px rgba(34, 197, 94, .04); }
    }
    .hero-meta { color: #6f87a3; font-size: .7rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; }

    /* Section headers and cards */
    .section-label {
        display: flex; align-items: center; gap: .55rem;
        color: #e8f1fb; font-size: .84rem; font-weight: 800; letter-spacing: .15em;
        text-transform: uppercase; margin: 1.5rem 0 .65rem; padding-left: .7rem;
        border-left: 3px solid #22d3ee; line-height: 1.2;
    }
    .card-kicker { margin-bottom: .85rem; color: #22d3ee; }
    [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {
        background: linear-gradient(180deg, rgba(17, 30, 50, .78), rgba(9, 18, 32, .86));
        border: 1px solid rgba(87, 124, 164, .26) !important;
        border-radius: 18px !important;
        padding: 1.1rem 1.2rem !important;
        box-shadow: 0 16px 38px rgba(1, 6, 16, .35), inset 0 1px 0 rgba(255, 255, 255, .035);
        backdrop-filter: blur(10px);
        transition: border-color .18s ease, box-shadow .18s ease;
    }
    [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]:hover {
        border-color: rgba(34, 211, 238, .38) !important;
        box-shadow: 0 18px 42px rgba(1, 6, 16, .45), 0 0 0 1px rgba(34, 211, 238, .06);
    }
    [data-testid="stLayoutWrapper"] { border: 0 !important; padding: 0 !important; }

    /* Metrics */
    [data-testid="stMetric"] {
        background: linear-gradient(160deg, rgba(20, 36, 60, .85), rgba(10, 20, 36, .9));
        border: 1px solid rgba(87, 124, 164, .24);
        border-top: 2px solid #22d3ee;
        border-radius: 16px;
        padding: .8rem .95rem .85rem;
        box-shadow: 0 10px 24px rgba(1, 6, 16, .3), inset 0 1px 0 rgba(255, 255, 255, .04);
    }
    [data-testid="stHorizontalBlock"] [data-testid="stMetric"]:nth-child(2) { border-top-color: #f59e0b; }
    [data-testid="stHorizontalBlock"] [data-testid="stMetric"]:nth-child(3) { border-top-color: #34d399; }
    [data-testid="stHorizontalBlock"] [data-testid="stMetric"]:nth-child(4) { border-top-color: #a78bfa; }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p { color: #92a8c2 !important; font-size: .78rem; font-weight: 600; letter-spacing: .02em; }
    [data-testid="stMetricValue"] {
        color: #f5f9ff !important; font-size: 1.5rem; font-weight: 700;
        font-family: 'Space Grotesk', 'Inter', sans-serif;
    }
    [data-testid="stMetricDelta"] { font-weight: 700; }

    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 12px !important; font-weight: 700 !important; letter-spacing: .01em;
        border: 1px solid rgba(87, 124, 164, .35) !important;
        background: rgba(15, 29, 50, .85) !important; color: #dbe9f8 !important;
        transition: transform .12s ease, border-color .15s ease, box-shadow .15s ease, background .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: rgba(34, 211, 238, .65) !important;
        box-shadow: 0 0 0 3px rgba(34, 211, 238, .1);
        transform: translateY(-1px);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #22d3ee 0%, #3b82f6 55%, #8b5cf6 100%) !important;
        color: #05101f !important; border: 0 !important; font-weight: 800 !important;
        box-shadow: 0 8px 22px rgba(59, 130, 246, .32);
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 10px 28px rgba(59, 130, 246, .45);
        transform: translateY(-1px); filter: brightness(1.06);
    }

    /* Inputs and uploaders */
    [data-baseweb="select"] > div, [data-testid="stNumberInputContainer"] {
        background: rgba(10, 20, 36, .85) !important;
        border-color: rgba(87, 124, 164, .3) !important;
        color: #e6f0fb !important;
        border-radius: 12px !important;
    }
    [data-baseweb="select"] > div:hover { border-color: rgba(34, 211, 238, .5) !important; }
    [data-baseweb="popover"] ul, [data-baseweb="menu"] { background: #0d1a2d !important; }
    [data-testid="stNumberInput"] button { background: rgba(15, 29, 50, .9); color: #cfe3f8; border-color: rgba(87, 124, 164, .25); }
    [data-testid="stFileUploader"] { background: rgba(10, 20, 36, .55); border: 1px dashed rgba(34, 211, 238, .35); border-radius: 14px; padding: .3rem; }
    [data-testid="stFileUploaderDropzone"] { background: transparent; }
    [data-testid="stFileUploaderDropzone"] button {
        background: rgba(34, 211, 238, .12) !important; color: #b9f2ff !important;
        border: 1px solid rgba(34, 211, 238, .35) !important; border-radius: 10px !important;
    }
    [data-testid="stAlertContainer"] { border-radius: 14px !important; border: 1px solid rgba(87, 124, 164, .25); }
    [data-testid="stDataFrame"] { border: 1px solid rgba(87, 124, 164, .3); border-radius: 12px; overflow: hidden; }
    [data-testid="stTabs"] { display: none; }

    /* Floating sidebar toggle icon */
    [data-testid="stExpandSidebarButton"] {
        position: fixed !important; top: 14px; left: 14px; z-index: 1000000;
        width: 48px !important; height: 48px !important; min-height: 48px !important;
        padding: 0 !important; border-radius: 15px !important;
        display: flex !important; align-items: center; justify-content: center;
        font-size: 0 !important; color: transparent !important;
        background: linear-gradient(145deg, rgba(20, 37, 62, .96), rgba(8, 16, 30, .96)) !important;
        border: 1px solid rgba(34, 211, 238, .45) !important;
        box-shadow: 0 12px 28px rgba(0, 0, 0, .5), 0 0 22px rgba(34, 211, 238, .16) !important;
        transition: transform .15s ease, border-color .15s ease, box-shadow .15s ease;
    }
    [data-testid="stExpandSidebarButton"]:hover {
        transform: translateY(-1px) scale(1.05);
        border-color: rgba(34, 211, 238, .9) !important;
        box-shadow: 0 14px 32px rgba(0, 0, 0, .55), 0 0 28px rgba(34, 211, 238, .35) !important;
    }
    [data-testid="stExpandSidebarButton"] * { font-size: 0 !important; }
    [data-testid="stExpandSidebarButton"]::before {
        content: "⚙"; font-size: 1.45rem; line-height: 1;
        color: #67e8f9; font-family: 'Segoe UI Symbol', 'Inter', sans-serif;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a1526 0%, #070f1c 100%);
        border-right: 1px solid rgba(87, 124, 164, .25);
    }
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 1rem 1.1rem 1.6rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color: #d5e3f3; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #8ea6c0 !important; }
    [data-testid="stSidebarCollapseButton"] button { color: #9fb6cf !important; }
    .side-head {
        display: flex; align-items: center; gap: .75rem;
        padding: .8rem .85rem; margin-bottom: .95rem;
        border-radius: 16px; border: 1px solid rgba(87, 124, 164, .3);
        background: linear-gradient(135deg, rgba(34, 211, 238, .13), rgba(15, 28, 46, .72));
    }
    .side-head-icon {
        width: 40px; height: 40px; display: grid; place-items: center; border-radius: 12px;
        font-size: 1.2rem; background: rgba(34, 211, 238, .14); border: 1px solid rgba(34, 211, 238, .32);
    }
    .side-head-title { color: #f2f8ff; font-weight: 800; font-size: 1.02rem; line-height: 1.2; }
    .side-head-sub { color: #8199b4; font-size: .7rem; margin-top: .12rem; }
    .side-section {
        margin: 1.15rem 0 .5rem; color: #7dd3fc; font-size: .72rem; font-weight: 800;
        letter-spacing: .15em; text-transform: uppercase;
    }
    [data-testid="stSidebar"] label p, [data-testid="stSidebar"] label { color: #b7cbe2 !important; }
    [data-testid="stSidebar"] input, [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: rgba(10, 20, 36, .9) !important; color: #e8f2fd !important;
        border-color: rgba(87, 124, 164, .32) !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] { background: rgba(10, 20, 36, .6); }
    [data-testid="stSidebar"] .stButton > button {
        border-color: rgba(87, 124, 164, .4) !important; color: #e2eefb !important;
        background: rgba(16, 31, 54, .9) !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover { border-color: rgba(34, 211, 238, .65) !important; background: rgba(22, 42, 72, .95) !important; }

    /* Content widgets */
    .route-panel {
        border: 1px solid rgba(239, 68, 68, .55); border-left: 4px solid #ef4444;
        border-radius: 14px; padding: .8rem 1rem;
        background: linear-gradient(135deg, rgba(239, 68, 68, .14), rgba(12, 24, 42, .8));
        box-shadow: 0 0 26px rgba(239, 68, 68, .1);
    }
    .route-path { color: #f8fafc; font-size: clamp(1.2rem, 2vw, 1.8rem); font-weight: 800; letter-spacing: .06em; }
    .footer { margin-top: 1.5rem; padding-top: 1rem; border-top: 1px solid rgba(87, 124, 164, .22); color: #7e95b0; text-align: center; font-size: .78rem; }
    .tech {
        display: inline-block; color: #cfe6ff; border: 1px solid rgba(87, 124, 164, .35);
        background: rgba(20, 36, 60, .75); border-radius: 999px; padding: .24rem .6rem;
        margin: .18rem; font-size: .72rem; font-weight: 600;
    }
    .empty-state { display: grid; gap: .18rem; padding: .9rem .2rem; color: #a9bdd4; }
    .empty-state strong { color: #f1f7fe; font-size: .95rem; }
    .empty-state span:last-child { color: #8ea6c0; font-size: .78rem; }
    .empty-icon { color: #22d3ee; font-size: 1.45rem; line-height: 1; }
    .signal-table {
        width: 100%; border-collapse: collapse; color: #e6f0fb;
        background: rgba(10, 20, 36, .75); border: 1px solid rgba(87, 124, 164, .25);
        border-radius: 12px; overflow: hidden; font-size: .83rem;
    }
    .signal-table th { color: #a5e8ff; background: rgba(34, 211, 238, .08); text-align: left; padding: .6rem .55rem; font-weight: 800; }
    .signal-table td { border-top: 1px solid rgba(87, 124, 164, .2); padding: .6rem .55rem; color: #e6f0fb; }
    .status-badge { display: inline-block; padding: .2rem .5rem; border-radius: 999px; font-size: .68rem; font-weight: 800; letter-spacing: .03em; }
    .status-badge.active { color: #b7ffd1; background: rgba(34, 197, 94, .16); border: 1px solid rgba(34, 197, 94, .55); }
    .status-badge.warning { color: #ffe4a3; background: rgba(245, 158, 11, .16); border: 1px solid rgba(245, 158, 11, .55); }
    .status-badge.danger { color: #ffc0c0; background: rgba(239, 68, 68, .16); border: 1px solid rgba(239, 68, 68, .55); }
    .map-disclaimer {
        display: inline-flex; align-items: center; gap: .4rem; color: #a7f3d0;
        background: rgba(16, 185, 129, .1); border: 1px solid rgba(52, 211, 153, .35);
        border-radius: 999px; padding: .3rem .7rem; font-size: .68rem; font-weight: 800;
        letter-spacing: .08em; margin-bottom: .4rem;
    }

    @media (max-width: 900px) {
        [data-testid="stMainBlockContainer"], .block-container { padding: 1rem 1rem 2rem; }
        .hero { flex-direction: column; align-items: flex-start; margin-left: 3.6rem; }
        .hero-side { align-items: flex-start; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "traffic_data" not in st.session_state:
    try:
        st.session_state.traffic_data = adapt_team1_data()
        st.session_state.data_source = "team1"
    except Exception as error:
        st.session_state.traffic_data = demo_data()
        st.session_state.data_source = "demo"
        st.warning(f"Team 1 data is unavailable; using demo data: {format_error(error)}")
if "data_source" not in st.session_state:
    st.session_state.data_source = "demo"
if "classical_result" not in st.session_state:
    st.session_state.classical_result = None
if "quantum_result" not in st.session_state:
    st.session_state.quantum_result = None
if "comparison" not in st.session_state:
    st.session_state.comparison = None
if "user_manual_route" not in st.session_state:
    st.session_state.user_manual_route = False

if "sos_active" not in st.session_state:
    st.session_state.sos_active = False
if "sos_location" not in st.session_state:
    st.session_state.sos_location = "J2"
if "sos_time" not in st.session_state:
    st.session_state.sos_time = None
if "sos_incident" not in st.session_state:
    st.session_state.sos_incident = "Vehicle Accident Detected"

# Safe initialization: detect and clear any stale J2 -> J3 defaults
if not st.session_state.user_manual_route and not st.session_state.get("sos_active"):
    if st.session_state.get("emergency_start") in (None, "J2") and st.session_state.get("emergency_dest") in (None, "J3"):
        st.session_state.emergency_start = "J1"
        st.session_state.emergency_dest = "J4"

if "emergency_start" not in st.session_state:
    st.session_state.emergency_start = "J1"
if "emergency_dest" not in st.session_state:
    st.session_state.emergency_dest = "J4"
if "traffic_animated" not in st.session_state:
    st.session_state.traffic_animated = True
if "selected_map_location" not in st.session_state:
    st.session_state.selected_map_location = "Dharmapuri (Project Reference)"


with st.sidebar:
    st.markdown(
        """
        <div class="side-head">
            <div class="side-head-icon">⚙️</div>
            <div>
                <div class="side-head-title">Control Panel</div>
                <div class="side-head-sub">Data · Simulation · Emergency SOS</div>
            </div>
        </div>
        <div class="side-section">📂 Traffic Data Input</div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Team 1 generated data is loaded by default. CSV accepts the Team 2 schema.")
    col_ds1, col_ds2 = st.columns(2)
    with col_ds1:
        if st.button("Team 1 Data", use_container_width=True):
            try:
                st.session_state.traffic_data = adapt_team1_data()
                st.session_state.data_source = "team1"
                st.session_state.emergency_start = "J1"
                st.session_state.emergency_dest = "J4"
                st.session_state.user_manual_route = False
                st.session_state.sos_active = False
                st.session_state.classical_result = None
                st.session_state.quantum_result = None
                st.session_state.comparison = None
                st.rerun()
            except Exception as error:
                st.error(f"Could not load Team 1 data: {format_error(error)}")
    with col_ds2:
        if st.button("Demo Data", use_container_width=True):
            st.session_state.traffic_data = demo_data()
            st.session_state.data_source = "demo"
            st.session_state.emergency_start = "A"
            st.session_state.emergency_dest = "B"
            st.session_state.user_manual_route = False
            st.session_state.sos_active = False
            st.session_state.classical_result = None
            st.session_state.quantum_result = None
            st.session_state.comparison = None
            st.rerun()

    uploaded_file = st.file_uploader("Upload a traffic CSV", type=["csv"])
    if uploaded_file is not None:
        file_identifier = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get("current_file_id") != file_identifier:
            try:
                uploaded_data = pd.read_csv(uploaded_file)
                validate_input(uploaded_data)
                st.session_state.traffic_data = uploaded_data
                st.session_state.data_source = "upload"
                st.session_state.current_file_id = file_identifier
                st.session_state.classical_result = None
                st.session_state.quantum_result = None
                st.session_state.comparison = None
                intersections_list = uploaded_data["intersection_id"].drop_duplicates().astype(str).tolist()
                if intersections_list:
                    st.session_state.emergency_start = intersections_list[0]
                    st.session_state.emergency_dest = intersections_list[-1]
                    st.session_state.user_manual_route = False
                    st.session_state.sel_start = intersections_list[0]
                    st.session_state.sel_dest = intersections_list[-1]
                st.rerun()
            except Exception as error:
                st.error(f"Could not load CSV: {format_error(error)}")
    else:
        if "current_file_id" in st.session_state:
            del st.session_state["current_file_id"]

    # VIDEO TESTING: this prototype compares consecutive frames and can later
    # be replaced by a YOLO or custom accident model without changing the UI.
    st.markdown("<div class='side-section'>🎥 Accident Video Test</div>", unsafe_allow_html=True)
    uploaded_video = st.file_uploader(
        "Upload an accident video",
        type=["mp4", "avi", "mov", "mkv"],
        key="accident_video_uploader",
    )
    if uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()
        st.video(video_bytes)
    run_video_test = st.button(
        "▶ Run Video Test",
        type="primary",
        use_container_width=True,
        disabled=uploaded_video is None,
        key="run_video_test",
    )
    if run_video_test and uploaded_video is not None:
        progress = st.progress(0, text="Analyzing video frames...")
        started_at = time.perf_counter()
        try:
            suffix = os.path.splitext(uploaded_video.name)[1].lower() or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary_video:
                temporary_video.write(video_bytes)
                temporary_video_path = temporary_video.name
            try:
                result = analyze_video_file(
                    temporary_video_path,
                    progress_callback=lambda value: progress.progress(
                        int(value * 100), text="Analyzing video frames..."
                    ),
                )
            finally:
                try:
                    os.unlink(temporary_video_path)
                except OSError:
                    pass
            progress.progress(100, text="Video analysis complete")
            result["processing_seconds"] = time.perf_counter() - started_at
            st.session_state.video_test_result = result
            if result["accident_detected"]:
                trigger_sos_workflow("J2", source="Video")
                st.session_state.video_alert_triggered = True
            else:
                st.session_state.video_alert_triggered = False
        except Exception as error:
            progress.empty()
            st.session_state.video_test_result = None
            st.session_state.video_alert_triggered = False
            st.error(f"Video could not be processed: {format_error(error)}")

    video_result = st.session_state.get("video_test_result")
    if video_result:
        result_title = (
            "🚨 ACCIDENT DETECTED"
            if video_result["accident_detected"]
            else "✅ NO ACCIDENT DETECTED"
        )
        result_color = "#ef4444" if video_result["accident_detected"] else "#22c55e"
        st.markdown(
            f"<div style='border:2px solid {result_color}; border-radius:8px; padding:0.7rem; margin-top:0.5rem; color:{result_color}; font-weight:800;'>{result_title}</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"Score: {video_result['confidence']:.2f} · Frames: {video_result['frames_processed']:,} · "
            f"Duration: {video_result['duration_seconds']:.2f}s · Processing: {video_result['processing_seconds']:.2f}s"
        )
        st.caption("Video → Frame Analysis → Accident Detection → Emergency Alert")
        if st.session_state.get("video_alert_triggered"):
            st.success("🚨 Emergency alert triggered")

    st.markdown("<div class='side-section'>Simulation Controls</div>", unsafe_allow_html=True)
    shots = st.number_input("Quantum shots", min_value=32, max_value=8192, value=1024, step=32)
    parameter_steps = st.number_input("QAOA parameter steps", min_value=1, max_value=12, value=3)
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)
    run_optimization = st.button("Run Optimization", type="primary", use_container_width=True)

traffic_data = st.session_state.traffic_data
is_team1_data = st.session_state.data_source == "team1"
network_graph = TEAM1_GRAPH if is_team1_data else None
network_label = (
    "Team 1 network"
    if is_team1_data
    else "Demo network"
    if st.session_state.data_source == "demo"
    else "Uploaded data: no network graph"
)
try:
    validate_input(traffic_data)
except Exception as error:
    st.error(f"Traffic data is not ready: {format_error(error)}")
    st.stop()

if run_optimization:
    try:
        with st.spinner("Running classical optimization..."):
            st.session_state.classical_result = run_classical(traffic_data)
    except Exception as error:
        st.session_state.classical_result = None
        st.error(f"Classical optimization failed: {format_error(error)}")

    if st.session_state.classical_result is not None:
        try:
            with st.spinner("Running QAOA on Qiskit AerSimulator..."):
                st.session_state.quantum_result = run_quantum(
                    traffic_data,
                    int(shots),
                    int(parameter_steps),
                    int(seed),
                )
        except Exception as error:
            st.session_state.quantum_result = None
            st.error(f"Quantum simulation failed: {format_error(error)}")

    if st.session_state.classical_result and st.session_state.quantum_result:
        st.session_state.comparison = compare_results(
            st.session_state.classical_result,
            st.session_state.quantum_result,
        )

classical_result = st.session_state.classical_result
quantum_result = st.session_state.quantum_result
comparison = st.session_state.comparison
team1_raw = generate_traffic_data() if is_team1_data else None
team1_signal_data = create_signal_decisions(team1_raw) if team1_raw is not None else None
total_vehicles = int(team1_raw["Vehicle Count"].sum()) if team1_raw is not None else None
traffic_density = float(team1_raw["Traffic Density"].mean()) if team1_raw is not None else None
intersections = traffic_data["intersection_id"].drop_duplicates().astype(str).tolist()

# Ensure active emergency selection remains valid for current intersections
if st.session_state.emergency_start not in intersections:
    st.session_state.emergency_start = intersections[0] if intersections else "J1"
if st.session_state.emergency_dest not in intersections:
    st.session_state.emergency_dest = intersections[-1] if intersections else "J4"

active_route = []
if len(intersections) >= 2:
    if is_team1_data:
        try:
            active_route = team1_shortest_route(
                st.session_state.emergency_start, st.session_state.emergency_dest
            )
        except Exception:
            active_route = [st.session_state.emergency_start, st.session_state.emergency_dest]
    elif st.session_state.data_source == "demo":
        try:
            route_graph = nx.path_graph(intersections)
            active_route = nx.shortest_path(
                route_graph, st.session_state.emergency_start, st.session_state.emergency_dest
            )
        except Exception:
            active_route = [st.session_state.emergency_start, st.session_state.emergency_dest]
    else:
        active_route = [st.session_state.emergency_start, st.session_state.emergency_dest]
elif len(intersections) == 1:
    active_route = [intersections[0]]

st.caption(
    f"Loaded {len(traffic_data)} feasible phases across {traffic_data['intersection_id'].nunique()} intersections  ·  {network_label}"
)

render_accident_intelligence()

st.markdown("<div class='section-label'>SYSTEM SNAPSHOT</div>", unsafe_allow_html=True)
kpi_columns = st.columns(4)
with kpi_columns[0]:
    st.metric("🚗 Total vehicles", f"{total_vehicles:,}" if total_vehicles is not None else "—")
with kpi_columns[1]:
    st.metric("📊 Traffic density", f"{traffic_density:.1f} veh/km" if traffic_density is not None else "—")
with kpi_columns[2]:
    average_wait = classical_result["average_waiting_time"] if classical_result else 0.0
    st.metric("⏱️ Average waiting time", f"{average_wait:.2f} sec")
with kpi_columns[3]:
    loc_meta = TAMIL_NADU_LOCATIONS.get(st.session_state.selected_map_location, {})
    is_ref_loc = loc_meta.get("is_reference", False)
    if is_ref_loc:
        if st.session_state.get("sos_active"):
            st.metric(
                "🚨 SOS Corridor",
                " → ".join(active_route) if active_route else "—",
                delta=f"Accident @ {st.session_state.get('sos_location', 'J2')}",
                delta_color="inverse",
            )
        else:
            st.metric("🚑 Emergency route", " → ".join(active_route) if active_route else "—")
    else:
        st.metric("🚑 Emergency route", "Project Network Only")

# 3. 🗺️ TAMIL NADU TRAFFIC MAP
render_tamil_nadu_map(
    st.session_state.selected_map_location,
    active_route=active_route,
)

# 4. 🚦 DYNAMIC TRAFFIC CONTROL (Dynamically adapts to detected road topology)
custom_coords = st.session_state.get("custom_pin_coords") if st.session_state.selected_map_location.startswith("Pinned:") else None
render_dynamic_traffic_control(
    traffic_data,
    team1_raw,
    team1_signal_data,
    route=active_route,
    graph=network_graph,
    network_label=network_label,
    is_animated=st.session_state.traffic_animated,
    selected_location=st.session_state.selected_map_location,
    custom_coords=custom_coords,
)

# 5. 📹 TRAFFIC CCTV
render_traffic_cctv(st.session_state.selected_map_location)

st.markdown("<div class='section-label'>🕸️ TEAM 1 NETWORK & SIGNAL STATUS</div>", unsafe_allow_html=True)
network_col, signal_col = st.columns([1.6, 1], gap="large")
with network_col:
    with st.container(border=True):
        st.markdown("<div class='card-kicker'>🌐 TEAM 1 NETWORK TOPOLOGY (J1–J4)</div>", unsafe_allow_html=True)
        draw_network(
            traffic_data,
            result=classical_result,
            route=active_route,
            graph=network_graph,
            network_label=network_label,
            accident_node=st.session_state.get("sos_location") if st.session_state.get("sos_active") else None,
        )
        if st.session_state.get("sos_active"):
            st.caption(f"🚨 SOS ACCIDENT ACTIVE AT {st.session_state.get('sos_location', 'J2')}. Red node marks incident; green edges highlight the priority ambulance corridor.")
        else:
            st.caption("Authoritative NetworkX road network. Green edges/nodes highlight the active emergency corridor.")
with signal_col:
    with st.container(border=True):
        st.markdown("<div class='card-kicker'>🚦 SIGNAL STATUS</div>", unsafe_allow_html=True)
        render_signal_status(traffic_data, classical_result)

st.markdown("<div class='section-label'>⚡ OPTIMIZATION RESULTS</div>", unsafe_allow_html=True)
classical_column, quantum_column = st.columns(2, gap="large")
with classical_column:
    with st.container(border=True):
        render_result_card("CLASSICAL OPTIMIZATION", classical_result)
with quantum_column:
    with st.container(border=True):
        render_result_card("QUANTUM OPTIMIZATION", quantum_result, quantum=True)
        if quantum_result and quantum_result.get("method") != "classical_fallback":
            st.caption(f"AerSimulator measurement run · {shots:,} shots · constraint penalty {quantum_result.get('constraint_penalty', 1000.0):.1f}")

if quantum_result and quantum_result.get("method") != "classical_fallback":
    st.markdown("<div class='section-label'>⚛️ QUANTUM MEASUREMENT RESULTS</div>", unsafe_allow_html=True)
    with st.container(border=True):
        draw_measurement_counts(
            quantum_result["counts"], quantum_result["bitstring"]
        )
        st.caption(
            f"Green marks selected feasible bitstring {quantum_result['bitstring']} from measured counts."
        )

st.markdown("<div class='section-label'>CLASSICAL VS QUANTUM</div>", unsafe_allow_html=True)
if comparison:
    comparison_column, comparison_detail = st.columns([1.25, 1], gap="large")
    with comparison_column:
        with st.container(border=True):
            draw_objective_comparison(comparison)
    with comparison_detail:
        with st.container(border=True):
            st.markdown("<div class='card-kicker'>FACTUAL COMPARISON</div>", unsafe_allow_html=True)
            st.metric("Objective gap", f"{comparison['objective_gap']:.6f}")
            st.metric("Assignments match", str(comparison["quantum_matches_classical"]))
            st.caption(
                "The traffic signal selection problem was formulated as a QUBO and solved using QAOA on the Qiskit AerSimulator. "
                "For the tested dataset, the quantum simulation produced a feasible assignment that can be compared with the classical optimizer."
            )
else:
    st.markdown(
        "<div class='empty-state'><span class='empty-icon'>⇄</span><strong>Comparison is ready</strong><span>Run Optimization to compare Classical and Quantum results.</span></div>",
        unsafe_allow_html=True,
    )

# 6. 🚨 EMERGENCY SOS — ACCIDENT ALERT (DEMO-ONLY SIMULATION)
st.markdown("<div class='section-label'>🚨 EMERGENCY SOS — ACCIDENT ALERT</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='map-disclaimer' style='background:#1e293b; color:#94a3b8; border-color:#334e68; margin-bottom:0.75rem;'>"
    "DEMO ALERT — Simulated accident event for control-room workflow."
    "</div>",
    unsafe_allow_html=True,
)

with st.container(border=True):
    sos_col1, sos_col2 = st.columns([1.1, 1.9], gap="medium")
    with sos_col1:
        st.markdown("<div class='card-kicker'>SIMULATION CONTROLS</div>", unsafe_allow_html=True)
        sos_avail_nodes = [node for node in ["J2", "J1", "J3", "J4"] if node in intersections] or ["J2"]
        default_sos_idx = sos_avail_nodes.index("J2") if "J2" in sos_avail_nodes else 0
        target_accident_loc = st.selectbox(
            "Simulate accident at intersection:",
            sos_avail_nodes,
            index=default_sos_idx,
            key="sos_accident_node_select",
        )
        sos_btn_col1, sos_btn_col2 = st.columns(2)
        with sos_btn_col1:
            if st.button("🚨 Simulate Accident", type="primary", use_container_width=True, key="btn_simulate_accident"):
                trigger_sos_workflow(target_accident_loc, source="Manual")
                st.rerun()
        with sos_btn_col2:
            if st.button("✅ Clear SOS Alert", use_container_width=True, key="btn_clear_sos"):
                st.session_state.sos_active = False
                st.session_state.sos_event_key = None
                st.session_state.sos_notification_status = None
                st.session_state.sos_notification_sent = False
                st.session_state.emergency_start = "J1"
                st.session_state.emergency_dest = "J4"
                st.session_state.emergency_start_selector = "J1"
                st.session_state.emergency_dest_selector = "J4"
                st.session_state.user_manual_route = False
                st.rerun()

        if st.session_state.get("sos_notification_status"):
            if st.session_state.get("sos_notification_sent"):
                st.success("🚨 Emergency SOS sent to configured emergency contact")
            else:
                st.error(st.session_state.sos_notification_status)

        # CONTROL ROOM Panel
        cr_status = "🚨 ACTIVE" if st.session_state.get("sos_active") else "🟢 NORMAL"
        cr_incident = "Accident" if st.session_state.get("sos_active") else "None"
        cr_loc = st.session_state.get("sos_location", "J2") if st.session_state.get("sos_active") else "All Clear"
        cr_resp = "Emergency corridor activated" if st.session_state.get("sos_active") else "Standard Signal Cycle"
        cr_color = "#ef4444" if st.session_state.get("sos_active") else "#22c55e"
        st.markdown(
            f"""
            <div style="background:#0c1829; border:1px solid #334e68; border-radius:8px; padding:0.75rem 1rem; margin-top:0.75rem;">
                <div style="font-size:0.78rem; font-weight:800; color:#38bdf8; letter-spacing:0.06em; margin-bottom:0.35rem;">CONTROL ROOM</div>
                <div style="font-size:0.86rem; color:#cbd5e1; line-height:1.65;">
                    <div><strong>Status:</strong> <span style="color:{cr_color}; font-weight:800;">{cr_status}</span></div>
                    <div><strong>Incident:</strong> {cr_incident}</div>
                    <div><strong>Location:</strong> {cr_loc}</div>
                    <div><strong>Response:</strong> {cr_resp}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with sos_col2:
        if st.session_state.get("sos_active"):
            sos_loc_val = st.session_state.get("sos_location", "J2")
            sos_time_val = st.session_state.get("sos_time", "Just now")
            try:
                if is_team1_data:
                    sos_routed_path = team1_shortest_route(st.session_state.emergency_start, st.session_state.emergency_dest)
                else:
                    sos_routed_path = active_route
            except Exception:
                sos_routed_path = [st.session_state.emergency_start, st.session_state.emergency_dest]
            corridor_str = " → ".join(sos_routed_path)

            st.markdown(
                f"""
                <div style="background: rgba(239, 68, 68, 0.12); border: 2px solid #ef4444; border-radius: 12px; padding: 1.25rem 1.4rem; box-shadow: 0 0 20px rgba(239, 68, 68, 0.25);">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.75rem;">
                        <div style="color: #ef4444; font-size: 1.22rem; font-weight: 900; letter-spacing: 0.04em;">
                            🚨 ACCIDENT SOS ALERT
                        </div>
                        <span style="background: #ef4444; color: #ffffff; font-size: 0.72rem; font-weight: 800; padding: 0.25rem 0.65rem; border-radius: 999px; letter-spacing:0.05em;">
                            CONTROL ROOM PRIORITY
                        </span>
                    </div>
                    <div style="display:grid; grid-template-columns: 1fr 1fr; gap:0.6rem; font-size: 0.92rem; color: #f8fafc; line-height: 1.5;">
                        <div>📍 <strong>Location:</strong> {sos_loc_val} Junction</div>
                        <div>⚠️ <strong>Incident:</strong> {st.session_state.get('sos_incident', 'Vehicle Accident Detected')}</div>
                        <div>🚑 <strong>Assistance:</strong> Emergency Assistance Required</div>
                        <div>🚦 <strong>Traffic Priority:</strong> <span style="color:#22c55e; font-weight:800;">ACTIVATED</span></div>
                    </div>
                    <div style="margin-top: 1rem; padding-top: 0.75rem; border-top: 1px solid rgba(239,68,68,0.3); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                        <div style="color: #67e8f9; font-weight: 800; font-size: 1.05rem;">
                            🛣️ Emergency Corridor: {corridor_str}
                        </div>
                        <div style="color: #94a3b8; font-size: 0.8rem;">
                            🕒 Current simulated alert time: {sos_time_val}
                        </div>
                    </div>
                    <div style="font-size:0.75rem; color:#94a3b8; margin-top:0.6rem;">
                        DEMO ALERT — Simulated accident event for control-room workflow.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="background: #0f172a; border: 1px dashed #334e68; border-radius: 12px; padding: 2rem 1.5rem; text-align: center; color: #94a3b8;">
                    <div style="font-size: 2.2rem; margin-bottom: 0.4rem;">🛡️</div>
                    <div style="font-size: 1.1rem; font-weight: 800; color: #f8fafc; margin-bottom: 0.3rem;">
                        Control Room In Standby — No Active SOS Alerts
                    </div>
                    <div style="font-size: 0.85rem; color: #94a3b8; max-width: 480px; margin: 0 auto 0.8rem; line-height:1.45;">
                        Click <strong>"🚨 Simulate Accident"</strong> to generate a test incident and trigger the authoritative Team 1 NetworkX green corridor routing.
                    </div>
                    <div style="display: inline-block; background: rgba(34, 197, 94, 0.12); border: 1px solid #22c55e; border-radius: 999px; padding: 0.3rem 0.85rem; font-size: 0.74rem; color: #4ade80; font-weight: 700;">
                        ALL PROJECT INTERSECTIONS (J1–J4) OPERATING NORMALLY
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.markdown("<div class='section-label'>🚑 EMERGENCY ROUTE CORRIDOR</div>", unsafe_allow_html=True)
with st.container(border=True):
    loc_meta = TAMIL_NADU_LOCATIONS.get(st.session_state.selected_map_location, {})
    is_ref_loc = loc_meta.get("is_reference", False)
    if not is_ref_loc:
        st.markdown(
            """
            <div style="background: rgba(59, 130, 246, 0.12); border: 1px solid #3b82f6; border-left: 5px solid #3b82f6; border-radius: 12px; padding: 1rem 1.25rem;">
                <div class="card-kicker" style="color: #60a5fa;">EMERGENCY CORRIDOR STATUS</div>
                <div style="color: #ffffff; font-size: 1.12rem; font-weight: 800; margin-top: 0.25rem;">
                    Emergency corridor available only for the project network.
                </div>
                <div style="color: #cbd5e1; font-size: 0.86rem; margin-top: 0.35rem; line-height: 1.45;">
                    The emergency ambulance priority route is configured specifically for the Team 1 Dharmapuri Four Roads Junction (J1–J4) NetworkX road topology.
                    Select <strong>Dharmapuri (Project Reference)</strong> on the Tamil Nadu map to view, optimize, and simulate the green corridor.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif not is_team1_data and st.session_state.data_source != "demo":
        st.info("Emergency routing requires Team 1 network data or the demo dataset.")
    elif len(intersections) < 2:
        st.info("At least two intersections are required for an emergency route.")
    else:
        route_columns = st.columns(3)
        start_idx = intersections.index(st.session_state.emergency_start) if st.session_state.emergency_start in intersections else 0
        dest_idx = intersections.index(st.session_state.emergency_dest) if st.session_state.emergency_dest in intersections else len(intersections) - 1

        start_kw = {} if "emergency_start_selector" in st.session_state else {"index": start_idx}
        selected_start = route_columns[0].selectbox(
            "Start intersection",
            intersections,
            key="emergency_start_selector",
            **start_kw,
        )
        dest_kw = {} if "emergency_dest_selector" in st.session_state else {"index": dest_idx}
        selected_dest = route_columns[1].selectbox(
            "Destination intersection",
            intersections,
            key="emergency_dest_selector",
            **dest_kw,
        )

        if selected_start != st.session_state.emergency_start or selected_dest != st.session_state.emergency_dest:
            st.session_state.emergency_start = selected_start
            st.session_state.emergency_dest = selected_dest
            st.session_state.user_manual_route = True
            st.rerun()

        hops = max(0, len(active_route) - 1)
        normal_eta = hops * 60
        emergency_eta = hops * 30
        time_saved = normal_eta - emergency_eta
        with route_columns[2]:
            st.metric("⏱️ Time Saved", f"{time_saved}s", delta=f"-{emergency_eta}s ETA")

        st.markdown(
            f"<div class='route-panel'><div class='card-kicker'>ACTIVE AMBULANCE CORRIDOR (PRIORITY GREEN)</div>"
            f"<div class='route-path'>{' → '.join(active_route)}</div></div>",
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="footer">
        <div><span class="tech">Python</span><span class="tech">Pandas</span><span class="tech">NetworkX</span>
        <span class="tech">Qiskit</span><span class="tech">QAOA</span><span class="tech">Streamlit</span><span class="tech">Matplotlib</span></div>
        <div style="margin-top:.7rem">Smart Traffic Signal Optimization • Hackathon Prototype</div>
    </div>
    """,
    unsafe_allow_html=True,
)

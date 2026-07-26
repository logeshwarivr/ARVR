"""
app.py
Main Flask server. Exposes GET /visible-satellites?lat=X&lon=Y

Run locally:
    pip install -r requirements.txt
    python app.py

Then test with:
    curl "http://localhost:5000/visible-satellites?lat=12.97&lon=79.15"

For a phone to reach this over the internet during a demo, deploy to
Render/Railway (free tier is fine) rather than relying on localhost.
"""

from flask import Flask, request, jsonify
from apscheduler.schedulers.background import BackgroundScheduler

from tle_source import fetch_tles
from propagation import get_visible_satellites, get_state_vector, compute_nearest_neighbor_distances
from risk_model import score_risk

app = Flask(__name__)

# Load satellites once at startup, refresh on a schedule
satellites = fetch_tles(force=True)


def refresh_tles_job():
    global satellites
    satellites = fetch_tles(force=True)


scheduler = BackgroundScheduler()
scheduler.add_job(refresh_tles_job, "interval", hours=3)
scheduler.start()


@app.route("/visible-satellites", methods=["GET"])
def visible_satellites():
    try:
        lat = float(request.args.get("lat"))
        lon = float(request.args.get("lon"))
    except (TypeError, ValueError):
        return jsonify({"error": "lat and lon query params are required floats"}), 400

    elevation_m = float(request.args.get("elevation_m", 0))

    visible = get_visible_satellites(satellites, lat, lon, elevation_m)

    # Real conjunction screening: nearest-neighbor distance across the FULL
    # loaded catalog, computed once per request (not once per satellite —
    # that would recompute the same O(n^2) matrix redundantly).
    nearest_neighbor_map = compute_nearest_neighbor_distances(satellites)

    # attach risk score to each visible satellite
    enriched = []
    for entry in visible:
        sat = next((s for s in satellites if s.model.satnum == entry["norad_id"]), None)
        if sat is None:
            continue
        position_km, velocity_km_s = get_state_vector(sat)
        nn_distance = nearest_neighbor_map.get(entry["norad_id"])
        risk_score, risk_category = score_risk(
            position_km, velocity_km_s,
            nearest_neighbor_range_km=nn_distance
        )
        enriched.append({
            **entry,
            "nearest_neighbor_km": round(nn_distance, 2) if nn_distance is not None else None,
            "risk_score": round(risk_score, 3),
            "risk_category": risk_category,
        })

    return jsonify({
        "count": len(enriched),
        "observer": {"lat": lat, "lon": lon, "elevation_m": elevation_m},
        "satellites": enriched,
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "satellites_loaded": len(satellites)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
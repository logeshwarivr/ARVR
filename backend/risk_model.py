"""
risk_model.py

This is where your existing Random Forest conjunction classifier from
your Orbital Tracker project plugs in. Replace MODEL_PATH with your
actual trained model file (.joblib or .pkl), and update `extract_features`
to build the exact feature vector your model was trained on
(e.g., relative position, relative velocity, miss distance, time to
closest approach, combined object radius, etc.)

Until you plug in your real model, this file falls back to a simple
distance-based heuristic so the rest of the pipeline is testable end to end.
This heuristic is ALSO useful as your baseline comparison for the paper —
run both and show your ML model outperforms it.
"""

import os
import numpy as np
import joblib

MODEL_PATH = os.path.join(os.path.dirname(__file__), "conjunction_rf_model.joblib")

_model = None
if os.path.exists(MODEL_PATH):
    _model = joblib.load(MODEL_PATH)
    print(f"[risk_model] Loaded trained model from {MODEL_PATH}")
else:
    print("[risk_model] No trained model found — using fallback heuristic. "
          "Drop your trained .joblib file at the path above to use your real classifier.")


def extract_features(position_km, velocity_km_s, nearest_neighbor_range_km=None, combined_radius_m=5.0):
    """
    Builds the exact 4-feature vector conjunction_rf_model.joblib was
    trained on (see train_model.py): 
        [altitude_km, relative_speed_km_s, nearest_neighbor_km, combined_radius_m]

    KNOWN APPROXIMATIONS — state these explicitly in your report, don't
    let a reviewer discover them unprompted:

    1. relative_speed_km_s here is actually the satellite's own orbital
       speed, NOT its relative velocity to its nearest neighbor. True
       relative velocity requires both objects' state vectors at the same
       instant — computing that properly means, for each satellite, looking
       up its nearest neighbor's velocity too (not just distance), which
       compute_nearest_neighbor_distances() in propagation.py does not
       currently return. This is a real next-step improvement, not
       something to leave undocumented.

    2. combined_radius_m defaults to 5.0m (a rough "typical small
       satellite" guess) because TLEs contain no physical size data.
       Getting real object size means cross-referencing a satellite
       catalog with RCS (radar cross-section) estimates, e.g. from
       Space-Track's SATCAT — out of scope for a first version, but
       worth flagging as a limitation.
    """
    px, py, pz = position_km
    vx, vy, vz = velocity_km_s
    own_speed_km_s = float(np.linalg.norm([vx, vy, vz]))
    altitude_km = float(np.linalg.norm([px, py, pz]) - 6371.0)  # rough, ignores oblateness

    nn_km = nearest_neighbor_range_km if nearest_neighbor_range_km is not None else 999.0

    return np.array([[altitude_km, own_speed_km_s, nn_km, combined_radius_m]])


def score_risk(position_km, velocity_km_s, nearest_neighbor_range_km=None):
    """
    Returns a risk score in [0, 1] and a category label.
    Uses the trained model if available, otherwise a simple heuristic.
    """
    if _model is not None:
        features = extract_features(position_km, velocity_km_s, nearest_neighbor_range_km)
        try:
            proba = _model.predict_proba(features)[0]
            # assumes binary classifier where class 1 = "high risk"
            risk_score = float(proba[1]) if len(proba) > 1 else float(proba[0])
        except Exception as e:
            print(f"Model inference failed, falling back to heuristic: {e}")
            risk_score = _heuristic_score(nearest_neighbor_range_km)
    else:
        risk_score = _heuristic_score(nearest_neighbor_range_km)

    if risk_score >= 0.7:
        category = "high"
    elif risk_score >= 0.35:
        category = "medium"
    else:
        category = "low"

    return risk_score, category


def _heuristic_score(nearest_neighbor_range_km):
    """Simple baseline: closer objects = higher risk. Use this as your
    paper's baseline comparison against the trained model."""
    if nearest_neighbor_range_km is None:
        return 0.1
    if nearest_neighbor_range_km < 5:
        return 0.9
    if nearest_neighbor_range_km < 25:
        return 0.5
    return 0.1

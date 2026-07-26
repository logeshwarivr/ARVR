"""
propagation.py
Propagates satellites to the current time and converts their position
into topocentric azimuth/elevation as seen from a given ground location.

NOTE: This uses skyfield's built-in SGP4 as the reference implementation
so you have a known-correct baseline to validate against. If you want to
showcase YOUR OWN custom RK4+J2 propagator from project-aether instead of
skyfield's SGP4, swap `sat.at(t)` below for a call into your own propagator
and keep this file's topocentric conversion logic (that part is generic
vector math, not tied to skyfield).
"""

import numpy as np
from skyfield.api import load, wgs84

ts = load.timescale()


def get_visible_satellites(satellites, lat, lon, elevation_m=0):
    """
    Given a list of skyfield EarthSatellite objects and an observer's
    ground location, returns a list of dicts with current az/el/range
    for every satellite currently above the horizon.

    Args:
        satellites: list of EarthSatellite
        lat, lon: observer coordinates in decimal degrees
        elevation_m: observer altitude in meters (0 is fine for most cases)

    Returns:
        list[dict]: {norad_id, name, az_deg, el_deg, range_km, ecef}
    """
    t = ts.now()
    observer = wgs84.latlon(lat, lon, elevation_m=elevation_m)

    results = []
    for sat in satellites:
        try:
            difference = sat - observer
            topocentric = difference.at(t)
            alt, az, distance = topocentric.altaz()

            if alt.degrees > 0:  # only satellites currently above horizon
                results.append({
                    "norad_id": sat.model.satnum,
                    "name": sat.name,
                    "az_deg": az.degrees,
                    "el_deg": alt.degrees,
                    "range_km": distance.km,
                })
        except Exception as e:
            print(f"Propagation failed for {sat.name}: {e}")
            continue

    return results


def get_state_vector(satellite):
    """
    Returns the satellite's current ECI position/velocity — this is the
    input your Random Forest conjunction classifier expects. Plug in your
    actual feature extraction here to match what your model was trained on.
    """
    t = ts.now()
    geocentric = satellite.at(t)
    position_km = geocentric.position.km  # (x, y, z)
    velocity_km_s = geocentric.velocity.km_per_s  # (vx, vy, vz)
    return position_km, velocity_km_s


def compute_nearest_neighbor_distances(satellites):
    """
    Real conjunction screening: for every satellite in the loaded catalog,
    finds the distance (km) to its single closest other tracked object,
    at the current moment.

    This deliberately screens against the FULL loaded catalog, not just
    the satellites currently visible from the ground — a conjunction risk
    exists regardless of whether either object happens to be overhead your
    observer right now. Visibility filtering (get_visible_satellites) and
    conjunction screening (this function) are separate concerns.

    Returns:
        dict[int, float]: {norad_id: nearest_neighbor_distance_km}

    SCALING NOTE: this is an O(n^2) pairwise distance computation. Fine for
    the "visual" or "stations" Celestrak groups (dozens to ~150 objects).
    If you scale up to "active" or a multi-thousand-object catalog, this
    will get slow — at that point you'd want a spatial index (e.g. a KD-tree
    via scipy.spatial.cKDTree) instead of the brute-force approach here.
    For a student project demo, brute force is fine and easier to explain
    in a viva than a spatial-indexing scheme you'd have to defend too.
    """
    t = ts.now()

    ids = []
    positions = []
    for sat in satellites:
        try:
            geocentric = sat.at(t)
            positions.append(geocentric.position.km)
            ids.append(sat.model.satnum)
        except Exception as e:
            print(f"Skipping {sat.name} in conjunction screening: {e}")
            continue

    if len(positions) < 2:
        return {sid: float("inf") for sid in ids}

    pos_array = np.array(positions)  # shape (N, 3)

    # Pairwise distance matrix via broadcasting: (N, 1, 3) - (1, N, 3) -> (N, N, 3)
    diff = pos_array[:, np.newaxis, :] - pos_array[np.newaxis, :, :]
    dist_matrix = np.linalg.norm(diff, axis=2)  # shape (N, N)

    # Exclude self-distance (always 0) by setting diagonal to infinity
    np.fill_diagonal(dist_matrix, np.inf)

    nearest_distances = np.min(dist_matrix, axis=1)  # shape (N,)

    return {sid: float(dist) for sid, dist in zip(ids, nearest_distances)}
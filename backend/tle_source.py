"""
tle_source.py
Fetches and caches live TLE (Two-Line Element) data from Celestrak.

Swap CELESTRAK_GROUP to whatever subset makes sense for your demo.
Common groups: 'active', 'stations', 'starlink', 'debris'
Full list: https://celestrak.org/NORAD/elements/
"""

import time
import requests
from skyfield.api import EarthSatellite, load

CELESTRAK_GROUP = "visual"  # small, reliable set for demos (ISS, Tiangong, etc.)
CELESTRAK_URL = f"https://celestrak.org/NORAD/elements/gp.php?GROUP={CELESTRAK_GROUP}&FORMAT=tle"

# Cache so we don't hit Celestrak on every request
_cache = {
    "satellites": [],
    "last_fetch": 0,
}
CACHE_TTL_SECONDS = 60 * 60 * 3  # refresh every 3 hours — TLEs don't change fast


def fetch_tles(force=False):
    """
    Returns a list of skyfield EarthSatellite objects.
    Uses a time-based cache to avoid hammering Celestrak.
    """
    now = time.time()
    if not force and _cache["satellites"] and (now - _cache["last_fetch"] < CACHE_TTL_SECONDS):
        return _cache["satellites"]

    resp = requests.get(CELESTRAK_URL, timeout=10)
    resp.raise_for_status()
    lines = [l.strip() for l in resp.text.strip().splitlines() if l.strip()]

    ts = load.timescale()
    satellites = []
    # TLE format: name line, line1, line2 — repeating in groups of 3
    for i in range(0, len(lines) - 2, 3):
        name = lines[i]
        line1 = lines[i + 1]
        line2 = lines[i + 2]
        try:
            sat = EarthSatellite(line1, line2, name, ts)
            satellites.append(sat)
        except Exception as e:
            print(f"Skipping malformed TLE for {name}: {e}")

    _cache["satellites"] = satellites
    _cache["last_fetch"] = now
    print(f"[tle_source] Fetched {len(satellites)} satellites from Celestrak group '{CELESTRAK_GROUP}'")
    return satellites


if __name__ == "__main__":
    sats = fetch_tles(force=True)
    for s in sats[:5]:
        print(s.name, s.model.satnum)

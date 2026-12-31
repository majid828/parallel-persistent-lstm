"""Build conus_map.json, the base map of the regime map (fig11_regime_map), from Natural Earth (public domain).

Downloads five GeoJSON layers from the Natural Earth vector repository on GitHub, keeps what lies on or near the
contiguous United States, simplifies the lines (Douglas-Peucker, 0.01 degrees, below what the printed map can show)
and writes one small JSON file beside this script. Run it once; the figure code only reads the result.

    python make_conus_map.py [--cache DIR]
"""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
LAYERS = ["ne_50m_admin_1_states_provinces_lakes", "ne_50m_admin_0_countries_lakes", "ne_50m_lakes",
          "ne_10m_rivers_lake_centerlines", "ne_10m_rivers_north_america"]
VIEW = (-127.5, -64.0, 23.0, 51.5)          # lon/lat box that covers the map after projection
TOL = 0.01                                  # degrees


def coords(geom):
    if not geom:
        return []
    t, c = geom["type"], geom["coordinates"]
    if t == "LineString":
        return [np.array(c)]
    if t == "MultiLineString":
        return [np.array(x) for x in c]
    if t == "Polygon":
        return [np.array(r) for r in c]
    if t == "MultiPolygon":
        return [np.array(r) for p in c for r in p]
    return []


def dp(a, tol=TOL):
    """Douglas-Peucker simplification of a polyline in lon/lat degrees."""
    if len(a) < 3:
        return a
    keep = np.zeros(len(a), bool)
    keep[[0, -1]] = True
    stack = [(0, len(a) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        p, q = a[i], a[j]
        seg, pts = q - p, a[i + 1:j]
        l2 = (seg ** 2).sum()
        if l2 == 0:
            d = np.hypot(*(pts - p).T)
        else:
            t = np.clip(((pts - p) @ seg) / l2, 0, 1)
            d = np.hypot(*(pts - (p + t[:, None] * seg)).T)
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return a[keep]


def touches(a, box=VIEW):
    return bool(((a[:, 0] > box[0]) & (a[:, 0] < box[1]) & (a[:, 1] > box[2]) & (a[:, 1] < box[3])).any())


def r3(a):
    return np.round(a, 3).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "naturalearth",
                        help="folder for the downloaded GeoJSON files")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    data = {}
    for name in LAYERS:
        path = args.cache / f"{name}.geojson"
        if not path.is_file():
            with urllib.request.urlopen(BASE + f"{name}.geojson", timeout=120) as r:
                path.write_bytes(r.read())
        data[name] = json.loads(path.read_text())

    out = {"source": "Natural Earth (public domain), https://www.naturalearthdata.com: 1:50m admin-0 countries and "
                     "admin-1 states (lakes cut out), 1:50m lakes, 1:10m rivers and lake centerlines with the North "
                     "America supplement. Simplified (Douglas-Peucker, 0.01 degrees) and cut to the contiguous "
                     "United States.",
           "states": [], "usa": [], "neighbours": [], "lakes": [], "rivers": []}
    for f in data["ne_50m_admin_1_states_provinces_lakes"]["features"]:
        p = f["properties"]
        if p.get("adm0_a3") != "USA" or p["postal"] in ("AK", "HI"):
            continue
        out["states"].append({"postal": p["postal"], "name": p["name"], "label": [p["longitude"], p["latitude"]],
                              "rings": [r3(dp(r[:, :2])) for r in coords(f["geometry"]) if touches(r)]})
    for f in data["ne_50m_admin_0_countries_lakes"]["features"]:
        a3 = f["properties"]["ADM0_A3"]
        if a3 not in ("USA", "CAN", "MEX"):
            continue
        rings = [r3(dp(r[:, :2])) for r in coords(f["geometry"]) if touches(r)]
        if a3 == "USA":
            out["usa"] = [r for r in rings if np.array(r)[:, 1].max() < 50]      # contiguous US only
        else:
            out["neighbours"] += rings
    for f in data["ne_50m_lakes"]["features"]:
        rings = [r for r in coords(f["geometry"]) if touches(r)]
        if not rings:
            continue
        a = rings[0]
        if 0.5 * abs(np.dot(a[:-1, 0], a[1:, 1]) - np.dot(a[1:, 0], a[:-1, 1])) < 0.02:
            continue                                                              # too small to see
        out["lakes"].append({"name": f["properties"]["name"], "rings": [r3(dp(r[:, :2])) for r in rings]})
    for layer, ranks in (("ne_10m_rivers_lake_centerlines", range(1, 10)), ("ne_10m_rivers_north_america", (10, 11))):
        for f in data[layer]["features"]:
            p = f["properties"]
            rank = p.get("scalerank")
            if rank is None or int(rank) not in ranks:
                continue
            parts = [r3(dp(a[:, :2])) for a in coords(f["geometry"]) if touches(a)]
            parts = [x for x in parts if len(x) >= 2]
            if parts:
                out["rivers"].append({"name": p.get("name"), "rank": int(rank), "cla": p.get("featurecla"),
                                      "parts": parts})
    target = Path(__file__).resolve().parent / "conus_map.json"
    target.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {target} ({target.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()

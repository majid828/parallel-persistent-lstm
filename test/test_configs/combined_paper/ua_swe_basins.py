"""Basin-mean daily snow water equivalent (SWE) of the CAMELS basins from the University of Arizona 4 km SWE data set
(Broxton, Zeng and Dawson; NSIDC-0719, doi:10.5067/0GGPB220EX6A), for the state probes of combined_paper_jhydrol.yml
(tests.swe_probe).

Every 4 km cell whose centre lies inside a basin counts equally; a basin too small to hold a cell centre takes the
cell nearest to its centroid. Cells without data (water, outside the US) are left out of the mean.

    python ua_swe_basins.py --swe-dir <folder with the NSIDC-0719 NetCDF files> \
        --shapefile <CAMELS basin_set_full_res/HCDN_nhru_final_671.shp> \
        --basins <out-dir>/basin_lists/train_basins.txt <out-dir>/basin_lists/ungauged_basins.txt \
        --out-dir <folder for one CSV per basin>

Each output file <basin>.csv has the columns date and swe_mm. Only the water years of the files given are written, so
the six files of water years 2013-2018 are enough for the probes (fitted on 2013-2015, scored on 2016-2018).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def read_shapefile_polygons(shp: Path):
    """[(attributes, list of (N, 2) rings)] of a polygon shapefile (.shp with its .dbf), read without any GIS library
    (ESRI Shapefile Technical Description, 1998): a small reader for the CAMELS basin outlines."""
    import struct
    dbf = shp.with_suffix(".dbf")
    raw = dbf.read_bytes()
    n_rec, header_len, rec_len = struct.unpack("<IHH", raw[4:12])
    fields, pos = [], 32
    while raw[pos] != 0x0D:
        name = raw[pos:pos + 11].split(b"\0")[0].decode("latin-1")
        fields.append((name, raw[pos + 16]))
        pos += 32
    records = []
    for i in range(n_rec):
        row = raw[header_len + i * rec_len + 1:header_len + (i + 1) * rec_len]     # first byte: deletion flag
        out, k = {}, 0
        for name, width in fields:
            out[name] = row[k:k + width].decode("latin-1").strip()
            k += width
        records.append(out)
    data = shp.read_bytes()
    shapes, pos = [], 100
    while pos + 8 <= len(data):
        length = struct.unpack(">i", data[pos + 4:pos + 8])[0] * 2
        content = data[pos + 8:pos + 8 + length]
        pos += 8 + length
        stype = struct.unpack("<i", content[:4])[0]
        if stype not in (5, 15, 25):                  # polygon (Z, M): x, y only
            shapes.append([])
            continue
        n_parts, n_points = struct.unpack("<ii", content[36:44])
        parts = list(struct.unpack(f"<{n_parts}i", content[44:44 + 4 * n_parts])) + [n_points]
        pts = np.frombuffer(content[44 + 4 * n_parts:44 + 4 * n_parts + 16 * n_points], dtype="<f8").reshape(-1, 2)
        shapes.append([pts[parts[j]:parts[j + 1]] for j in range(n_parts)])
    return list(zip(records, shapes))


def read_polygons(shapefile: Path, basins: list) -> dict:
    """{basin: list of (N, 2) lon/lat rings} from the CAMELS shapefile (geopandas if installed, else the reader
    above; the CAMELS outlines are in geographic coordinates, which is checked)."""
    want = set(basins)
    out = {}
    try:
        import geopandas as gpd
        gdf = gpd.read_file(shapefile).to_crs(4326)
        key = next(c for c in gdf.columns if c.lower() in ("hru_id", "gage_id", "gauge_id"))
        for gid, geom in zip(gdf[key], gdf.geometry):
            b = str(int(gid)).zfill(8)
            if b in want and geom is not None:
                polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
                out[b] = [np.asarray(p.exterior.coords)[:, :2] for p in polys]
        return out
    except ImportError:
        pass
    prj = shapefile.with_suffix(".prj")
    if prj.is_file() and "PROJCS" in prj.read_text(errors="ignore").upper():
        raise SystemExit(f"{shapefile} is in projected coordinates; install geopandas, or use a geographic copy.")
    for rec, rings in read_shapefile_polygons(Path(shapefile)):
        key = next((k for k in rec if k.lower() in ("hru_id", "gage_id", "gauge_id")), None)
        if key is None or not rings or not rec[key]:
            continue
        b = str(int(float(rec[key]))).zfill(8)
        if b in want:
            out[b] = rings
    allp = np.vstack([r for rings in out.values() for r in rings]) if out else np.zeros((0, 2))
    if len(allp) and not (-130 < allp[:, 0].min() and allp[:, 0].max() < -60 and 20 < allp[:, 1].min()
                          and allp[:, 1].max() < 55):
        raise SystemExit("the basin outlines are not in longitude/latitude over the conterminous US")
    return out


def cells_of(rings, lon, lat) -> np.ndarray:
    """Flat indices of the grid cells (1-D lon, lat axes) whose centres lie inside the polygon rings."""
    from matplotlib.path import Path as MPath
    allp = np.vstack(rings)
    i0, i1 = np.searchsorted(lon, [allp[:, 0].min(), allp[:, 0].max()])
    lat_sorted = lat[0] < lat[-1]
    if lat_sorted:
        j0, j1 = np.searchsorted(lat, [allp[:, 1].min(), allp[:, 1].max()])
    else:
        j0, j1 = np.searchsorted(-lat, [-allp[:, 1].max(), -allp[:, 1].min()])
    ii, jj = np.meshgrid(np.arange(max(0, i0 - 1), min(len(lon), i1 + 1)),
                         np.arange(max(0, j0 - 1), min(len(lat), j1 + 1)))
    pts = np.column_stack([lon[ii.ravel()], lat[jj.ravel()]])
    inside = np.zeros(len(pts), dtype=bool)
    for ring in rings:
        inside |= MPath(ring).contains_points(pts)
    if not inside.any():                              # a small basin: the cell nearest to its centroid
        cx, cy = allp[:, 0].mean(), allp[:, 1].mean()
        return np.array([int(np.argmin(np.abs(lat - cy))) * len(lon) + int(np.argmin(np.abs(lon - cx)))])
    return jj.ravel()[inside] * len(lon) + ii.ravel()[inside]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--swe-dir", type=Path, required=True)
    ap.add_argument("--shapefile", type=Path, required=True)
    ap.add_argument("--basins", type=Path, nargs="+", required=True, help="basin list files (one id per line)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--days-per-read", type=int, default=31)
    a = ap.parse_args()
    import xarray as xr
    basins = sorted({t.strip().zfill(8) for f in a.basins for t in f.read_text().split() if t.strip()})
    files = sorted(a.swe_dir.glob("*.nc"), key=lambda f: int(re.search(r"WY(\d{4})", f.name).group(1))
                   if re.search(r"WY(\d{4})", f.name) else 0)
    if not files:
        raise SystemExit(f"no NetCDF files in {a.swe_dir}")
    polys = read_polygons(a.shapefile, basins)
    missing = [b for b in basins if b not in polys]
    if missing:
        print(f"{len(missing)} basins are not in the shapefile and are skipped: {missing[:10]}...")
    cells, series = None, {b: [] for b in polys}
    for f in files:
        with xr.open_dataset(f) as ds:
            var = next(v for v in ds.data_vars if v.upper() == "SWE" or v.upper().startswith("SWE"))
            lon_name = next(c for c in ds[var].dims if c.lower().startswith("lon") or c.lower() == "x")
            lat_name = next(c for c in ds[var].dims if c.lower().startswith("lat") or c.lower() == "y")
            time_name = next(c for c in ds[var].dims if c not in (lon_name, lat_name))
            da = ds[var].transpose(time_name, lat_name, lon_name)
            lon, lat = ds[lon_name].values.astype(float), ds[lat_name].values.astype(float)
            if cells is None:
                cells = {b: cells_of(r, lon, lat) for b, r in polys.items()}
                print(f"grid {len(lat)} x {len(lon)}; cells per basin: median "
                      f"{int(np.median([len(c) for c in cells.values()]))}")
            times = pd.DatetimeIndex(ds[time_name].values)
            for k in range(0, len(times), a.days_per_read):
                block = da.isel({time_name: slice(k, k + a.days_per_read)}).values.astype(np.float32)
                flat = block.reshape(block.shape[0], -1)
                flat[flat < 0] = np.nan                  # fill values of cells without data
                for b, idx in cells.items():
                    series[b].append(pd.Series(np.nanmean(flat[:, idx], axis=1),
                                               index=times[k:k + a.days_per_read]))
        print(f"{f.name}: done")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for b, parts in series.items():
        s = pd.concat(parts).sort_index()
        s = s[~s.index.duplicated()]
        s.rename("swe_mm").to_csv(a.out_dir / f"{b}.csv", index_label="date")
    print(f"wrote {len(series)} basins to {a.out_dir}")


if __name__ == "__main__":
    main()

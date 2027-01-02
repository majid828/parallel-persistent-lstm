"""Hourly National Water Model (NWM) v2.1 retrospective streamflow at the CAMELS gauges, as a process-based reference
for combined_paper_jhydrol.yml. The NWM retrospective has no streamflow assimilation, so it is a simulation like the
LSTMs (it is not calibrated to each gauge).

Source: the USGS data release "National Water Model V2.1 retrospective for selected NWIS gage locations (1979-2020)"
(ScienceBase item 612e264ed34e40dd9c091228), which holds hourly NWM v2.1 streamflow at NWIS gauges; any NetCDF or
Zarr store with a streamflow variable along (time, gauge) and the USGS site numbers works. Look at a file first:

    python nwm_reference.py describe --nwm <file or store>

then extract the basins of the study, converted from m3/s to mm/h with the CAMELS area (area_gages2):

    python nwm_reference.py extract --nwm <file or store> --camels <data_dir>/camels_attributes_v2.0 \
        --basins <out-dir>/basin_lists/train_basins.txt <out-dir>/basin_lists/ungauged_basins.txt \
        --start 2012-10-01 --end 2018-09-30 --out-dir <folder for one CSV per basin>

Each <basin>.csv has the columns date (UTC hour) and q_mm_per_hour. The combined-paper results score these on the same
hours and days as the LSTMs.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def open_nwm(path: str):
    import xarray as xr
    if str(path).startswith("s3://"):
        import s3fs                                     # public bucket, no account needed
        fs = s3fs.S3FileSystem(anon=True)
        return xr.open_zarr(s3fs.S3Map(str(path), s3=fs), consolidated=True)
    p = Path(path)
    if p.is_dir():
        return xr.open_zarr(p)
    return xr.open_dataset(p)


def _site_numbers(values) -> np.ndarray:
    v = np.asarray(values)
    if v.dtype.kind in "SO":
        v = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v])
    return np.array([str(x).strip().zfill(8) for x in v])


def find_layout(ds):
    """(streamflow variable, time dimension, gauge dimension, site numbers along the gauge dimension)."""
    q = next((v for v in ds.data_vars if "streamflow" in v.lower()), None)
    if q is None:
        raise SystemExit(f"no streamflow variable among {list(ds.data_vars)}")
    dims = ds[q].dims
    tdim = next(d for d in dims if "time" in d.lower())
    gdim = next(d for d in dims if d != tdim)
    cands = [n for n in list(ds.coords) + list(ds.data_vars) if n != q and ds[n].dims == (gdim,)]
    for n in sorted(cands, key=lambda n: ("gage" not in n.lower() and "site" not in n.lower() and
                                          "gauge" not in n.lower(), n)):
        sites = _site_numbers(ds[n].values[:50])
        if np.mean([s.isdigit() and 8 <= len(s) <= 15 for s in sites]) > 0.5:
            return q, tdim, gdim, n
    raise SystemExit(f"no variable along {gdim} holds USGS site numbers (candidates: {cands}); the file may be "
                     f"indexed by NWM feature_id only and needs the RouteLink table to map gauges")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe")
    d.add_argument("--nwm", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--nwm", required=True)
    e.add_argument("--camels", type=Path, required=True, help="camels_attributes_v2.0 folder (area_gages2)")
    e.add_argument("--basins", type=Path, nargs="+", required=True)
    e.add_argument("--start", required=True)
    e.add_argument("--end", required=True)
    e.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    ds = open_nwm(a.nwm)
    if a.cmd == "describe":
        print(ds)
        print("layout (streamflow, time, gauge dim, site-number variable):", find_layout(ds))
        return
    q, tdim, gdim, site_var = find_layout(ds)
    sites = _site_numbers(ds[site_var].values)
    basins = sorted({t.strip().zfill(8) for f in a.basins for t in f.read_text().split() if t.strip()})
    topo = pd.read_csv(a.camels / "camels_topo.txt", sep=";", dtype={"gauge_id": str})
    area = dict(zip(topo["gauge_id"].str.zfill(8), topo["area_gages2"]))     # km2
    where = {s: i for i, s in enumerate(sites)}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    found = [b for b in basins if b in where]
    print(f"{len(found)} of {len(basins)} basins are in the NWM file")
    for b in found:
        s = ds[q].isel({gdim: where[b]}).sel({tdim: slice(a.start, a.end)}).to_series()
        s.index = pd.DatetimeIndex(s.index).tz_localize(None)
        mm_h = s.astype(float) * 3.6 / float(area[b])          # m3/s over km2 -> mm/h
        mm_h[mm_h < 0] = np.nan
        mm_h.rename("q_mm_per_hour").to_csv(a.out_dir / f"{b}.csv", index_label="date")
    missing = sorted(set(basins) - set(found))
    (a.out_dir / "missing_basins.txt").write_text("\n".join(missing) + ("\n" if missing else ""))
    print(f"wrote {len(found)} basins to {a.out_dir}; {len(missing)} missing (missing_basins.txt)")


if __name__ == "__main__":
    main()

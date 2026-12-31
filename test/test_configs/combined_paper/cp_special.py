"""Special jobs of the combined paper: cost microbenchmark, scaling runs, synthetic basins with known memory (data,
training, state probes) and the missing-forcing experiment. Called by combined_paper.py."""
import gc
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import cp_setup as S

HERE = Path(__file__).resolve().parent
STEPS_PER_DAY = {"daily": 1, "hourly": 24, "15min": 96}
MICROBENCHMARK_DIR = "microbenchmark_v2"

# synthetic basins (CAMELS-US layout), same periods as test_configs/persistent_gap_experiment.py
SYN_INPUTS = ["PRCP(mm/day)", "SRAD(W/m2)", "Tmax(C)", "Tmin(C)", "Vp(Pa)"]
SYN_STATICS = ["elev_mean", "slope_mean", "geol_porostiy", "area_gages2"]
SYN_DATA = ("1980-01-01", "2009-12-31")
SYN_PERIODS = {"train": ["01/10/1984", "30/09/1999"], "validation": ["01/10/1999", "30/09/2002"],
               "test": ["01/10/2002", "30/09/2009"]}
SYN_FIT_END = "2005-09-30"      # state probes: fitted on the first 3 test years, scored on the last 4


def special_dir(job: dict, out_dir: Path) -> Path:
    kind = job["kind"]
    if kind == "microbenchmark":
        # version 2: memory freed between cases and Eq. (2)'s rounding of segments; version 1 stays untouched
        return out_dir / "cost" / MICROBENCHMARK_DIR
    if kind == "scaling":
        return out_dir / "cost" / "scaling" / job["name"]
    if kind == "synthetic_data":
        return out_dir / "synthetic" / "data"
    if kind == "synthetic_run":
        return out_dir / "synthetic" / "runs" / job["name"]
    if kind == "missing_forcing":
        return out_dir / "missing_forcing"
    raise ValueError(kind)


def special_done(job: dict, cfg: dict, out_dir: Path) -> bool:
    d = special_dir(job, out_dir)
    if not (d / "done.json").is_file():
        return False
    if job["kind"] == "microbenchmark":      # timed again when the config lists cases that were not timed
        f = d / "microbenchmark.csv"
        want = {c["name"] for c in cfg["tests"]["cost"]["microbenchmark"]["cases"]}
        return f.is_file() and want <= set(pd.read_csv(f)["name"])
    return True


def mark_done(d: Path, info: dict):
    S.dump_json(d / "done.json", dict(info, finished=time.strftime("%Y-%m-%d %H:%M:%S")))


def run_special(job: dict, device: int, cfg: dict, out_dir: Path, n_train: int):
    {"microbenchmark": microbenchmark, "scaling": scaling, "synthetic_data": synthetic_data,
     "synthetic_run": synthetic_run, "missing_forcing": missing_forcing}[job["kind"]](job, device, cfg, out_dir,
                                                                                       n_train)


# ======================================================================================================================
# Cost: microbenchmark of single updates on random data
# ======================================================================================================================
def updates_per_epoch_case(case: dict, cfg: dict, n_train: int, rows: int) -> int:
    days = S.n_days(cfg["periods"]["train"])
    total_steps = days * STEPS_PER_DAY[case["resolution"]]
    steps = int(case["steps"])
    if case["strategy"] == "fssts":
        return math.ceil(n_train * days / rows)                  # one window per day and basin
    if case["strategy"] == "homogeneous":
        # steps = segment x segments per batch; whole segments only, as in training (Eq. 2: K = floor(T / L))
        return n_train * (total_steps // steps)
    return (total_steps // steps) * math.ceil(n_train / rows)   # parallel: one segment of `rows` basins per batch


def microbenchmark(job, device, cfg, out_dir, n_train):
    import torch
    d = special_dir(job, out_dir)
    d.mkdir(parents=True, exist_ok=True)
    mb = cfg["tests"]["cost"]["microbenchmark"]
    dev = torch.device("cpu" if device < 0 or not torch.cuda.is_available() else f"cuda:{device}")
    hidden = int(cfg["model"]["hidden_size"])
    n_in = len(cfg["model"]["dynamic_inputs"]) + len(cfg["model"]["static_attributes"])
    rows_out = []
    gpu = {"device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "device_total_mb": torch.cuda.get_device_properties(dev).total_memory / 2 ** 20 if dev.type == "cuda"
           else float("nan")}
    for case in mb["cases"]:
        rows = n_train if case["batch"] == "all" else int(case["batch"])
        steps = int(case["steps"])
        # free everything the previous case left (an out-of-memory case keeps its tensors referenced until here),
        # so that each case's peak memory is its own
        x = y = out = loss = None
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
        torch.manual_seed(0)
        lstm = torch.nn.LSTM(n_in, hidden).to(dev)
        head = torch.nn.Linear(hidden, 1).to(dev)
        opt = torch.optim.Adam(list(lstm.parameters()) + list(head.parameters()), lr=1e-3)
        status, times, peak = "ok", [], float("nan")
        try:
            x = torch.randn(steps, rows, n_in, device=dev)
            y = torch.randn(steps, rows, 1, device=dev)
            scored = 1 if case["strategy"] == "fssts" else steps
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            for i in range(int(mb["repeats"]) + 2):
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                out, _ = lstm(x)
                loss = ((head(out[-scored:]) - y[-scored:]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(lstm.parameters()) + list(head.parameters()), 1.0)
                opt.step()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                if i >= 2:
                    times.append(time.perf_counter() - t0)
            if dev.type == "cuda":
                peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20
        except RuntimeError as err:   # CUDA out of memory
            status = "out of memory" if "out of memory" in str(err).lower() else f"error: {err}"
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        per = float(np.median(times)) if times else float("nan")
        upd = updates_per_epoch_case(case, cfg, n_train, rows)
        rows_out.append({"name": case["name"], "strategy": case["strategy"], "resolution": case["resolution"],
                         "rows": rows, "steps": steps, "status": status, "seconds_per_update": per,
                         "updates_per_epoch": upd, "minutes_per_epoch": per * upd / 60 if times else float("nan"),
                         "peak_gpu_mb": peak, "device": str(dev), **gpu})
        del lstm, head, opt
        print(f"  {case['name']:45s} {status:14s} {per * 1e3:9.2f} ms/update  {upd:8d} updates/epoch", flush=True)
    pd.DataFrame(rows_out).to_csv(d / "microbenchmark.csv", index=False)
    mark_done(d, {"device": str(dev), **gpu})


# ======================================================================================================================
# Cost: scaling with the number of basins (real data, a fixed number of timed updates)
# ======================================================================================================================
def scaling(job, device, cfg, out_dir, n_train):
    from neuralhydrology.nh_run import start_run
    import combined_paper as CP
    from ruamel.yaml import YAML
    spec = job["spec"] if isinstance(job["spec"], S.Spec) else S.parse_model(job["spec"])
    d = special_dir(job, out_dir)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    train_file, _ = S.basin_files(out_dir)
    basins = S.read_basins(train_file)
    n = len(basins) if job["n_basins"] == "all" else min(int(job["n_basins"]), len(basins))
    rng = np.random.default_rng(20261223)
    subset = sorted(rng.choice(basins, size=n, replace=False).tolist())
    (d / "basins.txt").write_text("\n".join(subset) + "\n")
    nh = S.nh_config(spec, 111, cfg, n)
    nh.update({"experiment_name": "timing", "run_dir": str(d), "data_dir": str(Path(cfg["data"]["data_dir"])),
               "train_basin_file": str(d / "basins.txt"), "validation_basin_file": str(d / "basins.txt"),
               "test_basin_file": str(d / "basins.txt"), "epochs": 1, "learning_rate": {0: 1.0e-3},
               "max_updates_per_epoch": int(job["updates"]), "validate_every": None, "save_weights_every": 1})
    nh.pop("state_diagnostics_probes_per_epoch", None)
    path = d / "config.yml"
    yaml = YAML()
    yaml.width = 4096
    with path.open("w") as fp:
        yaml.dump(nh, fp)
    CP.instrument()
    t0 = time.time()
    start_run(config_file=path, gpu=device)
    wall = time.time() - t0
    run = sorted(d.glob("timing_*"), key=lambda p: p.stat().st_mtime)[-1]
    upd = pd.read_csv(run / "updates.csv")
    ep = pd.read_csv(run / "epochs.csv").iloc[-1]
    sec = float(upd["seconds"].iloc[min(5, len(upd) - 1):].median())
    result = {"model": spec.id, "n_basins": n, "timed_updates": int(len(upd)), "seconds_per_update": sec,
              "updates_per_epoch": int(ep["batches_per_epoch"]), "minutes_per_epoch": sec * ep["batches_per_epoch"] / 60,
              "peak_gpu_mb": float(ep["peak_gpu_mb"]), "wall_seconds_with_data_loading": wall}
    mark_done(d, result)


# ======================================================================================================================
# Synthetic basins with a known groundwater memory
# ======================================================================================================================
def _ar1(rng, n, rho, sd):
    e = rng.normal(0, sd * np.sqrt(1 - rho ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x


def simulate_memory_basin(rng, dates: pd.DatetimeIndex, tau: float):
    """Daily forcing, discharge and the three true stores (snow, soil, groundwater) of one synthetic basin whose slow
    groundwater store has residence time `tau` days (structure as in persistent_gap_experiment.simulate_basin, with a
    larger groundwater share so that its memory matters)."""
    spin = max(5, int(math.ceil(6 * tau / 365)))
    n_spin = 365 * spin
    n = len(dates) + n_spin
    doy = np.concatenate([np.tile(np.arange(1, 366), spin), dates.dayofyear.to_numpy()])
    p = {"elev": rng.uniform(100, 3000), "amp": rng.uniform(6, 14), "smax": rng.uniform(80, 300),
         "ddf": rng.uniform(2, 5), "p_mean": rng.uniform(1.5, 5.0), "quick": rng.uniform(0.05, 0.15),
         "perc": rng.uniform(0.04, 0.08), "tau_g": float(tau)}
    season = np.sin(2 * np.pi * (doy - 110) / 365.25)
    t_mean = rng.uniform(6, 16) - 0.0065 * (p["elev"] - 500) + p["amp"] * season + _ar1(rng, n, 0.8, 3.0)
    tmax = t_mean + rng.uniform(4, 7) + _ar1(rng, n, 0.5, 1.0)
    tmin = t_mean - rng.uniform(4, 7) + _ar1(rng, n, 0.5, 1.0)
    # multi-year wet and dry spells, so that long memory carries information
    climate = 1.0 + 0.35 * _ar1(rng, n, 1 - 1 / 700, 1.0)
    p_wet = np.clip(0.3 + 0.15 * np.sin(2 * np.pi * (doy - 20) / 365.25 + rng.uniform(0, 2 * np.pi)), 0.05, 0.9)
    wet = np.zeros(n, dtype=bool)
    for t in range(1, n):
        wet[t] = rng.random() < (p_wet[t] + 0.25 if wet[t - 1] else p_wet[t] - 0.05)
    prcp = np.where(wet, rng.gamma(0.8, p["p_mean"] / (0.8 * max(p_wet.mean(), 0.1)), n), 0.0) * np.clip(climate, 0.2,
                                                                                                          None)
    srad = np.clip(200 + 120 * np.sin(2 * np.pi * (doy - 80) / 365.25) - 60 * wet + _ar1(rng, n, 0.3, 20), 10, None)
    vp = 611 * np.exp(17.27 * tmin / (tmin + 237.3))
    swe, soil, gw = 0.0, p["smax"] / 2, p["tau_g"] * p["p_mean"] * 0.3 * p["perc"] / 0.06
    q, s_swe, s_soil, s_gw = (np.empty(n) for _ in range(4))
    for t in range(n):
        snow = prcp[t] if t_mean[t] < 0 else 0.0
        rain = prcp[t] - snow
        swe += snow
        melt = min(swe, p["ddf"] * max(t_mean[t], 0.0))
        swe -= melt
        inflow = rain + melt
        quick = p["quick"] * inflow
        soil += inflow - quick
        soil -= max(0.0, 0.15 * (t_mean[t] + 5)) * soil / p["smax"]
        perc = p["perc"] * soil
        soil -= perc
        over = max(0.0, soil - p["smax"])
        soil -= over
        gw += perc
        base = gw / p["tau_g"]
        gw -= base
        q[t] = quick + over + base
        s_swe[t], s_soil[t], s_gw[t] = swe, soil, gw
    sl = slice(n_spin, n)
    forcing = pd.DataFrame({"PRCP(mm/day)": prcp[sl], "SRAD(W/m2)": srad[sl], "Tmax(C)": tmax[sl],
                            "Tmin(C)": tmin[sl], "Vp(Pa)": vp[sl]}, index=dates)
    stores = pd.DataFrame({"swe": s_swe[sl], "soil": s_soil[sl], "gw": s_gw[sl], "q": q[sl]}, index=dates)
    attrs = {"elev_mean": p["elev"], "slope_mean": 100 * p["quick"], "geol_porostiy": p["perc"],
             "area_gages2": rng.uniform(100, 2000)}
    return forcing, pd.Series(q[sl], index=dates), attrs, stores, p


def synthetic_data(job, device, cfg, out_dir, n_train):
    sys.path.insert(0, str(HERE.parent))
    from persistent_gap_experiment import write_camels
    t = cfg["tests"]["synthetic_memory"]
    root = out_dir / "synthetic"
    d = special_dir(job, out_dir)
    if d.exists():
        shutil.rmtree(d)
    dates = pd.date_range(*SYN_DATA, freq="D")
    rng = np.random.default_rng(2026)
    basins, params = {}, {}
    (root / "truth").mkdir(parents=True, exist_ok=True)
    for g, tau in enumerate(t["residence_times"]):
        group = []
        for i in range(int(t["basins_per_group"])):
            basin = f"8{g:02d}{i:05d}"
            forcing, q, attrs, stores, p = simulate_memory_basin(rng, dates, float(tau))
            basins[basin] = (forcing, q, attrs)
            params[basin] = dict(p, group=int(tau))
            stores.to_csv(root / "truth" / f"{basin}.csv", index_label="date")
            group.append(basin)
        (root / f"basins_tau{tau}.txt").write_text("\n".join(group) + "\n")
    write_camels(d, basins)
    pd.DataFrame(params).T.to_csv(root / "basin_parameters.csv", index_label="basin")
    mark_done(d, {"residence_times": t["residence_times"], "basins_per_group": t["basins_per_group"]})


def synthetic_cfg(cfg: dict) -> dict:
    """The combined-paper config with the synthetic data set (daily CAMELS-US layout) in place of the real one."""
    import copy
    t = cfg["tests"]["synthetic_memory"]
    c = copy.deepcopy(cfg)
    c["periods"] = copy.deepcopy(SYN_PERIODS)
    c["model"].update({"dataset": "camels_us", "forcings": ["nldas"], "dynamic_inputs": list(SYN_INPUTS),
                       "static_attributes": list(SYN_STATICS), "target_variables": ["QObs(mm/d)"],
                       "hidden_size": int(t["hidden_size"]), "epochs": int(t["epochs"]), "num_workers": 0,
                       "validate_every": int(t["epochs"]), "validate_n_random_basins": int(t["basins_per_group"]),
                       "learning_rate": {0: 1.0e-3, int(0.6 * int(t["epochs"])) or 1: 5.0e-4}})
    c["resolutions"]["daily"]["warmup"] = 365
    c.pop("_cap", None)
    return c


def synthetic_run(job, device, cfg, out_dir, n_train):
    from neuralhydrology.nh_run import eval_run, start_run
    from ruamel.yaml import YAML
    spec = job["spec"] if isinstance(job["spec"], S.Spec) else S.parse_model(job["spec"])
    root = out_dir / "synthetic"
    d = special_dir(job, out_dir)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    basin_file = root / f"basins_tau{job['tau']}.txt"
    n = len(S.read_basins(basin_file))
    c = synthetic_cfg(cfg)
    nh = S.nh_config(spec, int(job["seed"]), c, n)
    if spec.strategy == "fssts":
        nh["batch_size"] = 256
    nh.update({"experiment_name": "run", "run_dir": str(d), "data_dir": str(root / "data"),
               "train_basin_file": str(basin_file), "validation_basin_file": str(basin_file),
               "test_basin_file": str(basin_file)})
    with (d / "config.yml").open("w") as fp:
        y = YAML()
        y.width = 4096
        y.dump(nh, fp)
    t0 = time.time()
    start_run(config_file=d / "config.yml", gpu=device)
    seconds = time.time() - t0
    run = sorted(d.glob("run_*"), key=lambda p: p.stat().st_mtime)[-1]
    eval_run(run_dir=run, period="test", epoch=None, gpu=device)
    nse = test_nse(run)
    r2 = probe_states(run, spec, root)
    mark_done(d, {"tau": job["tau"], "model": spec.id, "seed": job["seed"], "train_seconds": seconds,
                  "nse": nse, "probe_r2": r2, "run": str(run)})


def test_nse(run: Path) -> dict:
    import pickle
    from neuralhydrology.utils.config import Config
    epochs = Config(run / "config.yml").epochs
    with (run / "test" / f"model_epoch{epochs:03d}" / "test_results.p").open("rb") as fp:
        res = pickle.load(fp)
    out = {}
    for basin, r in res.items():
        xr = r["1D"]["xr"]
        obs = xr["QObs(mm/d)_obs"].values.reshape(-1)
        sim = xr["QObs(mm/d)_sim"].values.reshape(-1)
        ok = np.isfinite(obs) & np.isfinite(sim)
        out[basin] = float(1 - np.sum((sim[ok] - obs[ok]) ** 2) / np.sum((obs[ok] - obs[ok].mean()) ** 2))
    return out


def probe_states(run: Path, spec: S.Spec, root: Path) -> dict:
    """Linear (ridge) probes of the LSTM cell state on the true stores, each model in its own operating mode:
    persistent: one continuous state (365-day warm-up); no carry: reset every segment; FSSTS: the state at the end
    of the 365-day window that ends at the predicted day. Fitted on the first 3 test years (pooled over basins,
    standardized per basin), R^2 on the last 4."""
    import torch
    from neuralhydrology.datasetzoo import get_dataset
    from neuralhydrology.datautils.utils import load_scaler
    from neuralhydrology.modelzoo import get_model
    from neuralhydrology.utils.config import Config
    c = Config(run / "config.yml")
    model = get_model(c)
    model.load_state_dict(torch.load(run / f"model_epoch{c.epochs:03d}.pt", map_location="cpu"))
    model.eval()
    # a window dataset that holds the test period plus 365 days before it, for every model type
    dc = Config(run / "config.yml")
    dc.update_config({"model": "cudalstm", "persistent_state": False, "training_strategy": "homogeneous",
                      "ablate_state_carry": False, "persistent_burn_in_windows": 0,
                      "state_diagnostics_probes_per_epoch": 0, "non_overlapping_sequences": False,
                      "eval_warmup_steps": 0, "eval_warmup_from_preceding_period": False,
                      "seq_length": {"1D": 366}, "predict_last_n": {"1D": 1}, "seq_stride": 1})
    scaler = load_scaler(run)
    states, truths = [], []
    L = int(list(c.seq_length.values())[0]) if isinstance(c.seq_length, dict) else int(c.seq_length)
    for basin in S.read_basins(Path(c.test_basin_file)):
        ds = get_dataset(cfg=dc, is_train=False, period="test", basin=basin, scaler=scaler)
        x_d = {k: v.unsqueeze(0) for k, v in ds._x_d[basin]["1D"].items()}      # [1, T, 1]
        data = {"x_d": x_d}
        if ds._attributes:
            data["x_s"] = ds._attributes[basin].unsqueeze(0)
        dates = pd.DatetimeIndex(np.asarray(ds._dates[basin]["1D"]).reshape(-1))
        with torch.no_grad():
            x = model.embedding_net(data)                                      # [T, 1, F]
            cell = cell_states(model.lstm, x, spec, L)                          # [T, H]
        truth = pd.read_csv(root / "truth" / f"{basin}.csv", index_col=0, parse_dates=True).reindex(dates)
        keep = dates >= pd.Timestamp(datetime_of(SYN_PERIODS["test"][0]))
        states.append(pd.DataFrame(cell[keep], index=dates[keep]))
        truths.append(truth.loc[keep, ["gw", "soil", "swe"]])
    return ridge_r2(states, truths)


def datetime_of(s: str):
    return pd.Timestamp(S.date(s))


def cell_states(lstm, x, spec: S.Spec, L: int) -> np.ndarray:
    import torch
    T = x.shape[0]
    H = lstm.hidden_size
    if spec.strategy == "fssts":
        w = 365
        out = np.full((T, H), np.nan, dtype=np.float32)
        idx = np.arange(w - 1, T)
        for chunk in np.array_split(idx, max(1, len(idx) // 256)):
            windows = torch.stack([x[t - w + 1:t + 1, 0] for t in chunk], dim=1)   # [w, n, F]
            _, (_, cn) = lstm(windows)
            out[chunk] = cn[-1].numpy()
        return out
    h = torch.zeros(1, 1, H)
    c = torch.zeros(1, 1, H)
    out = np.empty((T, H), dtype=np.float32)
    for t in range(T):
        if spec.nocarry and t % L == 0:
            h, c = torch.zeros_like(h), torch.zeros_like(c)
        _, (h, c) = lstm(x[t:t + 1], (h, c))
        out[t] = c[-1, 0].numpy()
    return out


def ridge_r2(states, truths, lam: float = 1e-2) -> dict:
    fit_end = pd.Timestamp(SYN_FIT_END)
    xf, xs, yf, ys = [], [], {k: [] for k in ("gw", "soil", "swe")}, {k: [] for k in ("gw", "soil", "swe")}
    for st, tr in zip(states, truths):
        ok = np.isfinite(st.to_numpy()).all(axis=1) & np.isfinite(tr.to_numpy()).all(axis=1)
        st, tr = st[ok], tr[ok]
        fit = st.index <= fit_end
        mu, sd = st[fit].mean(), st[fit].std().replace(0, 1)
        z = (st - mu) / sd
        xf.append(z[fit].to_numpy())
        xs.append(z[~fit].to_numpy())
        for k in yf:
            v = np.log(tr[k] + 1.0) if k == "gw" else tr[k]
            m, s = v[fit].mean(), v[fit].std()
            s = s if s > 0 else 1.0
            yf[k].append(((v[fit] - m) / s).to_numpy())
            ys[k].append(((v[~fit] - m) / s).to_numpy())
    X, Xs = np.vstack(xf), np.vstack(xs)
    X1 = np.hstack([X, np.ones((len(X), 1))])
    Xs1 = np.hstack([Xs, np.ones((len(Xs), 1))])
    out = {}
    for k in yf:
        y, yt = np.concatenate(yf[k]), np.concatenate(ys[k])
        if np.nanstd(y) == 0:
            out[k] = float("nan")
            continue
        w = np.linalg.solve(X1.T @ X1 + lam * len(X1) * np.eye(X1.shape[1]), X1.T @ y)
        pred = Xs1 @ w
        out[k] = float(1 - np.sum((yt - pred) ** 2) / np.sum((yt - yt.mean()) ** 2))
    return out


# ======================================================================================================================
# Missing forcing (existing experiment script)
# ======================================================================================================================
def missing_forcing(job, device, cfg, out_dir, n_train):
    d = special_dir(job, out_dir)
    d.mkdir(parents=True, exist_ok=True)
    script = HERE.parent / "persistent_gap_experiment.py"
    cmd = [sys.executable, str(script), "--out-dir", str(d), "--seeds"] + [str(s) for s in job["seeds"]]
    subprocess.run(cmd, check=True)
    cf = HERE.parent / "persistent_gap_counterfactual.py"
    if cf.is_file():
        subprocess.run([sys.executable, str(cf), str(d)], check=True)
    mark_done(d, {"seeds": job["seeds"]})

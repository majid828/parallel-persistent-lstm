"""Controlled missing-forcing experiment for persistent_gap_handling.

Synthetic basins with a known long hydrological memory (snow store and a slow groundwater store with residence times
of 150-900 days) are written in the CAMELS-US file format, so that they run through the normal NeuralHydrology data
pipeline. Forcing gaps of 1 to 120 days are then written into a copy of the data, and the parallel persistent LSTM is
trained and tested three ways, with the same seeds:

    reference   complete forcing                       (training and test)
    reset       forcing with gaps, persistent_gap_handling: reset   (the original rule)
    carry       forcing with gaps, persistent_gap_handling: carry   (memory kept across gaps)

Each trained model is then evaluated on the test period (7 water years, 365-day warm-up before it):

    E1  on the complete test forcing                       -> effect of the gaps on training
    E2  on the test forcing with gaps, with its own rule    -> whole pipeline (reset model with reset, carry with carry)
    E3  the reference model on the test forcing with gaps, once with each rule -> effect of the rule alone

Evaluation runs one 365-day window per batch (eval batch size 1), the most favourable setting for 'reset': with a
larger batch, a missing value would make every later prediction of the batch NaN. For every evaluation the daily
observations and simulations are saved, with the missing-forcing mask, training time per epoch and number of training
windows. Scoring is done separately, so that conditions are compared on the same days.

    python test/test_configs/persistent_gap_experiment.py --out-dir ~/gap_experiment --seeds 1 2 3

Runs on a CPU in minutes with the defaults (16 basins, 15 training years, hidden size 32, 15 epochs).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

GAP_LENGTHS = [1, 5, 10, 30, 60, 120]                  # days
GAP_WEIGHTS = [0.25, 0.2, 0.2, 0.15, 0.1, 0.1]
INPUTS = ["PRCP(mm/day)", "SRAD(W/m2)", "Tmax(C)", "Tmin(C)", "Vp(Pa)"]
STATICS = ["elev_mean", "slope_mean", "geol_porostiy", "area_gages2"]
DATA_START, DATA_END = "1980-01-01", "2009-12-31"
PERIODS = {"train_start_date": "01/10/1984", "train_end_date": "30/09/1999",
           "validation_start_date": "01/10/1999", "validation_end_date": "30/09/2002",
           "test_start_date": "01/10/2002", "test_end_date": "30/09/2009"}


# ----------------------------------------------------------------------------------------------------------------------
# Synthetic basins
# ----------------------------------------------------------------------------------------------------------------------
def _ar1(rng, n, rho, sd):
    e = rng.normal(0, sd * np.sqrt(1 - rho ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x


def simulate_basin(rng, dates: pd.DatetimeIndex, spinup_years: int = 5):
    """Daily forcing and discharge of one synthetic basin (snow + soil + slow groundwater store)."""
    n_spin = 365 * spinup_years
    n = len(dates) + n_spin
    doy = np.concatenate([np.tile(np.arange(1, 366), spinup_years), dates.dayofyear.to_numpy()])
    p = {
        "elev": rng.uniform(100, 3000), "amp": rng.uniform(6, 14), "tau_g": rng.uniform(150, 900),
        "smax": rng.uniform(80, 300), "ddf": rng.uniform(2, 5), "p_mean": rng.uniform(1.5, 5.0),
        "quick": rng.uniform(0.05, 0.3), "perc": rng.uniform(0.02, 0.08),
    }
    season = np.sin(2 * np.pi * (doy - 110) / 365.25)
    t_mean = rng.uniform(6, 16) - 0.0065 * (p["elev"] - 500) + p["amp"] * season + _ar1(rng, n, 0.8, 3.0)
    tmax = t_mean + rng.uniform(4, 7) + _ar1(rng, n, 0.5, 1.0)
    tmin = t_mean - rng.uniform(4, 7) + _ar1(rng, n, 0.5, 1.0)
    p_wet = np.clip(0.3 + 0.15 * np.sin(2 * np.pi * (doy - 20) / 365.25 + rng.uniform(0, 2 * np.pi)), 0.05, 0.9)
    wet = np.zeros(n, dtype=bool)
    for t in range(1, n):
        wet[t] = rng.random() < (p_wet[t] + 0.25 if wet[t - 1] else p_wet[t] - 0.05)
    prcp = np.where(wet, rng.gamma(0.8, p["p_mean"] / (0.8 * max(p_wet.mean(), 0.1)), n), 0.0)
    srad = np.clip(200 + 120 * np.sin(2 * np.pi * (doy - 80) / 365.25) - 60 * wet + _ar1(rng, n, 0.3, 20), 10, None)
    vp = 611 * np.exp(17.27 * tmin / (tmin + 237.3))

    swe, soil, gw = 0.0, p["smax"] / 2, p["tau_g"] * p["p_mean"] * 0.3
    q = np.empty(n)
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
    sl = slice(n_spin, n)
    forcing = pd.DataFrame({"PRCP(mm/day)": prcp[sl], "SRAD(W/m2)": srad[sl], "Tmax(C)": tmax[sl],
                            "Tmin(C)": tmin[sl], "Vp(Pa)": vp[sl]}, index=dates)
    attrs = {"elev_mean": p["elev"], "slope_mean": 100 * p["quick"], "geol_porostiy": p["tau_g"] / 3000,
             "area_gages2": rng.uniform(100, 2000)}
    return forcing, pd.Series(q[sl], index=dates), attrs, p


def write_camels(data_dir: Path, basins: dict):
    """Write the basins in the CAMELS-US layout that neuralhydrology's camels_us dataset reads."""
    (data_dir / "basin_mean_forcing" / "nldas" / "01").mkdir(parents=True, exist_ok=True)
    (data_dir / "usgs_streamflow" / "01").mkdir(parents=True, exist_ok=True)
    (data_dir / "camels_attributes_v2.0").mkdir(parents=True, exist_ok=True)
    topo, geol, name = [], [], []
    for basin, (forcing, q, attrs) in basins.items():
        area_m2 = int(attrs["area_gages2"] * 1e6)
        lines = ["40.0", f"{attrs['elev_mean']:.1f}", str(area_m2),
                 "Year Mnth Day Hr Dayl(s) " + " ".join(INPUTS[:2]) + " SWE(mm) " + " ".join(INPUTS[2:])]
        for d, row in forcing.iterrows():
            vals = [row[c] for c in INPUTS]
            fmt = lambda v: "nan" if np.isnan(v) else f"{v:.3f}"
            lines.append(f"{d.year} {d.month:02d} {d.day:02d} 12 43200.00 {fmt(vals[0])} {fmt(vals[1])} 0.00 "
                         f"{fmt(vals[2])} {fmt(vals[3])} {fmt(vals[4])}")
        (data_dir / "basin_mean_forcing" / "nldas" / "01" / f"{basin}_lump_nldas_forcing_leap.txt").write_text(
            "\n".join(lines) + "\n")
        cfs = q * area_m2 / (28316846.592 * 86400) * 1e6
        qlines = [f"{basin} {d.year} {d.month:02d} {d.day:02d} {v:.4f} A" for d, v in cfs.items()]
        (data_dir / "usgs_streamflow" / "01" / f"{basin}_streamflow_qc.txt").write_text("\n".join(qlines) + "\n")
        topo.append(f"{basin};40.0;-100.0;{attrs['elev_mean']:.3f};{attrs['slope_mean']:.4f};"
                    f"{attrs['area_gages2']:.3f};{attrs['area_gages2']:.3f}")
        geol.append(f"{basin};{attrs['geol_porostiy']:.5f};-14.0")
        name.append(f"{basin};01;synthetic {basin}")
    att = data_dir / "camels_attributes_v2.0"
    (att / "camels_topo.txt").write_text("gauge_id;gauge_lat;gauge_lon;elev_mean;slope_mean;area_gages2;"
                                         "area_geospa_fabric\n" + "\n".join(topo) + "\n")
    (att / "camels_geol.txt").write_text("gauge_id;geol_porostiy;geol_permeability\n" + "\n".join(geol) + "\n")
    (att / "camels_name.txt").write_text("gauge_id;huc_02;gauge_name\n" + "\n".join(name) + "\n")


def gap_mask(rng, dates: pd.DatetimeIndex, prob: float) -> np.ndarray:
    """True on missing days: in each water year, with probability `prob`, one gap of random length and position."""
    missing = np.zeros(len(dates), dtype=bool)
    for wy in range(dates[0].year, dates[-1].year + 1):
        idx = np.flatnonzero((dates >= f"{wy - 1}-10-01") & (dates <= f"{wy}-09-30"))
        if len(idx) < 200 or rng.random() >= prob:
            continue
        length = int(rng.choice(GAP_LENGTHS, p=GAP_WEIGHTS))
        start = int(rng.integers(0, len(idx) - length))
        missing[idx[start:start + length]] = True
    return missing


# ----------------------------------------------------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------------------------------------------------
def run_config(out_dir: Path, data_dir: Path, basin_file: Path, name: str, mode: str, seed: int, epochs: int,
               hidden: int) -> dict:
    return {
        "experiment_name": name, "run_dir": str(out_dir / "runs"), "data_dir": str(data_dir),
        "train_basin_file": str(basin_file), "validation_basin_file": str(basin_file),
        "test_basin_file": str(basin_file), **PERIODS,
        "dataset": "camels_us", "forcings": "nldas", "dynamic_inputs": INPUTS, "static_attributes": STATICS,
        "target_variables": ["QObs(mm/d)"], "model": "persistentlstm", "persistent_state": True,
        "persistent_gap_handling": mode, "training_strategy": "parallel", "parallel_persistent_n_basins": 8,
        "parallel_fill_partial_batches": True, "seq_length": 365, "predict_last_n": 365, "seq_stride": 365,
        "non_overlapping_sequences": True, "eval_warmup_steps": 365, "eval_warmup_from_preceding_period": True,
        "head": "regression", "output_activation": "linear", "hidden_size": hidden, "initial_forget_bias": 3,
        "output_dropout": 0.1, "optimizer": "Adam", "loss": "MSE", "nan_handling_method": "masked",
        "learning_rate": {0: 1e-3, int(epochs * 0.6): 5e-4, int(epochs * 0.8): 1e-4}, "batch_size": 8,
        "epochs": epochs, "clip_gradient_norm": 1, "validate_every": None, "metrics": ["NSE"],
        "log_interval": 1000, "log_tensorboard": False, "log_n_figures": 0, "save_weights_every": epochs,
        "num_workers": 0, "device": "cpu", "seed": seed,
    }


def train(cfg_dict: dict):
    from neuralhydrology.training.parallelpersistenttrainer import ParallelPersistentTrainer
    from neuralhydrology.utils.config import Config

    cfg = Config(cfg_dict)
    trainer = ParallelPersistentTrainer(cfg=cfg)
    trainer.initialize_training()
    n_windows = len(trainer.loader.dataset)
    t0 = time.perf_counter()
    trainer.train_and_validate()
    return cfg, n_windows, (time.perf_counter() - t0) / cfg.epochs


def evaluate(cfg, data_dir: Path, mode: str) -> pd.DataFrame:
    """Test-period predictions of the trained run, on the forcing in data_dir, with gap handling `mode`."""
    from neuralhydrology.evaluation import get_tester
    from neuralhydrology.utils.config import Config

    eval_cfg = Config(cfg.as_dict())
    eval_cfg.update_config({"data_dir": str(data_dir), "persistent_gap_handling": mode, "batch_size": 1})
    tester = get_tester(cfg=eval_cfg, run_dir=cfg.run_dir, period="test", init_model=True)
    results = tester.evaluate(epoch=cfg.epochs, save_results=False, metrics=["NSE"])
    rows = []
    for basin, res in results.items():
        xr = res["1D"]["xr"]
        rows.append(pd.DataFrame({"basin": basin, "date": pd.to_datetime(xr["datetime"].values),
                                  "obs": xr["QObs(mm/d)_obs"].values.reshape(-1),
                                  "sim": xr["QObs(mm/d)_sim"].values.reshape(-1)}))
    return pd.concat(rows, ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--n-basins", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--gap-prob", type=float, default=0.4,
                        help="probability that a water year contains one forcing gap (default 0.4)")
    parser.add_argument("--data-seed", type=int, default=2026)
    args = parser.parse_args(argv)

    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.data_seed)
    dates = pd.date_range(DATA_START, DATA_END, freq="D")
    basins, params, gaps = {}, {}, {}
    for i in range(args.n_basins):
        basin = f"9{i:07d}"
        forcing, q, attrs, p = simulate_basin(rng, dates)
        basins[basin] = (forcing, q, attrs)
        params[basin] = p
        gaps[basin] = gap_mask(rng, dates, args.gap_prob)

    complete_dir, gapped_dir = out / "data_complete", out / "data_gaps"
    for d in (complete_dir, gapped_dir):
        if d.exists():
            shutil.rmtree(d)
    write_camels(complete_dir, basins)
    write_camels(gapped_dir, {b: (f.mask(np.repeat(gaps[b][:, None], f.shape[1], axis=1)), q, a)
                              for b, (f, q, a) in basins.items()})
    basin_file = out / "basins.txt"
    basin_file.write_text("\n".join(basins) + "\n")
    pd.DataFrame({b: g for b, g in gaps.items()}, index=dates).to_csv(out / "missing_forcing.csv")
    pd.DataFrame(params).T.to_csv(out / "basin_parameters.csv")

    conditions = [("reference", complete_dir, "carry"), ("reset", gapped_dir, "reset"),
                  ("carry", gapped_dir, "carry")]
    summary, preds = [], []
    for seed in args.seeds:
        trained = {}
        for name, data_dir, mode in conditions:
            print(f"[{time.strftime('%H:%M:%S')}] training {name}, seed {seed} ...", flush=True)
            cfg, n_windows, sec = train(run_config(out, data_dir, basin_file, f"{name}_seed{seed}", mode, seed,
                                                   args.epochs, args.hidden))
            trained[name] = cfg
            summary.append({"condition": name, "seed": seed, "n_windows": n_windows, "sec_per_epoch": sec})
            print(f"    {n_windows} training windows, {sec:.2f} s per epoch", flush=True)
        evaluations = [("E1", name, complete_dir, "carry") for name in trained] + \
                      [("E2", "reset", gapped_dir, "reset"), ("E2", "carry", gapped_dir, "carry"),
                       ("E3", "reference", gapped_dir, "reset"), ("E3", "reference", gapped_dir, "carry")]
        for test_set, name, data_dir, mode in evaluations:
            preds.append(evaluate(trained[name], data_dir, mode).assign(
                test=test_set, model=name, eval_mode=mode, seed=seed))
    pd.concat(preds, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "runs.csv", index=False)
    (out / "settings.json").write_text(json.dumps(vars(args), default=str, indent=1))
    print(f"done: {out}")


if __name__ == "__main__":
    sys.exit(main())

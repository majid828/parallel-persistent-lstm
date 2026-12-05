#!/usr/bin/env python
"""
Train and test every run of the HESS technical note on parallel persistent-state LSTM training:

    FSSTS-LSTM  vs  MTS-LSTM  vs  parallel persistent-state LSTM

at daily and at hourly resolution, in gauged and in ungauged basins -- four tests:

    gauged daily, gauged hourly       all basins in training; scored on the test period (temporal split)
    ungauged daily, ungauged hourly   12-fold cross-validation over basins: train on 11 folds, score the held-out
                                      fold in the test period (out of sample in space and time, k = 12 as in
                                      Kratzert et al., 2019, WRR)

Every run is repeated with 3 random seeds (111, 222, 333); hess_note_make_results.py averages the predictions of the
3 seeds time step by time step before computing any metric. Runs: 5 models x 3 seeds = 15 gauged runs and
5 models x 12 folds x 3 seeds = 180 ungauged runs (MTS-LSTM gives the daily and the hourly predictions in one run).

Models run by default (one run each per seed and, for ungauged, per fold):

    fssts_daily          cudalstm, 365-d input, one prediction per window, random batches of 256
    fssts_hourly         cudalstm, 4320-h input (naive hourly LSTM of Gauch et al., 2021, HESS), 24 predictions per
                         window, one window per day
    mts                  mtslstm (Gauch et al., 2021): 365 daily + 336 hourly steps, daily and hourly outputs
    parallel_daily       persistentlstm, parallel strategy, windows of 365 d, one window of each of 8 basins
    parallel_hourly      persistentlstm, parallel strategy, windows of 438 h

Not run unless named with --models: homogeneous_daily and homogeneous_hourly (persistentlstm, homogeneous strategy,
8 consecutive windows of one basin per batch).

Data: the hourly CAMELS-US data set of Gauch et al. (2021): hourly NLDAS-2 forcing (11 variables) and USGS discharge
(mm/h, UTC) in <data-dir>/hourly/usgs-streamflow-nldas_hourly.nc, plus the CAMELS attribute files. Daily data are the
daily means of the same hourly series (NeuralHydrology resamples them), so every model sees the same forcing and
discharge. Static attributes: the 27 CAMELS attributes of Kratzert et al. (2019, HESS).

Periods (Gauch et al., 2021, trimmed to whole windows): training 4 Oct 1990 - 30 Sep 2003 (13 x 365 d), validation
1 Oct 2003 - 28 Sep 2008 (5 x 365 d), test 1 Oct 2008 - 28 Sep 2018 (10 x 365 d). The hourly window of 438 h divides
365 d exactly (20 windows), so the persistent-state models use complete windows at both resolutions and every model is
trained and scored on exactly the same days.

All models: one LSTM layer of 256 units, output dropout 0.4, forget-gate bias 3, Adam, MSE loss, gradient clipping at 1,
30 epochs, learning rate 1e-3, 1e-4 from epoch 12, 7e-5 from epoch 15. Missing forcing in the persistent-state models:
persistent_gap_handling 'carry' (the step is skipped, the state is kept).

Requirements
  * This repository (majid828/parallel-persistent-lstm, branch parallel-training), either installed in the Python that
    runs this file or put first on its path:  cd <this repository> && PYTHONPATH=$PWD python test/test_configs/...
  * CAMELS-US attributes (<data-dir>/camels_attributes_v2.0) and the hourly NetCDF file of Gauch et al. (2021).

Usage
  PYTHONPATH=$PWD python test/test_configs/hess_note_run_experiments.py --data-dir /mnt/disk1/CAMELS_US \\
      --out-dir ~/hess_note --gpus 0 1 --check-only            # write configs, check code, configs and data
  ... --experiments gauged                                     # only the gauged runs
  ... --experiments ungauged --folds 1 2 3 --seeds 111         # part of the ungauged runs
  ... --models parallel_daily fssts_daily                      # only some models
  PYTHONPATH=$PWD python test/test_configs/hess_note_make_results.py --out-dir ~/hess_note   # afterwards

  Quick check on a few basins (a new --out-dir; same models, settings, periods and seeds):
  PYTHONPATH=$PWD python test/test_configs/hess_note_run_experiments.py --data-dir /mnt/disk1/CAMELS_US \\
      --out-dir ~/hess_note_20basins --n-basins 20 --n-folds 5 --gpus 0 1 --check-only

The basins are every basin of the hourly NetCDF file (or of --basin-file, the first time) that has all 27 static
attributes, or with --n-basins a random subset of these drawn with a fixed seed; the basins without complete data are
listed in <out-dir>/basin_lists/basins_left_out.txt. The folds (12, or --n-folds) are drawn once, with a fixed random
seed, and stored in <out-dir>/basin_lists/folds.csv; later calls reuse the basins and the folds.

Running the same command again continues where it stopped: complete runs are kept, runs that are trained but not
tested are only tested, every other run is trained and tested again. Each run's console output is saved in
<out-dir>/logs/<run name>.log. Use tmux or screen on a remote machine.
"""
import argparse
import copy
import datetime as dt
import math
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

# =====================================================================================================================
# The experiments
# =====================================================================================================================

SEEDS = [111, 222, 333]
EXPERIMENT_SEEDS = {"gauged": [111, 222, 333], "ungauged": [111, 222, 333]}
EXPERIMENTS = ["gauged", "ungauged"]
FOLD_SEED = 20261205
SUBSET_SEED = 20261206    # --n-basins: random subset of the basins, reproducible

DYNAMIC_INPUTS = ["convective_fraction", "longwave_radiation", "potential_energy", "potential_evaporation", "pressure",
                  "shortwave_radiation", "specific_humidity", "temperature", "total_precipitation", "wind_u", "wind_v"]
STATIC_ATTRIBUTES = ["p_mean", "pet_mean", "p_seasonality", "frac_snow", "aridity", "high_prec_freq", "high_prec_dur",
                     "low_prec_freq", "low_prec_dur", "elev_mean", "slope_mean", "area_gages2", "frac_forest",
                     "lai_max", "lai_diff", "gvf_max", "gvf_diff", "soil_depth_pelletier", "soil_depth_statsgo",
                     "soil_porosity", "soil_conductivity", "max_water_content", "sand_frac", "silt_frac", "clay_frac",
                     "carbonate_rocks_frac", "geol_permeability"]
TARGET = "qobs_mm_per_hour"

# Everything that depends on the record length. SMOKE (option --smoke-test) is a tiny version for the repository's
# 4-basin test data (2000-2002); it only checks that the scripts work.
SETUP = {
    "periods": {"train_start_date": "04/10/1990", "train_end_date": "30/09/2003",
                "validation_start_date": "01/10/2003", "validation_end_date": "28/09/2008",
                "test_start_date": "01/10/2008", "test_end_date": "28/09/2018"},
    "window_daily": 365,          # persistent-state window, days
    "window_hourly": 438,         # persistent-state window, hours (365 d = 20 x 438 h)
    "warmup_daily": 365,          # persistent-state evaluation warm-up, days (multiple of window_daily)
    "warmup_hourly": 8760,        # ... hours (multiple of window_hourly)
    "fssts_daily_seq": 365,
    "fssts_hourly_seq": 4320,
    "mts_seq": {"1D": 365, "1h": 336},
    "hidden_size": 256,
    "epochs": 30,
    "n_folds": 12,
    "num_workers": 8,
    "validate_every": 10,
    "validate_n_random_basins": 50,
}
SMOKE = copy.deepcopy(SETUP)
SMOKE.update({
    "periods": {"train_start_date": "11/01/2000", "train_end_date": "05/11/2000",          # 10 x 30 d
                "validation_start_date": "06/11/2000", "validation_end_date": "04/04/2001",  # 5 x 30 d
                "test_start_date": "05/04/2001", "test_end_date": "29/01/2002"},            # 10 x 30 d
    "window_daily": 30, "window_hourly": 48, "warmup_daily": 30, "warmup_hourly": 720,
    "fssts_daily_seq": 10, "fssts_hourly_seq": 96, "mts_seq": {"1D": 10, "1h": 48},
    # with 2 training basins some of the 27 attributes have the same value in both (zero variance): use a few that
    # differ between the 4 test basins
    "static_attributes": ["p_mean", "pet_mean", "aridity", "elev_mean", "slope_mean", "area_gages2"],
    "hidden_size": 8, "epochs": 1, "n_folds": 2, "num_workers": 0, "validate_every": 1, "validate_n_random_basins": 2,
})

MODEL_ORDER = ["fssts_daily", "homogeneous_daily", "parallel_daily", "fssts_hourly", "homogeneous_hourly",
               "parallel_hourly", "mts"]
MODELS = {
    "fssts_daily": {"label": "FSSTS-LSTM", "resolutions": ["1D"]},
    "fssts_hourly": {"label": "FSSTS-LSTM", "resolutions": ["1h"]},
    "mts": {"label": "MTS-LSTM", "resolutions": ["1D", "1h"]},
    "homogeneous_daily": {"label": "Persistent (homogeneous)", "resolutions": ["1D"]},
    "homogeneous_hourly": {"label": "Persistent (homogeneous)", "resolutions": ["1h"]},
    "parallel_daily": {"label": "Persistent (parallel)", "resolutions": ["1D"]},
    "parallel_hourly": {"label": "Persistent (parallel)", "resolutions": ["1h"]},
}
BATCH_SIZE = 256              # FSSTS-LSTM and MTS-LSTM: samples per batch
PERSISTENT_BATCH = 8          # homogeneous: consecutive windows of one basin; parallel: basins per batch
# the five models of the note; the homogeneous runs are kept only for an optional comparison (--models)
DEFAULT_MODELS = ["fssts_daily", "parallel_daily", "fssts_hourly", "parallel_hourly", "mts"]

COMMON_SETTINGS = {
    "dataset": "hourly_camels_us",
    "forcings": ["nldas_hourly"],
    "dynamic_inputs": DYNAMIC_INPUTS,
    "target_variables": [TARGET],
    "static_attributes": STATIC_ATTRIBUTES,
    "head": "regression",
    "output_activation": "linear",
    "initial_forget_bias": 3,
    "output_dropout": 0.4,
    "nan_handling_method": "masked",
    "optimizer": "Adam",
    "loss": "MSE",
    "clip_gradient_norm": 1,
    "cache_validation_data": True,
    "save_validation_results": False,
    "metrics": ["NSE", "KGE"],
    "log_interval": 50,
    "log_tensorboard": False,
    "log_n_figures": 0,
}


def learning_rate(epochs: int) -> dict:
    """1e-3, then 1e-4 from 40 % and 7e-5 from 50 % of training (epochs 12 and 15 of 30)."""
    if epochs < 3:
        return {0: 0.001}
    return {0: 0.001, round(12 * epochs / 30): 0.0001, round(15 * epochs / 30): 0.00007}


def model_settings(model: str, setup: dict = None) -> dict:
    """The model-specific NeuralHydrology settings."""
    s = setup or SETUP
    if model == "fssts_daily":
        return {"model": "cudalstm", "use_frequencies": ["1D"], "seq_length": {"1D": s["fssts_daily_seq"]},
                "predict_last_n": {"1D": 1}, "batch_size": BATCH_SIZE}
    if model == "fssts_hourly":
        return {"model": "cudalstm", "use_frequencies": ["1h"], "seq_length": {"1h": s["fssts_hourly_seq"]},
                "predict_last_n": {"1h": 24}, "seq_stride": 24, "batch_size": BATCH_SIZE}
    if model == "mts":
        return {"model": "mtslstm", "use_frequencies": ["1D", "1h"], "seq_length": dict(s["mts_seq"]),
                "predict_last_n": {"1D": 1, "1h": 24}, "batch_size": BATCH_SIZE,
                "hidden_size": {"1D": s["hidden_size"], "1h": s["hidden_size"]},
                "regularization": ["tie_frequencies"], "transfer_mtslstm_states": {"h": "linear", "c": "linear"},
                "shared_mtslstm": False}
    strategy, resolution = model.split("_")
    daily = resolution == "daily"
    window = s["window_daily"] if daily else s["window_hourly"]
    freq = "1D" if daily else "1h"
    cfg = {"model": "persistentlstm", "persistent_state": True, "training_strategy": strategy,
           "use_frequencies": [freq], "seq_length": {freq: window}, "predict_last_n": {freq: window},
           "non_overlapping_sequences": True, "seq_stride": window,
           "eval_warmup_steps": s["warmup_daily"] if daily else s["warmup_hourly"],
           "eval_warmup_from_preceding_period": True, "persistent_gap_handling": "carry",
           "batch_size": PERSISTENT_BATCH}
    if strategy == "parallel":
        cfg.update({"parallel_persistent_n_basins": PERSISTENT_BATCH, "parallel_fill_partial_batches": True})
    return cfg


def model_config(model: str, setup: dict = None) -> dict:
    """The model's NeuralHydrology settings (everything except paths, names, seed and device)."""
    s = setup or SETUP
    cfg = dict(s["periods"])
    cfg.update(COMMON_SETTINGS)
    cfg["hidden_size"] = s["hidden_size"]
    cfg["static_attributes"] = list(s.get("static_attributes", STATIC_ATTRIBUTES))
    cfg.update(model_settings(model, s))
    cfg["epochs"] = s["epochs"]
    cfg["learning_rate"] = learning_rate(s["epochs"])
    cfg["save_weights_every"] = 5 if s["epochs"] % 5 == 0 else 1
    cfg["validate_every"] = min(s["validate_every"], s["epochs"])
    cfg["validate_n_random_basins"] = s["validate_n_random_basins"]
    cfg["num_workers"] = s["num_workers"]
    return cfg


# =====================================================================================================================
# Runs, names and basin lists
# =====================================================================================================================

def run_name(experiment: str, fold, model: str, seed: int) -> str:
    prefix = experiment if fold is None else f"{experiment}_fold{int(fold):02d}"
    return f"{prefix}__{model}__seed{seed}"


def all_runs(experiments, models, seeds=None, folds=None, setup: dict = None):
    """(experiment, fold, model, seed) of every selected run."""
    s = setup or SETUP
    for experiment in experiments:
        exp_seeds = [x for x in EXPERIMENT_SEEDS[experiment] if not seeds or x in seeds]
        exp_folds = [None] if experiment == "gauged" else \
            [k for k in range(1, s["n_folds"] + 1) if not folds or k in folds]
        for fold in exp_folds:
            for model in MODEL_ORDER:
                if model not in models:
                    continue
                for seed in exp_seeds:
                    yield experiment, fold, model, seed


def basin_dir(out_dir: Path) -> Path:
    return out_dir / "basin_lists"


def basin_files(out_dir: Path, experiment: str, fold):
    """(training basin file, test basin file) of a run."""
    d = basin_dir(out_dir)
    if experiment == "gauged":
        return d / "all_basins.txt", d / "all_basins.txt"
    return d / f"fold{int(fold):02d}_train.txt", d / f"fold{int(fold):02d}_test.txt"


def read_basin_file(path: Path) -> list:
    basins = []
    for line in Path(path).read_text().split():
        basin = line.strip().zfill(8)
        if basin and basin not in basins:
            basins.append(basin)
    return basins


def read_folds(out_dir: Path) -> dict:
    """basin -> fold (1..k) from <out-dir>/basin_lists/folds.csv, or {} if not written yet."""
    path = basin_dir(out_dir) / "folds.csv"
    if not path.is_file():
        return {}
    folds = {}
    for line in path.read_text().splitlines()[1:]:
        if line.strip():
            basin, fold = line.split(",")
            folds[basin.strip().zfill(8)] = int(fold)
    return folds


def stored_n_folds(out_dir: Path):
    """Number of ungauged folds stored in <out-dir>/basin_lists/folds.csv, or None if not written yet."""
    folds = read_folds(out_dir)
    return max(folds.values()) if folds else None


def make_folds(basins: list, n_folds: int, seed: int = FOLD_SEED) -> dict:
    """Random partition of the basins into n_folds folds of (almost) equal size, reproducible from the seed."""
    order = sorted(basins)
    random.Random(seed).shuffle(order)
    return {b: i % n_folds + 1 for i, b in enumerate(order)}


def _open_hourly_netcdf_without_text(data_dir, forcings):
    """NeuralHydrology's load_hourly_us_netcdf without the unused text variable 'qualifiers': newer xarray versions
    turn it into one array of about 184 GB for the full 516-basin file. Forcing and discharge are unchanged."""
    import xarray
    path = Path(data_dir) / "hourly" / f"usgs-streamflow-{forcings}.nc"
    if not path.is_file():
        raise FileNotFoundError(f"No NetCDF file for hourly streamflow and {forcings} at {path}.")
    return xarray.open_dataset(path, drop_variables=["qualifiers"])


def static_attribute_table(data_dir: Path):
    """The 27 static attributes for every CAMELS basin, read from the same files as NeuralHydrology."""
    import pandas as pd
    frames = []
    for path in sorted((data_dir / "camels_attributes_v2.0").glob("camels_*.txt")):
        df = pd.read_csv(path, sep=";", header=0, dtype={"gauge_id": str})
        frames.append(df.set_index(df.pop("gauge_id").str.zfill(8)))
    table = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    missing = [a for a in STATIC_ATTRIBUTES if a not in table.columns]
    return table.reindex(columns=STATIC_ATTRIBUTES), missing


def basin_problems(data_dir: Path, basins: list) -> dict:
    """{basin: [problems]} for basins without data in the hourly NetCDF file or without a static attribute value
    ('*' for a problem with the data set itself)."""
    import pandas as pd
    attributes, missing_columns = static_attribute_table(data_dir)
    if missing_columns or attributes.empty:
        return {"*": [f"the CAMELS attribute files in {data_dir / 'camels_attributes_v2.0'} lack {missing_columns}"]}
    try:
        ds = _open_hourly_netcdf_without_text(data_dir, "nldas_hourly")
    except FileNotFoundError as err:
        return {"*": [str(err)]}
    in_nc = {str(b).zfill(8) for b in ds["basin"].values}
    lacking = [v for v in DYNAMIC_INPUTS + [TARGET] if v not in ds.data_vars]
    ds.close()
    if lacking:
        return {"*": [f"the hourly NetCDF file has no variable {lacking}"]}
    problems = {}
    for basin in basins:
        found = []
        if basin not in in_nc:
            found.append("not in the hourly NetCDF file")
        if basin not in attributes.index:
            found.append("not in the CAMELS attribute files")
        else:
            empty = [a for a, v in attributes.loc[basin].items() if pd.isna(v)]
            if empty:
                found.append(f"no value for static attribute {', '.join(empty)}")
        if found:
            problems[basin] = found
    return problems


def set_basins(out_dir: Path, data_dir: Path, basin_file, n_folds: int, n_basins: int = None):
    """All basins and folds: stored in <out-dir>/basin_lists the first time and reused afterwards. With n_basins, a
    random subset of that many of the basins with complete data (seed SUBSET_SEED). n_folds is used only when the
    folds are drawn; afterwards the stored folds decide. Returns (basins, left out {basin: problems},
    folds {basin: fold})."""
    d = basin_dir(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    stored = d / "all_basins.txt"
    if stored.is_file():
        basins = read_basin_file(stored)
        if basin_file is not None and set(read_basin_file(Path(basin_file).expanduser())) - set(basins) - \
                set(_left_out_ids(d)):
            sys.exit(f"--basin-file lists basins that {stored} does not hold. Use a new --out-dir for another basin "
                     f"set.")
        if n_basins is not None and n_basins != len(basins):
            sys.exit(f"{stored} holds {len(basins)} basins, not --n-basins {n_basins}. Use a new --out-dir for another "
                     f"basin set.")
        left_out = {}
    else:
        if basin_file is not None:
            candidates = read_basin_file(Path(basin_file).expanduser())
        else:
            ds = _open_hourly_netcdf_without_text(data_dir, "nldas_hourly")
            candidates = sorted(str(b).zfill(8) for b in ds["basin"].values)
            ds.close()
        problems = basin_problems(data_dir, candidates)
        if "*" in problems:
            sys.exit(problems["*"][0])
        left_out = problems
        basins = [b for b in candidates if b not in left_out]
        if not basins:
            sys.exit("No basin has the data the runs need.")
        if n_basins is not None:
            if not 1 <= n_basins <= len(basins):
                sys.exit(f"--n-basins must be between 1 and {len(basins)} (the basins with complete data).")
            n_eligible = len(basins)
            basins = sorted(random.Random(SUBSET_SEED).sample(sorted(basins), n_basins))
            (d / "subset.txt").write_text(f"random subset of {n_basins} of the {n_eligible} basins with complete data "
                                          f"(seed {SUBSET_SEED})\n")
        stored.write_text("\n".join(basins) + "\n")
        (d / "basins_left_out.txt").write_text("".join(f"{b}: {'; '.join(p)}\n" for b, p in left_out.items()))
    folds = read_folds(out_dir)
    if not folds:
        if not 2 <= n_folds <= len(basins):
            sys.exit(f"The number of ungauged folds must be between 2 and {len(basins)} (the number of basins).")
        folds = make_folds(basins, n_folds)
        (d / "folds.csv").write_text("basin,fold\n" + "".join(f"{b},{folds[b]}\n" for b in basins))
    if set(folds) != set(basins):
        sys.exit(f"{d / 'folds.csv'} does not match {stored}. Use a new --out-dir.")
    n_folds = max(folds.values())
    for k in range(1, n_folds + 1):
        test = [b for b in basins if folds[b] == k]
        train = [b for b in basins if folds[b] != k]
        (d / f"fold{k:02d}_test.txt").write_text("\n".join(test) + "\n")
        (d / f"fold{k:02d}_train.txt").write_text("\n".join(train) + "\n")
    return basins, left_out, folds


def _left_out_ids(d: Path) -> list:
    path = d / "basins_left_out.txt"
    return [line.split(":")[0].strip() for line in path.read_text().splitlines() if line.strip()] \
        if path.is_file() else []


def full_config(experiment: str, fold, model: str, seed: int, out_dir: Path, data_dir: Path,
                setup: dict = None) -> dict:
    """The complete NeuralHydrology config of one run. Validation uses the training basins (never the held-out
    fold)."""
    train_file, test_file = basin_files(out_dir, experiment, fold)
    cfg = {
        "experiment_name": run_name(experiment, fold, model, seed),
        "seed": int(seed),
        "run_dir": str(out_dir / "runs"),
        "train_basin_file": str(train_file),
        "validation_basin_file": str(train_file),
        "test_basin_file": str(test_file),
        "data_dir": str(data_dir),
    }
    cfg.update(model_config(model, setup))
    return cfg


# =====================================================================================================================
# Cost estimate
# =====================================================================================================================

def _days(start: str, end: str) -> int:
    parse = lambda s: dt.datetime.strptime(s, "%d/%m/%Y")  # noqa: E731
    return (parse(end) - parse(start)).days + 1


def cost(model: str, n_basins: int, setup: dict = None):
    """(optimizer updates per epoch, LSTM steps run in sequence per update) -- approximate; their product ranks the
    models by training time on one GPU."""
    s = setup or SETUP
    n_days = _days(s["periods"]["train_start_date"], s["periods"]["train_end_date"])
    if model == "fssts_daily":
        return math.ceil(n_basins * n_days / BATCH_SIZE), s["fssts_daily_seq"]
    if model == "fssts_hourly":
        return math.ceil(n_basins * n_days / BATCH_SIZE), s["fssts_hourly_seq"]
    if model == "mts":
        return math.ceil(n_basins * n_days / BATCH_SIZE), s["mts_seq"]["1D"] + s["mts_seq"]["1h"]
    strategy, resolution = model.split("_")
    window = s["window_daily"] if resolution == "daily" else s["window_hourly"]
    steps = n_days if resolution == "daily" else 24 * n_days
    n_windows = steps // window
    if strategy == "homogeneous":
        return n_basins * math.ceil(n_windows / PERSISTENT_BATCH), PERSISTENT_BATCH * window
    return math.ceil(n_basins * n_windows / PERSISTENT_BATCH), window


def parallel_state_age(n_basins: int, n_windows: int, seed: int = SEEDS[0]):
    """Optimizer updates between a basin's consecutive windows in one epoch of the parallel sampler (mean, max): how
    many updates older than the current weights a carried state is. Uses the repository's own sampler on n_basins
    basins with n_windows complete windows each."""
    import numpy as np
    from neuralhydrology.training.parallel_sampler import ParallelBasinBatchSampler
    step = np.timedelta64(1, "D")
    t0 = np.datetime64("2000-01-01", "ns")
    items, owner, idx = {}, {}, 0
    for b in range(n_basins):
        items[b] = []
        for k in range(n_windows):
            start = t0 + k * 10 * step
            items[b].append((idx, start, start + 9 * step))
            owner[idx] = (b, k)
            idx += 1
    sampler = ParallelBasinBatchSampler(items, n_basins_per_batch=PERSISTENT_BATCH, step=step,
                                        fill_partial_batches=True, seed=seed)
    sampler.set_epoch(1)
    position = {i: t for t, batch in enumerate(sampler) for i in batch}
    by_basin = {}
    for i, (b, k) in owner.items():
        by_basin.setdefault(b, {})[k] = position[i]
    gaps = [d[k] - d[k - 1] for d in by_basin.values() for k in range(1, n_windows)]
    return (float(np.mean(gaps)), int(np.max(gaps))) if gaps else (float("nan"), 0)


# =====================================================================================================================
# Finding complete runs (also used by hess_note_make_results.py)
# =====================================================================================================================

COMPARE_IGNORE = {"run_dir", "device", "data_dir", "train_basin_file", "validation_basin_file", "test_basin_file",
                  "num_workers"}


def run_dirs_of(runs_dir: Path, name: str):
    """Run folders of one experiment name (NeuralHydrology appends _DDMM_HHMMSS), newest first."""
    pattern = re.compile(rf"^{re.escape(name)}_\d{{4}}_\d{{6}}$")
    found = [p for p in runs_dir.glob(f"{name}_*") if p.is_dir() and pattern.match(p.name)]
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def _basin_set(path) -> set:
    return {b.strip().zfill(8) for b in Path(path).read_text().split() if b.strip()}


def check_run(run_dir: Path, experiment: str, fold, model: str, seed: int, out_dir: Path, setup: dict = None):
    """State of one run folder: ("complete", ""), ("trained", why) or ("incomplete", why)."""
    from neuralhydrology.utils.config import Config
    if not (run_dir / "config.yml").is_file():
        return "incomplete", "no config.yml (training did not start)"
    expected = Config(dict(model_config(model, setup), experiment_name=run_name(experiment, fold, model, seed),
                           seed=int(seed))).as_dict()
    actual = Config(run_dir / "config.yml").as_dict()
    differing = [k for k in expected if k not in COMPARE_IGNORE and actual.get(k) != expected[k]]
    if differing:
        return "incomplete", f"different settings: {', '.join(differing)}"
    train_file, test_file = basin_files(out_dir, experiment, fold)
    wanted_train, wanted_test = _basin_set(train_file), _basin_set(test_file)
    run_train = actual.get("train_basin_file")
    if run_train is None or not Path(run_train).is_file() or _basin_set(run_train) != wanted_train:
        return "incomplete", "trained on other basins (or its basin list file is gone)"
    epoch = expected["epochs"]
    if not (run_dir / f"model_epoch{epoch:03d}.pt").is_file():
        done = sorted(run_dir.glob("model_epoch*.pt"))
        return "incomplete", f"not trained to epoch {epoch} (last weights: {done[-1].name if done else 'none'})"
    test_dir = run_dir / "test" / f"model_epoch{epoch:03d}"
    if not (test_dir / "test_results.p").is_file():
        return "trained", "trained but not tested"
    metrics_file = test_dir / "test_metrics.csv"
    if metrics_file.is_file():
        with metrics_file.open() as fp:
            tested = {line.split(",")[0].strip().zfill(8) for line in fp.readlines()[1:] if line.strip()}
    else:
        import pickle
        with (test_dir / "test_results.p").open("rb") as fp:
            tested = set(pickle.load(fp))
    if not tested or not tested <= wanted_test:
        return "incomplete", f"tested basins differ (extra {sorted(tested - wanted_test)})" if tested else \
            "no basin tested"
    return "complete", ""


def find_complete_run(runs_dir: Path, experiment: str, fold, model: str, seed: int, out_dir: Path,
                      setup: dict = None):
    reason = "never started"
    for run_dir in run_dirs_of(runs_dir, run_name(experiment, fold, model, seed)):
        state, why = check_run(run_dir, experiment, fold, model, seed, out_dir, setup)
        if state == "complete":
            return run_dir, ""
        if reason == "never started":
            reason = f"{run_dir.name}: {why}"
    return None, reason


def find_trained_run(runs_dir: Path, experiment: str, fold, model: str, seed: int, out_dir: Path,
                     setup: dict = None):
    for run_dir in run_dirs_of(runs_dir, run_name(experiment, fold, model, seed)):
        if check_run(run_dir, experiment, fold, model, seed, out_dir, setup)[0] == "trained":
            return run_dir
    return None


# =====================================================================================================================
# Writing configs and checking code and configs
# =====================================================================================================================

def config_path(out_dir: Path, experiment: str, fold, model: str, seed: int) -> Path:
    return out_dir / "configs" / f"{run_name(experiment, fold, model, seed)}.yml"


def write_configs(out_dir: Path, data_dir: Path, runs, setup: dict = None) -> dict:
    from ruamel.yaml import YAML
    yaml = YAML()
    yaml.width = 4096
    paths = {}
    for run in runs:
        experiment, fold, model, seed = run
        path = config_path(out_dir, experiment, fold, model, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fp:
            yaml.dump(full_config(experiment, fold, model, seed, out_dir, data_dir, setup), fp)
        paths[run] = path
    return paths


def code_info() -> dict:
    import neuralhydrology
    pkg = Path(neuralhydrology.__file__).resolve().parent
    info = {"package": str(pkg), "commit": None, "branch": None, "changed_code_files": [],
            "has_parallel": (pkg / "training" / "parallelpersistenttrainer.py").is_file()}
    try:
        info["commit"] = subprocess.check_output(["git", "-C", str(pkg.parent), "rev-parse", "HEAD"], text=True,
                                                 stderr=subprocess.DEVNULL).strip()
        info["branch"] = subprocess.check_output(["git", "-C", str(pkg.parent), "rev-parse", "--abbrev-ref", "HEAD"],
                                                 text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "-C", str(pkg.parent), "status", "--porcelain", "--",
                                          "neuralhydrology"], text=True, stderr=subprocess.DEVNULL)
        info["changed_code_files"] = [line[3:] for line in status.splitlines() if line.strip()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return info


def write_environment(out_dir: Path, code: dict):
    lines = [f"date: {dt.datetime.now():%Y-%m-%d %H:%M:%S}", f"host: {platform.node()}",
             f"python: {sys.version.split()[0]}", f"neuralhydrology: {code['package']}",
             f"commit: {code['commit']} (branch {code['branch']})",
             f"changed code files: {code['changed_code_files'] or 'none'}"]
    for name in ["torch", "numpy", "pandas", "xarray", "scipy"]:
        try:
            lines.append(f"{name}: {__import__(name).__version__}")
        except ImportError:
            lines.append(f"{name}: not installed")
    try:
        import torch
        lines.append(f"cuda: {torch.version.cuda}")
        lines += [f"gpu {i}: {torch.cuda.get_device_name(i)}" for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001 - information only
        pass
    (out_dir / "environment.txt").write_text("\n".join(lines) + "\n")
    return lines


def check_configs(paths: dict) -> list:
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.persistentutils import uses_persistent_state, validate_persistent_config
    problems = []
    for run, path in paths.items():
        try:
            cfg = Config(path)
            validate_persistent_config(cfg)
            if cfg.model.lower() == "persistentlstm" and not uses_persistent_state(cfg):
                problems.append(f"{path.name}: persistentlstm would not use persistent-state training")
        except Exception as err:  # noqa: BLE001 - report every config
            problems.append(f"{path}: {type(err).__name__}: {err}")
    return problems


# =====================================================================================================================
# Running
# =====================================================================================================================

def _worker(config_path: Path, gpu: int, trained_run_dir: Path = None):
    """One run, in its own process: train, then test the last epoch on the test period (only test if trained)."""
    from neuralhydrology.datasetzoo import hourlycamelsus
    from neuralhydrology.nh_run import eval_run, start_run
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.logging_utils import setup_logging

    hourlycamelsus.load_hourly_us_netcdf = _open_hourly_netcdf_without_text
    stamp = lambda: f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}]"  # noqa: E731
    if trained_run_dir is not None:
        setup_logging(str(trained_run_dir / "output.log"))
        print(f"{stamp()} testing {trained_run_dir} (already trained)", flush=True)
        eval_run(run_dir=trained_run_dir, period="test", epoch=None, gpu=gpu)
        print(f"{stamp()} finished {trained_run_dir}", flush=True)
        return
    cfg = Config(config_path)
    started = time.time() - 1
    print(f"{stamp()} training {cfg.experiment_name} on {'cpu' if gpu < 0 else f'cuda:{gpu}'}", flush=True)
    start_run(config_file=config_path, gpu=gpu)
    new = [p for p in run_dirs_of(Path(cfg.run_dir), cfg.experiment_name) if p.stat().st_mtime >= started]
    if not new:
        raise RuntimeError("training finished but its run folder was not found")
    print(f"{stamp()} testing {new[0]}", flush=True)
    eval_run(run_dir=new[0], period="test", epoch=None, gpu=gpu)
    print(f"{stamp()} finished {new[0]}", flush=True)


def run_jobs(jobs, gpus, runs_per_gpu, out_dir: Path, n_basins: int, setup: dict = None, smoke: bool = False):
    """Run the jobs on the GPUs, runs_per_gpu at a time on each, most expensive first; return the failed ones."""
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "runs"

    def job_cost(job):
        updates, steps = cost(job[2], n_basins, setup)
        return 0 if job[5] else updates * steps

    queue = sorted(jobs, key=lambda j: -job_cost(j))
    free = [g for g in gpus for _ in range(runs_per_gpu)]
    running, failed, n_done, n_total = {}, [], 0, len(queue)
    stamp = lambda: f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"  # noqa: E731
    try:
        while queue or running:
            while queue and free:
                experiment, fold, model, seed, cfg_path, trained = queue.pop(0)
                gpu = free.pop(0)
                name = run_name(experiment, fold, model, seed)
                log = (logs_dir / f"{name}.log").open("a")
                cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", str(cfg_path), str(gpu)]
                if trained:
                    cmd.append(str(trained))
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                running[proc] = (experiment, fold, model, seed, gpu, log, time.time())
                print(f"[{stamp()}] {'test' if trained else 'start':8s} {name} on "
                      f"{'cpu' if gpu < 0 else f'GPU {gpu}'}", flush=True)
            time.sleep(2 if smoke else 15)
            for proc in [p for p in running if p.poll() is not None]:
                experiment, fold, model, seed, gpu, log, t0 = running.pop(proc)
                log.close()
                free.append(gpu)
                n_done += 1
                name = run_name(experiment, fold, model, seed)
                run_dir, reason = find_complete_run(runs_dir, experiment, fold, model, seed, out_dir, setup)
                minutes = (time.time() - t0) / 60
                if run_dir is not None:
                    print(f"[{stamp()}] complete {name} ({minutes:.0f} min) [{n_done}/{n_total}]", flush=True)
                else:
                    failed.append((name, reason))
                    print(f"[{stamp()}] FAILED   {name} ({minutes:.0f} min) [{n_done}/{n_total}]: {reason}; "
                          f"see {logs_dir / (name + '.log')}", flush=True)
    except KeyboardInterrupt:
        print(f"\n[{stamp()}] stopping the {len(running)} running run(s) ...", flush=True)
        for proc in running:
            proc.terminate()
        for proc in running:
            proc.wait()
        raise
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("/mnt/disk1/CAMELS_US"),
                        help="CAMELS-US folder with camels_attributes_v2.0 and hourly/ (default /mnt/disk1/CAMELS_US)")
    parser.add_argument("--out-dir", type=Path, default=Path("hess_note"),
                        help="where configs, runs, logs and results go (default ./hess_note)")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0], help="GPU ids; -1 = CPU (default 0)")
    parser.add_argument("--runs-per-gpu", type=int, default=1, help="runs at the same time on each GPU (default 1)")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=DEFAULT_MODELS,
                        help=f"default: {' '.join(DEFAULT_MODELS)}")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS,
                        help="default: 111 222 333 (both experiments)")
    parser.add_argument("--folds", type=int, nargs="+", help="ungauged folds to run (default: all)")
    parser.add_argument("--basin-file", type=Path, default=None,
                        help="basins to use (first call only; default: every basin of the hourly NetCDF file)")
    parser.add_argument("--n-basins", type=int, default=None,
                        help="use a random subset of this many basins (first call only; drawn with a fixed seed from "
                             "the basins with complete data)")
    parser.add_argument("--n-folds", type=int, default=None,
                        help="number of ungauged folds (first call only; default 12)")
    parser.add_argument("--check-only", action="store_true", help="write and check everything, train nothing")
    parser.add_argument("--smoke-test", action="store_true",
                        help="tiny settings for the repository's 4-basin test data, to check the scripts only")
    args = parser.parse_args(argv)

    setup = SMOKE if args.smoke_test else SETUP
    out_dir = args.out_dir.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    k_stored = stored_n_folds(out_dir)
    if args.n_folds is not None and k_stored is not None and args.n_folds != k_stored:
        sys.exit(f"{basin_dir(out_dir) / 'folds.csv'} holds {k_stored} folds, not --n-folds {args.n_folds}. Use a new "
                 f"--out-dir for another number of folds.")

    print("=" * 100)
    print("HESS technical note: FSSTS-LSTM, MTS-LSTM and the parallel persistent-state LSTM"
          + ("  [SMOKE TEST SETTINGS]" if args.smoke_test else ""))
    print("=" * 100)
    code = code_info()
    for line in write_environment(out_dir, code):
        print("  " + line)
    if not code["has_parallel"]:
        sys.exit("\nThe neuralhydrology package that Python loads has no parallel persistent strategy. Run from this "
                 "repository with PYTHONPATH=$PWD (see the top of this file).")
    if code["changed_code_files"]:
        print("  WARNING: the neuralhydrology code has uncommitted changes (listed above).")

    basins, left_out, folds = set_basins(out_dir, data_dir, args.basin_file,
                                         k_stored or args.n_folds or setup["n_folds"], args.n_basins)
    setup = dict(setup, n_folds=max(folds.values()))   # the stored folds decide from now on
    if args.folds and any(k < 1 or k > setup["n_folds"] for k in args.folds):
        sys.exit(f"--folds must be between 1 and {setup['n_folds']}.")
    n = len(basins)
    p = setup["periods"]
    print(f"\nPeriods: training {p['train_start_date']}-{p['train_end_date']}, validation "
          f"{p['validation_start_date']}-{p['validation_end_date']}, test {p['test_start_date']}-{p['test_end_date']}")
    subset = basin_dir(out_dir) / "subset.txt"
    print(f"Basins: {n} (in {basin_dir(out_dir) / 'all_basins.txt'})"
          + (f"; {subset.read_text().strip()}" if subset.is_file() else "")
          + (f"; left out {len(left_out)} without the data they need (basins_left_out.txt)" if left_out else ""))
    sizes = [sum(1 for b in basins if folds[b] == k) for k in range(1, setup["n_folds"] + 1)]
    print(f"Ungauged folds: {setup['n_folds']} of {min(sizes)}-{max(sizes)} basins (folds.csv); each ungauged run "
          f"trains on {n - max(sizes)}-{n - min(sizes)} basins")
    print("Models: optimizer updates per epoch x LSTM steps in sequence per update (gauged, all basins):")
    ref = cost("parallel_daily", n, setup)
    for model in args.models:
        updates, steps = cost(model, n, setup)
        print(f"  {model:20s} {MODELS[model]['label']:26s} {updates:>8d} updates x {steps:>5d} steps   "
              f"(relative work {updates * steps / (ref[0] * ref[1]):7.1f})")

    n_days = _days(p["train_start_date"], p["train_end_date"])
    for model in [m for m in args.models if m.startswith("parallel")]:
        window = setup["window_daily"] if model.endswith("daily") else setup["window_hourly"]
        n_windows = (n_days if model.endswith("daily") else 24 * n_days) // window
        mean_age, max_age = parallel_state_age(n, n_windows)
        print(f"  {model}: a carried state was computed {mean_age:.1f} updates earlier on average (at most "
              f"{max_age}) -- one epoch, all basins, seed {SEEDS[0]}")

    runs = list(all_runs(args.experiments, args.models, args.seeds, args.folds, setup))
    paths = write_configs(out_dir, data_dir, runs, setup)
    print(f"\nWrote {len(paths)} configs to {out_dir / 'configs'}")
    problems = check_configs(paths)
    print("Configs: " + ("all load in NeuralHydrology and pass the persistent-state checks" if not problems
                         else "PROBLEMS\n  " + "\n  ".join(problems)))
    if problems:
        sys.exit("\nFix the problems above first; nothing was trained.")

    runs_dir = out_dir / "runs"
    jobs, complete, test_only, status = [], 0, 0, []
    for run in runs:
        experiment, fold, model, seed = run
        run_dir, reason = find_complete_run(runs_dir, experiment, fold, model, seed, out_dir, setup)
        if run_dir is not None:
            complete += 1
            continue
        trained = find_trained_run(runs_dir, experiment, fold, model, seed, out_dir, setup)
        jobs.append((experiment, fold, model, seed, paths[run], trained))
        if trained is not None:
            test_only += 1
            status.append(f"  {run_name(*run)}: test only ({trained.name} is trained)")
        elif reason != "never started":
            status.append(f"  {run_name(*run)}: train again ({reason})")
    print(f"\nRuns: {len(runs)} selected, {complete} already complete, {test_only} to test only, "
          f"{len(jobs) - test_only} to train and test")
    if status:
        print("\n".join(status))
    results_cmd = (f"python {Path(__file__).resolve().parent / 'hess_note_make_results.py'} --out-dir {out_dir}"
                   + (" --smoke-test" if args.smoke_test else ""))
    if args.check_only or not jobs:
        if not jobs:
            print(f"Nothing to run. Next: {results_cmd}")
        return

    print(f"Running on {'CPU' if args.gpus == [-1] else 'GPU ' + ', '.join(map(str, args.gpus))}, "
          f"{args.runs_per_gpu} at a time on each; logs in {out_dir / 'logs'}\n")
    failed = run_jobs(jobs, args.gpus, args.runs_per_gpu, out_dir, n, setup, args.smoke_test)
    if failed:
        print(f"\n{len(failed)} run(s) failed:")
        print("\n".join(f"  {name}: {reason}" for name, reason in failed))
        print("Fix the cause (see the logs), then run the same command again; complete runs are kept.")
        sys.exit(1)
    print(f"\nAll {len(runs)} selected runs are complete. Next: {results_cmd}")


if __name__ == "__main__":
    if len(sys.argv) in (4, 5) and sys.argv[1] == "_worker":
        _worker(Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) == 5 else None)
    else:
        main()

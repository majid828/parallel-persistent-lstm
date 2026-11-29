#!/usr/bin/env python
"""
Train and test every model of the manuscript

    "Persistent-State Training for Long Short-Term Memory Networks in High-Resolution Streamflow Simulations"

Sections 3.1, 3.2 and 3.3: 9 models x 5 seeds = 45 runs. Every run is trained and then tested on the test period
(1 Oct 2012 - 30 Oct 2013). The tables and figures are then made with make_paper_results.py.

Section 3.1  high-resolution basins in western Washington (10 basins)   Tables 1-3, Figs. 3, 4, 9a
             Persistent-State LSTM hourly, Persistent-State LSTM 15-min, MTS-LSTM hourly
Section 3.2  nonstationary basins (12 basins)                           Tables 4, 5, 7, Figs. 2, 5, 6, 9b
             Persistent-State LSTM, FSSTS-LSTM with 180-, 270- and 365-day input sequences
Section 3.3  snow-influenced Pacific Northwest basins (8 basins)        Tables 6-8, Figs. 7, 8, 9c
             Persistent-State LSTM, FSSTS-LSTM-365

Everything that defines the experiments is in this file: the basins of each section, the five seeds and the full
NeuralHydrology configuration of every model. The configurations are the repository's paper configs
(test/test_configs/*.test.yml); --compare-with-repo prints, for every model, how the configuration here differs from
the repository's file (only the added metrics Pearson-r and Beta-KGE, and seq_length 180 or 270 for FSSTS-180/270).

Requirements
  * The neuralhydrology-persistent-v2 repository, installed in the Python that runs this file
    (git clone https://github.com/majid828/neuralhydrology-persistent-v2.git
     cd neuralhydrology-persistent-v2 && pip install -e .)
  * CAMELS-US (daily NLDAS forcing with a Tmean(C) column, hourly NetCDF file hourly/usgs-streamflow-nldas_hourly.nc)
    and the USGS 15-min discharge files (<qobs-15min-dir>/usgs_15min_rdb_by_year/<basin>_<year>.rdb)

Usage
  python run_paper_experiments.py --data-dir /mnt/disk1/CAMELS_US --out-dir ~/paper_reproduction --gpus 0 1
  python run_paper_experiments.py ... --check-only          # write configs, check code, configs and data; train nothing
  python run_paper_experiments.py ... --compare-with-repo   # also show the differences from the repository's configs
  python run_paper_experiments.py ... --sections 3.3 --seeds 111   # only some runs
  python make_paper_results.py --out-dir ~/paper_reproduction      # afterwards: tables and figures

Running the same command again continues where it stopped: runs that are complete (trained to the last epoch, tested,
same settings and basins) are kept, runs that are trained but not tested are only tested, and every other run is
trained and tested again. Each run's console output, including
any error, is saved in <out-dir>/logs/<run name>.log. Use tmux or screen on a remote machine, so that the runs go on
when the connection drops.

One technical note: newer xarray versions turn the text variable 'qualifiers' of the hourly NetCDF file (516 basins x
352,368 hours) into one array of about 184 GB when the file is opened, which stops every hourly and 15-min run. The
runs started by this file therefore open that NetCDF file without the 'qualifiers' variable. NeuralHydrology never
reads it; all forcing and discharge values are unchanged (see _open_hourly_netcdf_without_text below).
"""
import argparse
import datetime as dt
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

from ruamel.yaml import YAML

# =====================================================================================================================
# The experiments
# =====================================================================================================================

SEEDS = [111, 222, 333, 444, 555]

# Basins: the BASINS lists of the manuscript's analysis scripts (majid828/persistent-lstm-paper-analysis,
# scripts/Results_Section_3.1.py, 3.2.py and 3.3.py). Training, validation and testing use the same basins.
SECTIONS = {
    "3.1": {
        "experiment": "exp1_high_resolution",
        "title": "Section 3.1 - high-resolution basins in western Washington",
        "basins": ["12010000", "12020000", "12025700", "12035000", "12040500",
                   "12048000", "12054000", "12056500", "12082500", "12092000"],
        "models": ["persistent_hourly", "persistent_15min", "mts_hourly"],
    },
    "3.2": {
        "experiment": "exp2_nonstationary",
        "title": "Section 3.2 - nonstationary basins",
        "basins": ["02096846", "04063700", "09065500", "04057510", "09066200", "08014500",
                   "12082500", "12013500", "12189500", "14185000", "12035000", "13331500"],
        "models": ["persistent", "fssts_180", "fssts_270", "fssts_365"],
    },
    "3.3": {
        "experiment": "exp3_snow_pnw",
        "title": "Section 3.3 - snow-influenced Pacific Northwest basins",
        "basins": ["12040500", "12054000", "12056500", "12073500", "12082500", "14138900", "14141500", "14154500"],
        "models": ["persistent", "fssts_365"],
    },
}

# Keys this file fills in for every run (paths, names, seed and device); everything else is in the configs below.
RUN_KEYS = ["experiment_name", "seed", "run_dir", "device", "train_basin_file", "validation_basin_file",
            "test_basin_file", "data_dir", "qobs_15min_dir"]

# The configuration of every model. Each is the repository's paper config with RUN_KEYS removed; "repo_config" names
# that file and "changed" lists the keys that differ from it (checked by --compare-with-repo).
MODELS = {
    ("3.1", "persistent_hourly"): {
        "label": "Persistent hourly",
        "repo_config": "persistent_lstm_hourly.test.yml",
        "changed": ["metrics"],
        "cost": 3,
        "config": """
num_workers: 8
train_start_date: 01/01/1990
train_end_date: 30/09/2008
validation_start_date: 01/10/2008
validation_end_date: 30/09/2012
test_start_date: 01/10/2012
test_end_date: 30/10/2013
dataset: hourly_camels_us
forcings: nldas_hourly
dynamic_inputs:
  - convective_fraction
  - longwave_radiation
  - potential_energy
  - potential_evaporation
  - pressure
  - shortwave_radiation
  - specific_humidity
  - temperature
  - total_precipitation
  - wind_u
  - wind_v
target_variables:
  - qobs_mm_per_hour
static_attributes:
  - geol_porostiy
  - geol_permeability
  - sand_frac
  - silt_frac
  - clay_frac
  - elev_mean
  - slope_mean
  - area_gages2
model: persistentlstm
head: regression
output_activation: linear
hidden_size: 256
initial_forget_bias: 3
output_dropout: 0.4
seq_length: 24
predict_last_n: 24
persistent_state: true
non_overlapping_sequences: true
seq_stride: 24
eval_warmup_steps: 720
eval_warmup_from_preceding_period: true
nan_handling_method: masked
optimizer: Adam
loss: MSE
learning_rate:
  0: 0.001
  12: 0.0001
  15: 7e-05
batch_size: 16
epochs: 30
clip_gradient_norm: 1
validate_every: 3
validate_n_random_basins: 500
cache_validation_data: true
save_validation_results: false
metrics:
  - NSE
  - KGE
  - Pearson-r
  - Alpha-NSE
  - Beta-NSE
  - Beta-KGE
save_weights_every: 5
log_interval: 50
log_tensorboard: false
log_n_figures: 0
""",
    },
    ("3.1", "persistent_15min"): {
        "label": "Persistent 15-min",
        "repo_config": "persistent_lstm_15_mint.test.yml",
        "changed": ["metrics"],
        "cost": 5,
        "config": """
num_workers: 8
train_start_date: 01/01/1990
train_end_date: 30/09/2008
validation_start_date: 01/10/2008
validation_end_date: 30/09/2012
test_start_date: 01/10/2012
test_end_date: 30/10/2013
dataset: fifteenmin_camels_us
forcings: nldas_hourly
qobs_15min_to_utc: true
use_frequencies:
  - 15min
dynamic_inputs:
  - convective_fraction
  - longwave_radiation
  - potential_energy
  - potential_evaporation
  - pressure
  - shortwave_radiation
  - specific_humidity
  - temperature
  - total_precipitation
  - wind_u
  - wind_v
target_variables:
  - qobs_cfs
static_attributes:
  - geol_porostiy
  - geol_permeability
  - sand_frac
  - silt_frac
  - clay_frac
  - elev_mean
  - slope_mean
  - area_gages2
model: persistentlstm
head: regression
output_activation: linear
hidden_size: 256
initial_forget_bias: 3
output_dropout: 0.4
seq_length:
  15min: 24
predict_last_n:
  15min: 24
persistent_state: true
non_overlapping_sequences: true
seq_stride: 24
eval_warmup_steps: 2880
eval_warmup_from_preceding_period: true
nan_handling_method: masked
optimizer: Adam
loss: MSE
learning_rate:
  0: 0.001
  12: 0.0001
  15: 7e-05
batch_size: 16
epochs: 30
clip_gradient_norm: 1
validate_every: 3
validate_n_random_basins: 500
cache_validation_data: true
save_validation_results: false
metrics:
  - NSE
  - KGE
  - Pearson-r
  - Alpha-NSE
  - Beta-NSE
  - Beta-KGE
save_weights_every: 5
log_interval: 50
log_tensorboard: false
log_n_figures: 0
""",
    },
    ("3.1", "mts_hourly"): {
        "label": "MTS hourly",
        "repo_config": "mts_lstm_hourly.test.yml",
        "changed": ["metrics"],
        "cost": 1,
        "config": """
num_workers: 8
train_start_date: 01/01/1990
train_end_date: 30/09/2008
validation_start_date: 01/10/2008
validation_end_date: 30/09/2012
test_start_date: 01/10/2012
test_end_date: 30/10/2013
dataset: hourly_camels_us
forcings: nldas_hourly
use_frequencies:
  - 1D
  - 1h
dynamic_inputs:
  - convective_fraction
  - longwave_radiation
  - potential_energy
  - potential_evaporation
  - pressure
  - shortwave_radiation
  - specific_humidity
  - temperature
  - total_precipitation
  - wind_u
  - wind_v
target_variables:
  - qobs_mm_per_hour
static_attributes:
  - geol_porostiy
  - geol_permeability
  - sand_frac
  - silt_frac
  - clay_frac
  - elev_mean
  - slope_mean
  - area_gages2
model: mtslstm
head: regression
output_activation: linear
hidden_size:
  1D: 64
  1h: 64
initial_forget_bias: 3
output_dropout: 0.4
transfer_mtslstm_states:
  h: linear
  c: linear
shared_mtslstm: false
regularization:
  - tie_frequencies
seq_length:
  1D: 365
  1h: 336
predict_last_n:
  1D: 1
  1h: 24
optimizer: Adam
loss: NSE
learning_rate:
  0: 0.001
  12: 0.0001
  15: 7e-05
batch_size: 256
epochs: 30
allow_subsequent_nan_losses: 10
checkpoint_path:
validate_every: 3
validate_n_random_basins: 507
cache_validation_data: true
save_validation_results: false
metrics:
  - NSE
  - KGE
  - Pearson-r
  - Alpha-NSE
  - Beta-NSE
  - Beta-KGE
clip_targets_to_zero:
  - qobs_mm_per_hour
save_weights_every: 1
log_interval: 5
log_tensorboard: false
log_n_figures: 0
""",
    },
    ("3.2", "persistent"): {
        "label": "Persistent",
        "repo_config": "persistent_lstm_nonstationary_basins.test.yml",
        "changed": ["metrics"],
        "cost": 2,
        "config": """
num_workers: 8
train_start_date: 01/01/1990
train_end_date: 30/09/2008
validation_start_date: 01/10/2008
validation_end_date: 30/09/2012
test_start_date: 01/10/2012
test_end_date: 30/10/2013
dataset: camels_us
forcings: nldas
dynamic_inputs:
  - PRCP(mm/day)
  - SRAD(W/m2)
  - Vp(Pa)
  - Tmean(C)
target_variables:
  - QObs(mm/d)
static_attributes:
  - geol_porostiy
  - geol_permeability
  - sand_frac
  - silt_frac
  - clay_frac
  - elev_mean
  - slope_mean
  - area_gages2
model: persistentlstm
head: regression
output_activation: linear
hidden_size: 256
initial_forget_bias: 3
output_dropout: 0.4
seq_length: 2
predict_last_n: 2
persistent_state: true
non_overlapping_sequences: true
seq_stride: 2
eval_warmup_steps: 90
eval_warmup_from_preceding_period: true
nan_handling_method: masked
optimizer: Adam
loss: MSE
learning_rate:
  0: 0.001
  12: 0.0001
  15: 7e-05
batch_size: 8
epochs: 30
clip_gradient_norm: 1
validate_every: 3
validate_n_random_basins: 500
cache_validation_data: true
save_validation_results: false
metrics:
  - NSE
  - KGE
  - Pearson-r
  - Alpha-NSE
  - Beta-NSE
  - Beta-KGE
save_weights_every: 5
log_interval: 50
log_tensorboard: false
log_n_figures: 0
""",
    },
    ("3.2", "fssts_180"): {
        "label": "FSSTS-180",
        "repo_config": "cuda_lstm_nonstationary_basins.test.yml",
        "changed": ["metrics", "seq_length"],
        "cost": 1,
        "config": """
num_workers: 8
train_start_date: 01/01/1990
train_end_date: 30/09/2008
validation_start_date: 01/10/2008
validation_end_date: 30/09/2012
test_start_date: 01/10/2012
test_end_date: 30/10/2013
dataset: camels_us
forcings: nldas
dynamic_inputs:
  - PRCP(mm/day)
  - SRAD(W/m2)
  - Vp(Pa)
  - Tmean(C)
target_variables:
  - QObs(mm/d)
static_attributes:
  - geol_porostiy
  - geol_permeability
  - sand_frac
  - silt_frac
  - clay_frac
  - elev_mean
  - slope_mean
  - area_gages2
model: cudalstm
head: regression
output_activation: linear
hidden_size: 256
initial_forget_bias: 3
output_dropout: 0.4
seq_length: 180
predict_last_n: 1
nan_handling_method: masked
optimizer: Adam
loss: MSE
learning_rate:
  0: 0.001
  15: 0.0003
  22: 7e-05
  28: 5e-05
batch_size: 256
epochs: 30
clip_gradient_norm: 1
validate_every: 3
validate_n_random_basins: 500
cache_validation_data: true
save_validation_results: false
metrics:
  - NSE
  - KGE
  - Pearson-r
  - Alpha-NSE
  - Beta-NSE
  - Beta-KGE
save_weights_every: 5
log_interval: 50
log_tensorboard: false
log_n_figures: 0
""",
    },
    ("3.2", "fssts_270"): {
        "label": "FSSTS-270",
        "repo_config": "cuda_lstm_nonstationary_basins.test.yml",
        "changed": ["metrics", "seq_length"],
        "cost": 1,
        "config": """
num_workers: 8
train_start_date: 01/01/1990
train_end_date: 30/09/2008
validation_start_date: 01/10/2008
validation_end_date: 30/09/2012
test_start_date: 01/10/2012
test_end_date: 30/10/2013
dataset: camels_us
forcings: nldas
dynamic_inputs:
  - PRCP(mm/day)
  - SRAD(W/m2)
  - Vp(Pa)
  - Tmean(C)
target_variables:
  - QObs(mm/d)
static_attributes:
  - geol_porostiy
  - geol_permeability
  - sand_frac
  - silt_frac
  - clay_frac
  - elev_mean
  - slope_mean
  - area_gages2
model: cudalstm
head: regression
output_activation: linear
hidden_size: 256
initial_forget_bias: 3
output_dropout: 0.4
seq_length: 270
predict_last_n: 1
nan_handling_method: masked
optimizer: Adam
loss: MSE
learning_rate:
  0: 0.001
  15: 0.0003
  22: 7e-05
  28: 5e-05
batch_size: 256
epochs: 30
clip_gradient_norm: 1
validate_every: 3
validate_n_random_basins: 500
cache_validation_data: true
save_validation_results: false
metrics:
  - NSE
  - KGE
  - Pearson-r
  - Alpha-NSE
  - Beta-NSE
  - Beta-KGE
save_weights_every: 5
log_interval: 50
log_tensorboard: false
log_n_figures: 0
""",
    },
    ("3.2", "fssts_365"): {
        "label": "FSSTS-365",
        "repo_config": "cuda_lstm_nonstationary_basins.test.yml",
        "changed": ["metrics"],
        "cost": 1,
        "config": """
num_workers: 8
train_start_date: 01/01/1990
train_end_date: 30/09/2008
validation_start_date: 01/10/2008
validation_end_date: 30/09/2012
test_start_date: 01/10/2012
test_end_date: 30/10/2013
dataset: camels_us
forcings: nldas
dynamic_inputs:
  - PRCP(mm/day)
  - SRAD(W/m2)
  - Vp(Pa)
  - Tmean(C)
target_variables:
  - QObs(mm/d)
static_attributes:
  - geol_porostiy
  - geol_permeability
  - sand_frac
  - silt_frac
  - clay_frac
  - elev_mean
  - slope_mean
  - area_gages2
model: cudalstm
head: regression
output_activation: linear
hidden_size: 256
initial_forget_bias: 3
output_dropout: 0.4
seq_length: 365
predict_last_n: 1
nan_handling_method: masked
optimizer: Adam
loss: MSE
learning_rate:
  0: 0.001
  15: 0.0003
  22: 7e-05
  28: 5e-05
batch_size: 256
epochs: 30
clip_gradient_norm: 1
validate_every: 3
validate_n_random_basins: 500
cache_validation_data: true
save_validation_results: false
metrics:
  - NSE
  - KGE
  - Pearson-r
  - Alpha-NSE
  - Beta-NSE
  - Beta-KGE
save_weights_every: 5
log_interval: 50
log_tensorboard: false
log_n_figures: 0
""",
    },
    ("3.3", "persistent"): {
        "label": "Persistent LSTM",
        "repo_config": "persistent_lstm_for_long_memory_basins.test.yml",
        "changed": ["metrics"],
        "cost": 2,
        "config": """
num_workers: 8
train_start_date: 01/01/1990
train_end_date: 30/09/2008
validation_start_date: 01/10/2008
validation_end_date: 30/09/2012
test_start_date: 01/10/2012
test_end_date: 30/10/2013
dataset: camels_us
forcings: nldas
dynamic_inputs:
  - PRCP(mm/day)
  - SRAD(W/m2)
  - Tmax(C)
  - Tmin(C)
  - Vp(Pa)
target_variables:
  - QObs(mm/d)
static_attributes:
  - geol_porostiy
  - geol_permeability
  - sand_frac
  - silt_frac
  - clay_frac
  - elev_mean
  - slope_mean
  - area_gages2
model: persistentlstm
head: regression
output_activation: linear
hidden_size: 256
initial_forget_bias: 3
output_dropout: 0.4
seq_length: 2
predict_last_n: 2
persistent_state: true
non_overlapping_sequences: true
seq_stride: 2
eval_warmup_steps: 60
eval_warmup_from_preceding_period: true
nan_handling_method: masked
optimizer: Adam
loss: MSE
learning_rate:
  0: 0.001
  12: 0.0001
  15: 7e-05
batch_size: 8
epochs: 30
clip_gradient_norm: 1
validate_every: 3
validate_n_random_basins: 500
cache_validation_data: true
save_validation_results: false
metrics:
  - NSE
  - KGE
  - Pearson-r
  - Alpha-NSE
  - Beta-NSE
  - Beta-KGE
save_weights_every: 5
log_interval: 50
log_tensorboard: false
log_n_figures: 0
""",
    },
    ("3.3", "fssts_365"): {
        "label": "FSSTS-LSTM-365",
        "repo_config": "cuda_lstm_for_long_memory_basins.test.yml",
        "changed": ["metrics"],
        "cost": 1,
        "config": """
num_workers: 8
train_start_date: 01/01/1990
train_end_date: 30/09/2008
validation_start_date: 01/10/2008
validation_end_date: 30/09/2012
test_start_date: 01/10/2012
test_end_date: 30/10/2013
dataset: camels_us
forcings: nldas
dynamic_inputs:
  - PRCP(mm/day)
  - SRAD(W/m2)
  - Tmax(C)
  - Tmin(C)
  - Vp(Pa)
target_variables:
  - QObs(mm/d)
static_attributes:
  - geol_porostiy
  - geol_permeability
  - sand_frac
  - silt_frac
  - clay_frac
  - elev_mean
  - slope_mean
  - area_gages2
model: cudalstm
head: regression
output_activation: linear
hidden_size: 256
initial_forget_bias: 3
output_dropout: 0.4
seq_length: 365
predict_last_n: 1
nan_handling_method: masked
optimizer: Adam
loss: MSE
learning_rate:
  0: 0.001
  12: 0.0001
  15: 7e-05
batch_size: 256
epochs: 30
clip_gradient_norm: 1
validate_every: 3
validate_n_random_basins: 500
cache_validation_data: true
save_validation_results: false
metrics:
  - NSE
  - KGE
  - Pearson-r
  - Alpha-NSE
  - Beta-NSE
  - Beta-KGE
save_weights_every: 5
log_interval: 50
log_tensorboard: false
log_n_figures: 0
""",
    },
}

_YAML_SAFE = YAML(typ="safe")


def model_config(section: str, model: str) -> dict:
    """The model's NeuralHydrology settings (everything except RUN_KEYS)."""
    return _YAML_SAFE.load(MODELS[(section, model)]["config"])


def run_name(section: str, model: str, seed: int) -> str:
    return f"{SECTIONS[section]['experiment']}__{model}__seed{seed}"


def all_runs(sections=None, seeds=None):
    """(section, model, seed) of every run, in the order of the manuscript."""
    for section, spec in SECTIONS.items():
        if sections and section not in sections:
            continue
        for model in spec["models"]:
            for seed in SEEDS:
                if seeds and seed not in seeds:
                    continue
                yield section, model, seed


def full_config(section: str, model: str, seed: int, out_dir: Path, data_dir: Path, qobs_15min_dir: Path) -> dict:
    """The complete NeuralHydrology config of one run."""
    basin_file = basin_list_path(out_dir, section)
    cfg = {
        "experiment_name": run_name(section, model, seed),
        "seed": int(seed),
        "run_dir": str(out_dir / "runs"),
        "train_basin_file": str(basin_file),
        "validation_basin_file": str(basin_file),
        "test_basin_file": str(basin_file),
        "data_dir": str(data_dir),
    }
    settings = model_config(section, model)
    if settings["dataset"] == "fifteenmin_camels_us":
        cfg["qobs_15min_dir"] = str(qobs_15min_dir)
    cfg.update(settings)
    return cfg


def basin_list_path(out_dir: Path, section: str) -> Path:
    return out_dir / "basin_lists" / f"{SECTIONS[section]['experiment']}_basins.txt"


# =====================================================================================================================
# Finding complete runs (also used by make_paper_results.py)
# =====================================================================================================================

# keys that may differ between machines without changing a result
COMPARE_IGNORE = {"run_dir", "device", "data_dir", "qobs_15min_dir", "train_basin_file", "validation_basin_file",
                  "test_basin_file", "num_workers"}


def run_dirs_of(runs_dir: Path, name: str):
    """Run folders of one experiment name (NeuralHydrology appends _DDMM_HHMMSS), newest first."""
    pattern = re.compile(rf"^{re.escape(name)}_\d{{4}}_\d{{6}}$")
    found = [p for p in runs_dir.glob(f"{name}_*") if p.is_dir() and pattern.match(p.name)]
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def check_run(run_dir: Path, section: str, model: str, seed: int):
    """State of one run folder: ("complete", ""), ("trained", why) or ("incomplete", why).

    complete:  same settings as here, trained on the section's basins to the last epoch, and tested on them;
    trained:   the same, but not tested yet (only the test has to be run);
    incomplete: anything else (different settings or basins, training stopped early, ...)."""
    from neuralhydrology.utils.config import Config
    if not (run_dir / "config.yml").is_file():
        return "incomplete", "no config.yml (training did not start)"
    expected = Config(dict(model_config(section, model), experiment_name=run_name(section, model, seed),
                           seed=int(seed))).as_dict()
    actual = Config(run_dir / "config.yml").as_dict()
    differing = [k for k in expected if k not in COMPARE_IGNORE and actual.get(k) != expected[k]]
    if differing:
        return "incomplete", f"different settings: {', '.join(differing)}"
    wanted = set(SECTIONS[section]["basins"])
    train_file = actual.get("train_basin_file")
    trained_on = None
    if train_file is not None and Path(train_file).is_file():
        trained_on = {b.strip().zfill(8) for b in Path(train_file).read_text().split() if b.strip()}
        if trained_on != wanted:
            return "incomplete", (f"trained on other basins (missing {sorted(wanted - trained_on)}, "
                                  f"extra {sorted(trained_on - wanted)})")
    epoch = expected["epochs"]
    if not (run_dir / f"model_epoch{epoch:03d}.pt").is_file():
        done = sorted(run_dir.glob("model_epoch*.pt"))
        return "incomplete", f"not trained to epoch {epoch} (last weights: {done[-1].name if done else 'none'})"
    test_dir = run_dir / "test" / f"model_epoch{epoch:03d}"
    if not (test_dir / "test_results.p").is_file():
        if trained_on is None:
            return "incomplete", "not tested, and its basin list file is gone, so its training basins cannot be checked"
        return "trained", "trained but not tested"
    metrics_file = test_dir / "test_metrics.csv"
    if metrics_file.is_file():
        with metrics_file.open() as fp:
            tested = {line.split(",")[0].strip().zfill(8) for line in fp.readlines()[1:] if line.strip()}
    else:
        import pickle
        with (test_dir / "test_results.p").open("rb") as fp:
            tested = set(pickle.load(fp))
    if tested != wanted:
        return "incomplete", f"tested basins differ (missing {sorted(wanted - tested)}, extra {sorted(tested - wanted)})"
    return "complete", ""


def find_complete_run(runs_dir: Path, section: str, model: str, seed: int):
    """Newest complete run folder of (section, model, seed), or None, plus the reason the newest folder is not used."""
    reason = "never started"
    for run_dir in run_dirs_of(runs_dir, run_name(section, model, seed)):
        state, why = check_run(run_dir, section, model, seed)
        if state == "complete":
            return run_dir, ""
        if reason == "never started":
            reason = f"{run_dir.name}: {why}"
    return None, reason


def find_trained_run(runs_dir: Path, section: str, model: str, seed: int):
    """Newest run folder that is fully trained with the right settings and basins but not tested yet, or None."""
    for run_dir in run_dirs_of(runs_dir, run_name(section, model, seed)):
        if check_run(run_dir, section, model, seed)[0] == "trained":
            return run_dir
    return None


# =====================================================================================================================
# Writing configs and checking code, configs and data
# =====================================================================================================================

def write_inputs(out_dir: Path, data_dir: Path, qobs_15min_dir: Path, runs):
    """Basin lists and one config per run, in <out-dir>/basin_lists and <out-dir>/configs."""
    yaml = YAML()
    yaml.width = 4096
    yaml.indent(mapping=2, sequence=4, offset=2)
    for section, spec in SECTIONS.items():
        path = basin_list_path(out_dir, section)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(spec["basins"]) + "\n")
    paths = {}
    for section, model, seed in runs:
        cfg = full_config(section, model, seed, out_dir, data_dir, qobs_15min_dir)
        path = out_dir / "configs" / SECTIONS[section]["experiment"] / f"{model}__seed{seed}.yml"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fp:
            yaml.dump(cfg, fp)
        paths[(section, model, seed)] = path
    return paths


def code_info() -> dict:
    """Where neuralhydrology is installed from, and its git commit."""
    import neuralhydrology
    pkg = Path(neuralhydrology.__file__).resolve().parent
    info = {"package": str(pkg), "repo": str(pkg.parent), "commit": None, "changed_code_files": []}
    try:
        info["commit"] = subprocess.check_output(["git", "-C", str(pkg.parent), "rev-parse", "HEAD"], text=True,
                                                 stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "-C", str(pkg.parent), "status", "--porcelain", "--",
                                          "neuralhydrology"], text=True, stderr=subprocess.DEVNULL)
        info["changed_code_files"] = [line[3:] for line in status.splitlines() if line.strip()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return info


def write_environment(out_dir: Path, code: dict):
    """Versions of the code and libraries, written to <out-dir>/environment.txt for the record."""
    lines = [f"date: {dt.datetime.now():%Y-%m-%d %H:%M:%S}", f"host: {platform.node()}",
             f"python: {sys.version.split()[0]}", f"neuralhydrology: {code['package']}",
             f"commit: {code['commit']}", f"changed code files: {code['changed_code_files'] or 'none'}"]
    for name in ["torch", "numpy", "pandas", "xarray", "scipy"]:
        try:
            module = __import__(name)
            lines.append(f"{name}: {module.__version__}")
        except ImportError:
            lines.append(f"{name}: not installed")
    try:
        import torch
        lines += [f"gpu {i}: {torch.cuda.get_device_name(i)}" for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001 - information only
        pass
    (out_dir / "environment.txt").write_text("\n".join(lines) + "\n")
    return lines


def check_configs(paths: dict) -> list:
    """Every config must load in NeuralHydrology and pass the persistent-state guards."""
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.persistentutils import uses_persistent_state, validate_persistent_config
    problems = []
    for (section, model, seed), path in paths.items():
        try:
            cfg = Config(path)
            validate_persistent_config(cfg)
            if cfg.model.lower() == "persistentlstm" and not uses_persistent_state(cfg):
                problems.append(f"{path.name}: persistentlstm would not use persistent-state training")
        except Exception as err:  # noqa: BLE001 - report every config
            problems.append(f"{path}: {type(err).__name__}: {err}")
    return problems


def compare_with_repo(code: dict) -> list:
    """Differences between each model's settings here and the repository's paper config at the installed commit."""
    lines, unexpected = [], []
    for (section, model), spec in MODELS.items():
        try:
            text = subprocess.check_output(["git", "-C", code["repo"], "show",
                                            f"HEAD:test/test_configs/{spec['repo_config']}"], text=True,
                                           stderr=subprocess.DEVNULL)
        except (subprocess.CalledProcessError, FileNotFoundError):
            path = Path(code["repo"]) / "test" / "test_configs" / spec["repo_config"]
            if not path.is_file():
                lines.append(f"  {section} {model}: {spec['repo_config']} not found")
                continue
            text = path.read_text()
        repo = {k: v for k, v in _YAML_SAFE.load(text).items() if k not in RUN_KEYS}
        here = model_config(section, model)
        diff = sorted(k for k in set(repo) | set(here) if repo.get(k) != here.get(k))
        details = [f"{k}: {repo.get(k, '(absent)')} -> {here.get(k, '(absent)')}" for k in diff]
        lines.append(f"  {section} {model:18s} vs {spec['repo_config']}: " + ("; ".join(details) or "identical"))
        unexpected += [f"{section} {model}: {k}" for k in diff if k not in spec["changed"]]
    if unexpected:
        lines.append("  UNEXPECTED differences: " + ", ".join(unexpected))
    else:
        lines.append("  Only the expected differences (metrics added; FSSTS-180/270 sequence length).")
    return lines


def _open_hourly_netcdf_without_text(data_dir, forcings):
    """NeuralHydrology's load_hourly_us_netcdf, but without the unused text variable 'qualifiers' (see top)."""
    import xarray
    path = Path(data_dir) / "hourly" / f"usgs-streamflow-{forcings}.nc"
    if not path.is_file():
        raise FileNotFoundError(f"No NetCDF file for hourly streamflow and {forcings} at {path}.")
    return xarray.open_dataset(path, drop_variables=["qualifiers"])


def check_data(data_dir: Path, qobs_15min_dir: Path, sections) -> list:
    """Every basin of every selected section must have the files and input columns its models read."""
    import pandas as pd
    problems = []
    topo = data_dir / "camels_attributes_v2.0" / "camels_topo.txt"
    if not topo.is_file():
        return [f"CAMELS attributes not found: {topo}"]
    known = set(pd.read_csv(topo, sep=";", dtype={"gauge_id": str})["gauge_id"].str.zfill(8))
    netcdf_cache = {}
    for section in sections:
        spec = SECTIONS[section]
        for basin in spec["basins"]:
            if basin not in known:
                problems.append(f"{section} {basin}: not in {topo.name}")
        for model in spec["models"]:
            cfg = model_config(section, model)
            inputs = cfg["dynamic_inputs"]
            forcings = cfg["forcings"] if isinstance(cfg["forcings"], str) else cfg["forcings"][0]
            for basin in spec["basins"]:
                if cfg["dataset"] == "camels_us":
                    files = list((data_dir / "basin_mean_forcing" / forcings).glob(f"**/{basin}_*_forcing_leap.txt"))
                    if not files:
                        problems.append(f"{section} {model} {basin}: no daily {forcings} forcing file")
                    else:
                        header = files[0].read_text().splitlines()[3].split()
                        columns = " ".join(header)
                        missing = [c for c in inputs if c not in columns]
                        if missing:
                            problems.append(f"{section} {model} {basin}: forcing file lacks {missing}")
                    if not list((data_dir / "usgs_streamflow").glob(f"**/{basin}_streamflow_qc.txt")):
                        problems.append(f"{section} {model} {basin}: no daily streamflow file")
                else:
                    nc = data_dir / "hourly" / f"usgs-streamflow-{forcings}.nc"
                    if nc.is_file():
                        if nc not in netcdf_cache:
                            ds = _open_hourly_netcdf_without_text(data_dir, forcings)
                            netcdf_cache[nc] = (set(str(b) for b in ds["basin"].values), set(ds.data_vars))
                            ds.close()
                        nc_basins, nc_vars = netcdf_cache[nc]
                        if basin not in nc_basins:
                            problems.append(f"{section} {model} {basin}: not in {nc.name}")
                        missing = [c for c in inputs if c not in nc_vars]
                        if missing and basin == spec["basins"][0]:
                            problems.append(f"{section} {model}: {nc.name} lacks {missing}")
                    elif not list((data_dir / "hourly" / forcings).glob(f"*{basin}*.csv")):
                        problems.append(f"{section} {model} {basin}: no hourly NetCDF file and no hourly csv file")
                if cfg["dataset"] == "fifteenmin_camels_us":
                    if not list((qobs_15min_dir / "usgs_15min_rdb_by_year").glob(f"{basin}_*.rdb")):
                        problems.append(f"{section} {model} {basin}: no 15-min discharge files in "
                                        f"{qobs_15min_dir / 'usgs_15min_rdb_by_year'}")
    return sorted(set(problems))


# =====================================================================================================================
# Running
# =====================================================================================================================

def _worker(config_path: Path, gpu: int, trained_run_dir: Path = None):
    """One run, in its own process: train, then test the last epoch on the test period.
    With trained_run_dir (a run that is trained but not tested), only the test is run."""
    from neuralhydrology.datasetzoo import fifteenminutecamelsus, hourlycamelsus
    from neuralhydrology.nh_run import eval_run, start_run
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.logging_utils import setup_logging

    hourlycamelsus.load_hourly_us_netcdf = _open_hourly_netcdf_without_text
    fifteenminutecamelsus.load_hourly_us_netcdf = _open_hourly_netcdf_without_text

    if trained_run_dir is not None:
        setup_logging(str(trained_run_dir / "output.log"))
        print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] testing {trained_run_dir} (already trained)", flush=True)
        eval_run(run_dir=trained_run_dir, period="test", epoch=None, gpu=gpu)
        print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] finished {trained_run_dir}", flush=True)
        return

    cfg = Config(config_path)
    started = time.time() - 1
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] training {cfg.experiment_name} on "
          f"{'cpu' if gpu < 0 else f'cuda:{gpu}'}", flush=True)
    start_run(config_file=config_path, gpu=gpu)
    new = [p for p in run_dirs_of(Path(cfg.run_dir), cfg.experiment_name) if p.stat().st_mtime >= started]
    if not new:
        raise RuntimeError("training finished but its run folder was not found")
    run_dir = new[0]
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] testing {run_dir}", flush=True)
    eval_run(run_dir=run_dir, period="test", epoch=None, gpu=gpu)
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] finished {run_dir}", flush=True)


def run_jobs(jobs, gpus, runs_per_gpu, runs_dir: Path, logs_dir: Path):
    """Run the jobs on the GPUs, runs_per_gpu at a time on each, longest first; return the failed ones."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    queue = sorted(jobs, key=lambda j: -(0 if j[4] else MODELS[(j[0], j[1])]["cost"]))
    free = [g for g in gpus for _ in range(runs_per_gpu)]
    running, failed, n_done, n_total = {}, [], 0, len(queue)
    stamp = lambda: f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"  # noqa: E731
    try:
        while queue or running:
            while queue and free:
                section, model, seed, config_path, trained_run_dir = queue.pop(0)
                gpu = free.pop(0)
                name = run_name(section, model, seed)
                log = (logs_dir / f"{name}.log").open("a")
                cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", str(config_path), str(gpu)]
                if trained_run_dir:
                    cmd.append(str(trained_run_dir))
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                running[proc] = (section, model, seed, gpu, log, time.time())
                what = "test" if trained_run_dir else "start"
                print(f"[{stamp()}] {what:8s} {name} on {'cpu' if gpu < 0 else f'GPU {gpu}'}", flush=True)
            time.sleep(15)
            for proc in [p for p in running if p.poll() is not None]:
                section, model, seed, gpu, log, t0 = running.pop(proc)
                log.close()
                free.append(gpu)
                n_done += 1
                name = run_name(section, model, seed)
                run_dir, reason = find_complete_run(runs_dir, section, model, seed)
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
                        help="CAMELS-US folder (default /mnt/disk1/CAMELS_US)")
    parser.add_argument("--qobs-15min-dir", type=Path, default=None,
                        help="folder with usgs_15min_rdb_by_year/ (default <data-dir>/15min)")
    parser.add_argument("--out-dir", type=Path, default=Path("paper_reproduction"),
                        help="where configs, runs, logs and results go (default ./paper_reproduction)")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0], help="GPU ids; -1 = CPU (default 0)")
    parser.add_argument("--runs-per-gpu", type=int, default=1, help="runs at the same time on each GPU (default 1)")
    parser.add_argument("--sections", nargs="+", choices=list(SECTIONS), help="default: all three")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, help="default: all five")
    parser.add_argument("--check-only", action="store_true", help="write and check everything, train nothing")
    parser.add_argument("--compare-with-repo", action="store_true",
                        help="show how each config differs from the repository's paper config")
    args = parser.parse_args(argv)

    out_dir = args.out_dir.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    qobs_15min_dir = (args.qobs_15min_dir or data_dir / "15min").expanduser().resolve()
    runs_dir = out_dir / "runs"
    sections = args.sections or list(SECTIONS)
    runs = list(all_runs(sections, args.seeds))
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("Persistent-State LSTM manuscript - training and testing")
    print("=" * 100)
    code = code_info()
    for line in write_environment(out_dir, code):
        print("  " + line)
    if code["commit"] is None:
        print("  NOTE: neuralhydrology is not a git checkout, so the code version cannot be recorded.")
    if code["changed_code_files"]:
        print("  WARNING: the neuralhydrology code has uncommitted changes (listed above).")

    print("\nBasins and models:")
    for section in sections:
        spec = SECTIONS[section]
        labels = ", ".join(MODELS[(section, m)]["label"] for m in spec["models"])
        print(f"  {section}  {spec['title']}: {len(spec['basins'])} basins; {labels}")
        print(f"       {' '.join(spec['basins'])}")
    print(f"  seeds: {', '.join(str(s) for s in (args.seeds or SEEDS))}")

    paths = write_inputs(out_dir, data_dir, qobs_15min_dir, runs)
    print(f"\nWrote {len(paths)} configs to {out_dir / 'configs'} and the basin lists to {out_dir / 'basin_lists'}")

    problems = check_configs(paths)
    print("Configs: " + ("all load in NeuralHydrology and pass the persistent-state checks" if not problems
                         else "PROBLEMS\n  " + "\n  ".join(problems)))
    if args.compare_with_repo:
        print(f"\nDifferences from the repository's paper configs (commit {code['commit']}):")
        print("\n".join(compare_with_repo(code)))
    data_problems = check_data(data_dir, qobs_15min_dir, sections)
    print(f"Data in {data_dir}: " + ("every basin has the files and input columns it needs" if not data_problems
                                    else "PROBLEMS\n  " + "\n  ".join(data_problems)))
    if problems or data_problems:
        sys.exit("\nFix the problems above first; nothing was trained.")

    jobs, complete, test_only = [], 0, 0
    status_lines = []
    for section, model, seed in runs:
        run_dir, reason = find_complete_run(runs_dir, section, model, seed)
        if run_dir is not None:
            complete += 1
            continue
        trained = find_trained_run(runs_dir, section, model, seed)
        jobs.append((section, model, seed, paths[(section, model, seed)], trained))
        if trained is not None:
            test_only += 1
            status_lines.append(f"  {run_name(section, model, seed)}: test only ({trained.name} is trained)")
        elif reason != "never started":
            status_lines.append(f"  {run_name(section, model, seed)}: train again ({reason})")
    print(f"\nRuns: {len(runs)} selected, {complete} already complete, {test_only} to test only, "
          f"{len(jobs) - test_only} to train and test")
    print("\n".join(status_lines))
    if args.check_only or not jobs:
        if not jobs:
            print("Nothing to run. Next: python make_paper_results.py --out-dir " + str(out_dir))
        return

    print(f"Running on {'CPU' if args.gpus == [-1] else 'GPU ' + ', '.join(map(str, args.gpus))}, "
          f"{args.runs_per_gpu} at a time on each; logs in {out_dir / 'logs'}\n")
    failed = run_jobs(jobs, args.gpus, args.runs_per_gpu, runs_dir, out_dir / "logs")
    if failed:
        print(f"\n{len(failed)} run(s) failed:")
        print("\n".join(f"  {name}: {reason}" for name, reason in failed))
        print("Fix the cause (see the logs), then run the same command again; complete runs are kept.")
        sys.exit(1)
    print(f"\nAll {len(runs)} runs are complete. Next: python make_paper_results.py --out-dir {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) in (4, 5) and sys.argv[1] == "_worker":
        _worker(Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) == 5 else None)
    else:
        main()

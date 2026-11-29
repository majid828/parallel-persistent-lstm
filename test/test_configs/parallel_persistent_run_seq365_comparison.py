#!/usr/bin/env python
"""
Train and test the daily seq_length = 365 comparison of three ways to train an LSTM:

    FSSTS-LSTM-365                 fixed-sequence LSTM (NeuralHydrology cudalstm): every sample starts from a zero state
    Persistent LSTM (homogeneous)  persistent-state LSTM, one batch = 8 consecutive years of ONE basin (manuscript method)
    Persistent LSTM (parallel)     persistent-state LSTM, one batch = the same year of 8 DIFFERENT basins

on the two daily basin groups of the manuscript (the basins of Sections 3.2 and 3.3):

    nonstationary  12 nonstationary basins                                Section 3.2 basins
    snow_pnw        8 snow-influenced Pacific Northwest basins            Section 3.3 basins
    all            every basin of a basin-list file (--basin-file), e.g. all CAMELS basins; only with --groups all

3 models x 2 basin groups x 5 seeds = 30 runs. Every run is trained and then tested on the test period. The tables and
figures are then made with parallel_persistent_make_seq365_results.py (same folder).

The same in all three models of a basin group: basins, periods, inputs, static attributes, target, sequence length
(365 days), model size (256 hidden units, output dropout 0.4, forget-gate bias 3), loss (MSE), optimizer (Adam),
learning-rate schedule, epochs, gradient clipping and seeds. Only the training method differs:

                      one optimizer update                              days scored   gradient reaches back
    FSSTS-LSTM-365    256 windows of 365 d (random basins and days),      256           365 d
                      only the last day of each window scored
    homogeneous       8 consecutive 365-d windows of 1 basin, flattened   2920          2920 d (8 years)
    parallel          one 365-d window of each of 8 basins, [8, 365]      2920          365 d

Periods: every period is a whole number of 365-day windows (training 19, validation 4, test 1), because the persistent
runs use complete, non-overlapping 365-day windows only. All three models therefore train on and are scored on exactly
the same days. Persistent evaluation takes a 365-day warm-up from the forcing before the period start, so the whole
test period is scored, as for FSSTS-LSTM-365 (which looks back 365 days by construction).

Everything that defines the experiments is in this file: the basins, the seeds, the periods and the configuration of
every model. The configs are written to <out-dir>/configs/ so they can be inspected before anything is trained.

Requirements
  * This repository (majid828/parallel-persistent-lstm, branch parallel-training) installed in the Python that runs this
    file:  git clone -b parallel-training https://github.com/majid828/parallel-persistent-lstm.git
           cd parallel-persistent-lstm && pip install -e .
  * CAMELS-US with the daily NLDAS forcing (the nonstationary group uses its Tmean(C) column, as in the manuscript)

Usage
  python parallel_persistent_run_seq365_comparison.py --data-dir /mnt/disk1/CAMELS_US --out-dir ~/seq365_comparison --gpus 0 1
  python parallel_persistent_run_seq365_comparison.py ... --check-only          # write configs, check code, configs and data; train nothing
  python parallel_persistent_run_seq365_comparison.py ... --seeds 555           # a single seed (quick first look)
  python parallel_persistent_run_seq365_comparison.py ... --groups snow_pnw     # one basin group only
  python parallel_persistent_run_seq365_comparison.py ... --groups all --basin-file /mnt/disk1/CAMELS_US/basin_lists/<list>.txt
                                                     # every basin of that list (basins without data files or with a
                                                     # missing static attribute are left out)
  python parallel_persistent_make_seq365_results.py --out-dir ~/seq365_comparison   # afterwards: tables and figures

Running the same command again continues where it stopped: complete runs (trained to the last epoch, tested, same
settings and basins) are kept, runs that are trained but not tested are only tested, every other run is trained and
tested again. Each run's console output, including any error, is saved in <out-dir>/logs/<run name>.log. Use tmux or
screen on a remote machine, so that the runs go on when the connection drops.
"""
import argparse
import datetime as dt
import math
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

# =====================================================================================================================
# The experiments
# =====================================================================================================================

SEEDS = [111, 222, 333, 444, 555]

# Every period is a whole number of 365-day windows (see the docstring). Dates as in NeuralHydrology: DD/MM/YYYY.
PERIODS = {
    "train_start_date": "06/10/1989",       # 19 x 365 days to 30 Sep 2008
    "train_end_date": "30/09/2008",
    "validation_start_date": "01/10/2008",  # 4 x 365 days
    "validation_end_date": "29/09/2012",
    "test_start_date": "01/10/2012",        # 365 days: water year 2013
    "test_end_date": "30/09/2013",
}
SEQ_LENGTH = 365

# Epochs and learning-rate schedule. PERSISTENT_EPOCHS can be set higher than EPOCHS for the two persistent models
# (they make far fewer, larger updates per epoch, see --check-only); their learning-rate drops are then moved to the
# same fraction of training (40 % and 50 %), and the run names get the suffix _ep<N> so that both versions are kept.
EPOCHS = 30
PERSISTENT_EPOCHS = 30

# Basin groups: the BASINS lists of the manuscript's analysis scripts (majid828/persistent-lstm-paper-analysis,
# Results_Section_3.2.py and 3.3.py) with the daily inputs of the manuscript's configs for that group.
GROUPS = {
    "nonstationary": {
        "experiment": "seq365_nonstationary",
        "title": "Nonstationary basins (manuscript Section 3.2 basins)",
        "basins": ["02096846", "04063700", "09065500", "04057510", "09066200", "08014500",
                   "12082500", "12013500", "12189500", "14185000", "12035000", "13331500"],
        "dynamic_inputs": ["PRCP(mm/day)", "SRAD(W/m2)", "Vp(Pa)", "Tmean(C)"],
    },
    "snow_pnw": {
        "experiment": "seq365_snow_pnw",
        "title": "Snow-influenced Pacific Northwest basins (manuscript Section 3.3 basins)",
        "basins": ["12040500", "12054000", "12056500", "12073500", "12082500", "14138900", "14141500", "14154500"],
        "dynamic_inputs": ["PRCP(mm/day)", "SRAD(W/m2)", "Tmax(C)", "Tmin(C)", "Vp(Pa)"],
    },
    # Every basin of a basin-list file given with --basin-file (only run with --groups all). The list is copied to
    # <out-dir>/basin_lists/seq365_all_basins.txt, which later runs and make_seq365_results.py read. Basins without
    # the files or input columns they need, or without a value of one of the static attributes (NeuralHydrology
    # stops training if any basin has one missing), are left out and listed in seq365_all_basins_left_out.txt.
    "all": {
        "experiment": "seq365_all",
        "title": "All basins of the basin-list file",
        "basins": None,
        "dynamic_inputs": ["PRCP(mm/day)", "SRAD(W/m2)", "Tmax(C)", "Tmin(C)", "Vp(Pa)"],
    },
}
PAPER_GROUPS = ["nonstationary", "snow_pnw"]     # the default groups

MODEL_ORDER = ["fssts_365", "persistent_homogeneous", "persistent_parallel"]
MODELS = {
    "fssts_365": {
        "label": "FSSTS-LSTM-365",
        "cost": 3,
        "settings": {
            "model": "cudalstm",
            "predict_last_n": 1,
            "batch_size": 256,
        },
    },
    "persistent_homogeneous": {
        "label": "Persistent LSTM (homogeneous)",
        "cost": 2,
        "settings": {
            "model": "persistentlstm",
            "persistent_state": True,
            "training_strategy": "homogeneous",
            "batch_size": 8,
        },
    },
    "persistent_parallel": {
        "label": "Persistent LSTM (parallel)",
        "cost": 1,
        "settings": {
            "model": "persistentlstm",
            "persistent_state": True,
            "training_strategy": "parallel",
            "batch_size": 8,
            "parallel_persistent_n_basins": 8,
            # fewer basins left than 8 at the end of a year: top up with next-year windows of other basins
            "parallel_fill_partial_batches": True,
        },
    },
}

# Settings of every persistent run (non-overlapping 365-day windows, all 365 days scored, 365-day evaluation warm-up
# from the forcing before the period start).
PERSISTENT_SETTINGS = {
    "predict_last_n": SEQ_LENGTH,
    "non_overlapping_sequences": True,
    "seq_stride": SEQ_LENGTH,
    "eval_warmup_steps": SEQ_LENGTH,
    "eval_warmup_from_preceding_period": True,
}

# Settings shared by every run (as in the manuscript's daily configs).
COMMON_SETTINGS = {
    "num_workers": 8,
    "dataset": "camels_us",
    "forcings": "nldas",
    "target_variables": ["QObs(mm/d)"],
    "static_attributes": ["geol_porostiy", "geol_permeability", "sand_frac", "silt_frac", "clay_frac", "elev_mean",
                          "slope_mean", "area_gages2"],
    "head": "regression",
    "output_activation": "linear",
    "hidden_size": 256,
    "initial_forget_bias": 3,
    "output_dropout": 0.4,
    "seq_length": SEQ_LENGTH,
    "nan_handling_method": "masked",
    "optimizer": "Adam",
    "loss": "MSE",
    "clip_gradient_norm": 1,
    "validate_every": 3,
    "validate_n_random_basins": 500,
    "cache_validation_data": True,
    "save_validation_results": False,
    "metrics": ["NSE", "KGE", "Pearson-r", "Alpha-NSE", "Beta-NSE", "Beta-KGE"],
    "log_interval": 50,
    "log_tensorboard": False,
    "log_n_figures": 0,
}


def model_epochs(model: str) -> int:
    return PERSISTENT_EPOCHS if model.startswith("persistent") else EPOCHS


def learning_rate(epochs: int) -> dict:
    """1e-3, then 1e-4 from 40 % and 7e-5 from 50 % of training (epochs 12 and 15 of 30, as in the manuscript)."""
    return {0: 0.001, round(12 * epochs / 30): 0.0001, round(15 * epochs / 30): 0.00007}


def model_config(group: str, model: str) -> dict:
    """The model's NeuralHydrology settings (everything except paths, names, seed and device)."""
    epochs = model_epochs(model)
    cfg = dict(PERIODS)
    cfg.update(COMMON_SETTINGS)
    cfg["dynamic_inputs"] = list(GROUPS[group]["dynamic_inputs"])
    cfg.update(MODELS[model]["settings"])
    if model.startswith("persistent"):
        cfg.update(PERSISTENT_SETTINGS)
    cfg["epochs"] = epochs
    cfg["learning_rate"] = learning_rate(epochs)
    cfg["save_weights_every"] = 5 if epochs % 5 == 0 else 1
    return cfg


def model_id(model: str) -> str:
    """Model name in run names; persistent runs with PERSISTENT_EPOCHS != EPOCHS get the suffix _ep<N>."""
    epochs = model_epochs(model)
    return model if epochs == EPOCHS else f"{model}_ep{epochs}"


def run_name(group: str, model: str, seed: int) -> str:
    return f"{GROUPS[group]['experiment']}__{model_id(model)}__seed{seed}"


def all_runs(groups=None, seeds=None):
    """(group, model, seed) of every run (default: the paper groups)."""
    for group in GROUPS:
        if group not in (groups or PAPER_GROUPS):
            continue
        for model in MODEL_ORDER:
            for seed in SEEDS:
                if seeds and seed not in seeds:
                    continue
                yield group, model, seed


def basin_list_path(out_dir: Path, group: str) -> Path:
    return out_dir / "basin_lists" / f"{GROUPS[group]['experiment']}_basins.txt"


def read_basin_file(path: Path) -> list:
    """Basin ids of a NeuralHydrology basin file (one per line), as 8-digit strings, in file order, no duplicates."""
    basins = []
    for line in Path(path).read_text().split():
        basin = line.strip().zfill(8)
        if basin and basin not in basins:
            basins.append(basin)
    return basins


def load_all_group(out_dir: Path) -> bool:
    """Fill GROUPS["all"]["basins"] from <out-dir>/basin_lists/seq365_all_basins.txt; False if there is no such file."""
    path = basin_list_path(out_dir, "all")
    if not path.is_file():
        return False
    GROUPS["all"]["basins"] = read_basin_file(path)
    return True


def full_config(group: str, model: str, seed: int, out_dir: Path, data_dir: Path) -> dict:
    """The complete NeuralHydrology config of one run."""
    basin_file = basin_list_path(out_dir, group)
    cfg = {
        "experiment_name": run_name(group, model, seed),
        "seed": int(seed),
        "run_dir": str(out_dir / "runs"),
        "train_basin_file": str(basin_file),
        "validation_basin_file": str(basin_file),
        "test_basin_file": str(basin_file),
        "data_dir": str(data_dir),
    }
    cfg.update(model_config(group, model))
    return cfg


def days(start: str, end: str) -> int:
    parse = lambda s: dt.datetime.strptime(s, "%d/%m/%Y")  # noqa: E731
    return (parse(end) - parse(start)).days + 1


def updates_per_epoch(group: str, model: str) -> int:
    """Approximate optimizer updates per epoch (fewer if a basin has missing forcing)."""
    n_basins = len(GROUPS[group]["basins"])
    n_days = days(PERIODS["train_start_date"], PERIODS["train_end_date"])
    n_windows = n_days // SEQ_LENGTH
    settings = MODELS[model]["settings"]
    if model == "fssts_365":
        return math.ceil(n_basins * n_days / settings["batch_size"])
    if model == "persistent_homogeneous":
        return n_basins * math.ceil(n_windows / settings["batch_size"])
    return math.ceil(n_basins * n_windows / settings["parallel_persistent_n_basins"])


# =====================================================================================================================
# Finding complete runs (also used by parallel_persistent_make_seq365_results.py)
# =====================================================================================================================

# keys that may differ between machines without changing a result
COMPARE_IGNORE = {"run_dir", "device", "data_dir", "train_basin_file", "validation_basin_file", "test_basin_file",
                  "num_workers"}


def run_dirs_of(runs_dir: Path, name: str):
    """Run folders of one experiment name (NeuralHydrology appends _DDMM_HHMMSS), newest first."""
    pattern = re.compile(rf"^{re.escape(name)}_\d{{4}}_\d{{6}}$")
    found = [p for p in runs_dir.glob(f"{name}_*") if p.is_dir() and pattern.match(p.name)]
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def check_run(run_dir: Path, group: str, model: str, seed: int):
    """State of one run folder: ("complete", ""), ("trained", why) or ("incomplete", why)."""
    from neuralhydrology.utils.config import Config
    if not (run_dir / "config.yml").is_file():
        return "incomplete", "no config.yml (training did not start)"
    expected = Config(dict(model_config(group, model), experiment_name=run_name(group, model, seed),
                           seed=int(seed))).as_dict()
    actual = Config(run_dir / "config.yml").as_dict()
    differing = [k for k in expected if k not in COMPARE_IGNORE and actual.get(k) != expected[k]]
    if differing:
        return "incomplete", f"different settings: {', '.join(differing)}"
    wanted = set(GROUPS[group]["basins"])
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
    # test_results.p is written once the whole test has run; a basin without any usable data in the test period is
    # left out by NeuralHydrology's tester, so the tested basins may be fewer than the group's, never others.
    if not tested or not tested <= wanted:
        return "incomplete", f"tested basins differ (extra {sorted(tested - wanted)})" if tested else "no basin tested"
    return "complete", ""


def find_complete_run(runs_dir: Path, group: str, model: str, seed: int):
    """Newest complete run folder of (group, model, seed), or None, plus the reason the newest folder is not used."""
    reason = "never started"
    for run_dir in run_dirs_of(runs_dir, run_name(group, model, seed)):
        state, why = check_run(run_dir, group, model, seed)
        if state == "complete":
            return run_dir, ""
        if reason == "never started":
            reason = f"{run_dir.name}: {why}"
    return None, reason


def find_trained_run(runs_dir: Path, group: str, model: str, seed: int):
    """Newest run folder that is fully trained with the right settings and basins but not tested yet, or None."""
    for run_dir in run_dirs_of(runs_dir, run_name(group, model, seed)):
        if check_run(run_dir, group, model, seed)[0] == "trained":
            return run_dir
    return None


# =====================================================================================================================
# Writing configs and checking code, configs and data
# =====================================================================================================================

def write_inputs(out_dir: Path, data_dir: Path, runs):
    """Basin lists and one config per run, in <out-dir>/basin_lists and <out-dir>/configs."""
    from ruamel.yaml import YAML
    yaml = YAML()
    yaml.width = 4096
    yaml.indent(mapping=2, sequence=4, offset=2)
    for group, spec in GROUPS.items():
        if spec["basins"] is None:
            continue
        path = basin_list_path(out_dir, group)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(spec["basins"]) + "\n")
    paths = {}
    for group, model, seed in runs:
        cfg = full_config(group, model, seed, out_dir, data_dir)
        path = out_dir / "configs" / GROUPS[group]["experiment"] / f"{model_id(model)}__seed{seed}.yml"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fp:
            yaml.dump(cfg, fp)
        paths[(group, model, seed)] = path
    return paths


def code_info() -> dict:
    """Where neuralhydrology is installed from, its git commit, and whether it has the parallel strategy."""
    import neuralhydrology
    pkg = Path(neuralhydrology.__file__).resolve().parent
    info = {"package": str(pkg), "repo": str(pkg.parent), "commit": None, "branch": None, "changed_code_files": [],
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
    """Versions of the code and libraries, written to <out-dir>/environment.txt for the record."""
    lines = [f"date: {dt.datetime.now():%Y-%m-%d %H:%M:%S}", f"host: {platform.node()}",
             f"python: {sys.version.split()[0]}", f"neuralhydrology: {code['package']}",
             f"commit: {code['commit']} (branch {code['branch']})",
             f"changed code files: {code['changed_code_files'] or 'none'}"]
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
    for (group, model, seed), path in paths.items():
        try:
            cfg = Config(path)
            validate_persistent_config(cfg)
            if cfg.model.lower() == "persistentlstm" and not uses_persistent_state(cfg):
                problems.append(f"{path.name}: persistentlstm would not use persistent-state training")
        except Exception as err:  # noqa: BLE001 - report every config
            problems.append(f"{path}: {type(err).__name__}: {err}")
    return problems


def static_attribute_table(data_dir: Path):
    """The static attributes of the runs for every CAMELS basin (8-digit ids), read from the same files as
    NeuralHydrology's camels_us dataset (every camels_*.txt in camels_attributes_v2.0)."""
    import pandas as pd
    frames = []
    for path in sorted((data_dir / "camels_attributes_v2.0").glob("camels_*.txt")):
        df = pd.read_csv(path, sep=";", header=0, dtype={"gauge_id": str})
        frames.append(df.set_index(df.pop("gauge_id").str.zfill(8)))
    table = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    wanted = COMMON_SETTINGS["static_attributes"]
    missing = [a for a in wanted if a not in table.columns]
    return table.reindex(columns=wanted), missing


def basin_data_problems(data_dir: Path, group: str) -> dict:
    """{basin: [problems]} for the basins of a group that lack a file, an input column or a static-attribute value
    their models read (NeuralHydrology stops training when any basin has a static attribute missing)."""
    import pandas as pd
    topo = data_dir / "camels_attributes_v2.0" / "camels_topo.txt"
    if not topo.is_file():
        return {"*": [f"CAMELS attributes not found: {topo}"]}
    known = set(pd.read_csv(topo, sep=";", dtype={"gauge_id": str})["gauge_id"].str.zfill(8))
    attributes, missing_columns = static_attribute_table(data_dir)
    if missing_columns:
        return {"*": [f"the CAMELS attribute files have no column {missing_columns}"]}
    forcings = COMMON_SETTINGS["forcings"]
    forcing_files, flow_files = {}, set()
    for f in (data_dir / "basin_mean_forcing" / forcings).glob("**/*_forcing_leap.txt"):
        forcing_files.setdefault(f.name[:8], f)
    for f in (data_dir / "usgs_streamflow").glob("**/*_streamflow_qc.txt"):
        flow_files.add(f.name[:8])
    spec = GROUPS[group]
    problems = {}
    for basin in spec["basins"]:
        found = []
        if basin not in known:
            found.append(f"not in {topo.name}")
        else:
            empty = [a for a, v in attributes.loc[basin].items() if pd.isna(v)]
            if empty:
                found.append(f"no value for static attribute {', '.join(empty)}")
        if basin not in forcing_files:
            found.append(f"no daily {forcings} forcing file")
        else:
            with forcing_files[basin].open() as fp:
                columns = " ".join([next(fp, "") for _ in range(4)][3].split())
            missing = [c for c in spec["dynamic_inputs"] if c not in columns]
            if missing:
                found.append(f"forcing file lacks {missing}")
        if basin not in flow_files:
            found.append("no daily streamflow file")
        if found:
            problems[basin] = found
    return problems


def check_data(data_dir: Path, groups) -> list:
    """Every basin of every selected group must have the files, input columns and static attributes its models read
    (the all group has already left out its basins without them)."""
    problems = []
    for group in groups:
        for basin, found in basin_data_problems(data_dir, group).items():
            problems += [f"{group} {basin}: {p}" for p in found]
    return sorted(set(problems))


def set_all_group(out_dir: Path, data_dir: Path, basin_file: Path):
    """The all group's basins: from --basin-file (copied to <out-dir>/basin_lists), else from the copy of an earlier
    run. Basins without the files, input columns or static attributes they need are left out and listed. Returns
    (basins, left out)."""
    if basin_file is not None:
        GROUPS["all"]["basins"] = read_basin_file(basin_file.expanduser())
        if not GROUPS["all"]["basins"]:
            sys.exit(f"{basin_file} lists no basins.")
    elif not load_all_group(out_dir):
        sys.exit("--groups all needs --basin-file the first time (later runs reuse "
                 f"{basin_list_path(out_dir, 'all')}).")
    problems = basin_data_problems(data_dir, "all")
    if "*" in problems:
        sys.exit(problems["*"][0])
    left_out = {b: p for b, p in problems.items()}
    GROUPS["all"]["basins"] = [b for b in GROUPS["all"]["basins"] if b not in left_out]
    path = basin_list_path(out_dir, "all")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(GROUPS["all"]["basins"]) + "\n")
    note = path.with_name("seq365_all_basins_left_out.txt")
    if left_out:
        note.write_text("".join(f"{b}: {'; '.join(p)}\n" for b, p in left_out.items()))
    elif note.is_file():
        note.unlink()
    return GROUPS["all"]["basins"], left_out


# =====================================================================================================================
# Running
# =====================================================================================================================

def _worker(config_path: Path, gpu: int, trained_run_dir: Path = None):
    """One run, in its own process: train, then test the last epoch on the test period.
    With trained_run_dir (a run that is trained but not tested), only the test is run."""
    from neuralhydrology.nh_run import eval_run, start_run
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.logging_utils import setup_logging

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
    queue = sorted(jobs, key=lambda j: -(0 if j[4] else MODELS[j[1]]["cost"]))
    free = [g for g in gpus for _ in range(runs_per_gpu)]
    running, failed, n_done, n_total = {}, [], 0, len(queue)
    stamp = lambda: f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"  # noqa: E731
    try:
        while queue or running:
            while queue and free:
                group, model, seed, config_path, trained_run_dir = queue.pop(0)
                gpu = free.pop(0)
                name = run_name(group, model, seed)
                log = (logs_dir / f"{name}.log").open("a")
                cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", str(config_path), str(gpu)]
                if trained_run_dir:
                    cmd.append(str(trained_run_dir))
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                running[proc] = (group, model, seed, gpu, log, time.time())
                what = "test" if trained_run_dir else "start"
                print(f"[{stamp()}] {what:8s} {name} on {'cpu' if gpu < 0 else f'GPU {gpu}'}", flush=True)
            time.sleep(15)
            for proc in [p for p in running if p.poll() is not None]:
                group, model, seed, gpu, log, t0 = running.pop(proc)
                log.close()
                free.append(gpu)
                n_done += 1
                name = run_name(group, model, seed)
                run_dir, reason = find_complete_run(runs_dir, group, model, seed)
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
    parser.add_argument("--out-dir", type=Path, default=Path("seq365_comparison"),
                        help="where configs, runs, logs and results go (default ./seq365_comparison)")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0], help="GPU ids; -1 = CPU (default 0)")
    parser.add_argument("--runs-per-gpu", type=int, default=1, help="runs at the same time on each GPU (default 1)")
    parser.add_argument("--groups", nargs="+", choices=list(GROUPS),
                        help="default: nonstationary and snow_pnw; 'all' needs --basin-file the first time")
    parser.add_argument("--basin-file", type=Path, default=None,
                        help="basin-list file (one basin id per line) of the 'all' group, e.g. "
                             "/mnt/disk1/CAMELS_US/basin_lists/<list>.txt")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, help="default: all five")
    parser.add_argument("--check-only", action="store_true", help="write and check everything, train nothing")
    args = parser.parse_args(argv)

    out_dir = args.out_dir.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    runs_dir = out_dir / "runs"
    groups = args.groups or list(PAPER_GROUPS)
    out_dir.mkdir(parents=True, exist_ok=True)
    left_out = {}
    if "all" in groups:
        _, left_out = set_all_group(out_dir, data_dir, args.basin_file)
    elif args.basin_file is not None:
        sys.exit("--basin-file is only used with --groups all.")
    runs = list(all_runs(groups, args.seeds))

    print("=" * 100)
    print("Daily seq_length = 365 comparison: FSSTS-LSTM-365 vs persistent LSTM (homogeneous) vs (parallel)")
    print("=" * 100)
    code = code_info()
    for line in write_environment(out_dir, code):
        print("  " + line)
    if not code["has_parallel"]:
        sys.exit("\nThe installed neuralhydrology has no parallel persistent strategy. Install this repository, "
                 "branch parallel-training (see the top of this file).")
    if code["commit"] is None:
        print("  NOTE: neuralhydrology is not a git checkout, so the code version cannot be recorded.")
    if code["changed_code_files"]:
        print("  WARNING: the neuralhydrology code has uncommitted changes (listed above).")

    print("\nPeriods: training {train_start_date}-{train_end_date}, validation {validation_start_date}-"
          "{validation_end_date}, test {test_start_date}-{test_end_date}".format(**PERIODS))
    print("Basins:")
    for group in groups:
        spec = GROUPS[group]
        print(f"  {group:14s} {spec['title']}: {len(spec['basins'])} basins; inputs {', '.join(spec['dynamic_inputs'])}")
        if len(spec["basins"]) <= 20:
            print(f"                 {' '.join(spec['basins'])}")
        else:
            print(f"                 {' '.join(spec['basins'][:8])} ... (all in {basin_list_path(out_dir, group)})")
        if group == "all" and left_out:
            print(f"                 left out {len(left_out)} basin(s) without the data they need: "
                  f"{', '.join(list(left_out)[:10])}{' ...' if len(left_out) > 10 else ''} "
                  f"(see {basin_list_path(out_dir, group).with_name('seq365_all_basins_left_out.txt')})")
    print("Models (approximate optimizer updates per epoch, and in total):")
    for group in groups:
        parts = []
        for model in MODEL_ORDER:
            n = updates_per_epoch(group, model)
            parts.append(f"{MODELS[model]['label']} {n} x {model_epochs(model)} = {n * model_epochs(model)}")
        print(f"  {group:14s} " + "; ".join(parts))
    print(f"Seeds: {', '.join(str(s) for s in (args.seeds or SEEDS))}")

    paths = write_inputs(out_dir, data_dir, runs)
    print(f"\nWrote {len(paths)} configs to {out_dir / 'configs'} and the basin lists to {out_dir / 'basin_lists'}")
    problems = check_configs(paths)
    print("Configs: " + ("all load in NeuralHydrology and pass the persistent-state checks" if not problems
                         else "PROBLEMS\n  " + "\n  ".join(problems)))
    data_problems = check_data(data_dir, groups)
    print(f"Data in {data_dir}: " + ("every basin has the files, input columns and static attributes it needs"
                                    if not data_problems else "PROBLEMS\n  " + "\n  ".join(data_problems)))
    if problems or data_problems:
        sys.exit("\nFix the problems above first; nothing was trained.")

    jobs, complete, test_only, status_lines = [], 0, 0, []
    for group, model, seed in runs:
        run_dir, reason = find_complete_run(runs_dir, group, model, seed)
        if run_dir is not None:
            complete += 1
            continue
        trained = find_trained_run(runs_dir, group, model, seed)
        jobs.append((group, model, seed, paths[(group, model, seed)], trained))
        if trained is not None:
            test_only += 1
            status_lines.append(f"  {run_name(group, model, seed)}: test only ({trained.name} is trained)")
        elif reason != "never started":
            status_lines.append(f"  {run_name(group, model, seed)}: train again ({reason})")
    print(f"\nRuns: {len(runs)} selected, {complete} already complete, {test_only} to test only, "
          f"{len(jobs) - test_only} to train and test")
    if status_lines:
        print("\n".join(status_lines))
    results_cmd = f"python {Path(__file__).resolve().parent / 'parallel_persistent_make_seq365_results.py'} --out-dir {out_dir}"
    if args.check_only or not jobs:
        if not jobs:
            print(f"Nothing to run. Next: {results_cmd}")
        return

    print(f"Running on {'CPU' if args.gpus == [-1] else 'GPU ' + ', '.join(map(str, args.gpus))}, "
          f"{args.runs_per_gpu} at a time on each; logs in {out_dir / 'logs'}\n")
    failed = run_jobs(jobs, args.gpus, args.runs_per_gpu, runs_dir, out_dir / "logs")
    if failed:
        print(f"\n{len(failed)} run(s) failed:")
        print("\n".join(f"  {name}: {reason}" for name, reason in failed))
        print("Fix the cause (see the logs), then run the same command again; complete runs are kept.")
        sys.exit(1)
    print(f"\nAll {len(runs)} runs are complete. Next: {results_cmd}")


if __name__ == "__main__":
    if len(sys.argv) in (4, 5) and sys.argv[1] == "_worker":
        _worker(Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) == 5 else None)
    else:
        main()

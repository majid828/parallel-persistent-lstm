"""Tests of the HESS technical-note experiment set-up (test/test_configs/hess_note_run_experiments.py and
hess_note_make_results.py) and of the tester's per-time-stamp results for tiled multi-step outputs."""
import datetime as dt
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "test" / "test_configs"))
import hess_note_make_results as mr  # noqa: E402
import hess_note_run_experiments as rx  # noqa: E402

DATA_DIR = REPO / "test" / "test_data" / "camels_us"


def _days(start, end):
    parse = lambda s: dt.datetime.strptime(s, "%d/%m/%Y")  # noqa: E731
    return (parse(end) - parse(start)).days + 1


@pytest.mark.parametrize("setup", [rx.SETUP, rx.SMOKE], ids=["full", "smoke"])
def test_periods_are_whole_windows_at_both_resolutions(setup):
    p = setup["periods"]
    for start, end in [("train_start_date", "train_end_date"), ("validation_start_date", "validation_end_date"),
                       ("test_start_date", "test_end_date")]:
        n_days = _days(p[start], p[end])
        assert n_days % setup["window_daily"] == 0
        assert (24 * n_days) % setup["window_hourly"] == 0
    # periods in time order, without overlap (the evaluation warm-up is read from the forcing just before each period
    # start, whichever period that forcing belongs to)
    assert _days(p["train_end_date"], p["validation_start_date"]) >= 2
    assert _days(p["validation_end_date"], p["test_start_date"]) >= 2
    assert setup["warmup_daily"] % setup["window_daily"] == 0
    assert setup["warmup_hourly"] % setup["window_hourly"] == 0
    # hourly windows line up with the daily ones
    assert (24 * setup["window_daily"]) % setup["window_hourly"] == 0


def test_full_setup_numbers():
    p = rx.SETUP["periods"]
    assert _days(p["train_start_date"], p["train_end_date"]) == 13 * 365
    assert _days(p["validation_start_date"], p["validation_end_date"]) == 5 * 365
    assert _days(p["test_start_date"], p["test_end_date"]) == 10 * 365
    assert len(rx.STATIC_ATTRIBUTES) == 27 and len(set(rx.STATIC_ATTRIBUTES)) == 27
    assert len(rx.DYNAMIC_INPUTS) == 11


def test_every_config_loads_and_passes_the_persistent_checks(tmp_path):
    runs = list(rx.all_runs(rx.EXPERIMENTS, rx.MODEL_ORDER, seeds=[111], folds=[1]))
    assert len(runs) == 2 * len(rx.MODEL_ORDER)
    paths = rx.write_configs(tmp_path, DATA_DIR, runs)
    assert rx.check_configs(paths) == []


def test_default_models_are_the_five_of_the_note():
    assert rx.DEFAULT_MODELS == ["fssts_daily", "parallel_daily", "fssts_hourly", "parallel_hourly", "mts"]
    runs = list(rx.all_runs(rx.EXPERIMENTS, rx.DEFAULT_MODELS))
    assert sum(1 for r in runs if r[0] == "gauged") == 5 * 3
    assert sum(1 for r in runs if r[0] == "ungauged") == 5 * 12 * 3
    assert not any(r[2].startswith("homogeneous") for r in runs)


def test_models_differ_only_in_their_own_settings():
    shared = ["hidden_size", "output_dropout", "initial_forget_bias", "optimizer", "loss", "clip_gradient_norm",
              "epochs", "learning_rate", "static_attributes", "dynamic_inputs", "target_variables",
              "train_start_date", "train_end_date", "test_start_date", "test_end_date"]
    configs = {m: rx.model_config(m) for m in rx.MODEL_ORDER}
    for key in shared:
        values = [configs[m][key] if key != "hidden_size" or m != "mts" else configs[m][key]["1D"]
                  for m in rx.MODEL_ORDER]
        assert all(v == values[0] for v in values), key
    assert configs["parallel_hourly"]["training_strategy"] == "parallel"
    assert configs["homogeneous_daily"]["training_strategy"] == "homogeneous"
    assert configs["parallel_daily"]["persistent_gap_handling"] == "carry"


@pytest.mark.parametrize("n_basins,n_folds", [(516, 12), (4, 2), (13, 12)])
def test_folds_are_a_reproducible_partition(n_basins, n_folds):
    basins = [f"{i:08d}" for i in range(n_basins)]
    folds = rx.make_folds(basins, n_folds)
    assert set(folds) == set(basins)
    sizes = np.bincount(list(folds.values()))[1:]
    assert len(sizes) == n_folds and sizes.max() - sizes.min() <= 1
    assert rx.make_folds(list(reversed(basins)), n_folds) == folds


def test_unroll_of_date_time_step_results():
    # MTS-LSTM hourly branch: daily dates, time steps 0..23 are the hours of that day
    dates = pd.date_range("2001-01-01", periods=3, freq="1D")
    values = np.arange(72, dtype=float).reshape(3, 24)
    ds = xarray.Dataset({"q_obs": (("date", "time_step"), values), "q_sim": (("date", "time_step"), values + 0.5)},
                        coords={"date": dates, "time_step": np.arange(24)})
    df = mr.unroll(ds, "q", "1h")
    assert list(df.index) == list(pd.date_range("2001-01-01", periods=72, freq="1h"))
    assert np.allclose(df["obs"].to_numpy(), np.arange(72))
    # single-frequency model, 24 outputs per window: date = last hour, time steps -23..0
    ends = pd.date_range("2001-01-01 23:00", periods=3, freq="24h")
    ds = xarray.Dataset({"q_obs": (("date", "time_step"), values), "q_sim": (("date", "time_step"), values)},
                        coords={"date": ends, "time_step": np.arange(-23, 1)})
    df = mr.unroll(ds, "q", "1h")
    assert list(df.index) == list(pd.date_range("2001-01-01", periods=72, freq="1h"))


@pytest.fixture(scope="module")
def smoke_runs(tmp_path_factory):
    """Gauged smoke runs on the 4-basin test data with the default models (FSSTS-LSTM, MTS-LSTM and the parallel
    persistent-state LSTM, both resolutions) and the 3 seeds."""
    out = tmp_path_factory.mktemp("hess_smoke")
    cmd = [sys.executable, str(REPO / "test" / "test_configs" / "hess_note_run_experiments.py"), "--smoke-test",
           "--data-dir", str(DATA_DIR), "--out-dir", str(out), "--gpus", "-1", "-1",
           "--experiments", "gauged"]
    env = {"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}
    done = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return out


def _results(out, model):
    run_dir = sorted((out / "runs").glob(f"gauged__{model}__seed111_*"))[0]
    with (run_dir / "test" / "model_epoch001" / "test_results.p").open("rb") as fp:
        return pickle.load(fp)


@pytest.mark.parametrize("model,freq", [("fssts_hourly", "1h"), ("parallel_hourly", "1h"), ("parallel_daily", "1D")])
def test_every_test_time_step_is_predicted_exactly_once(smoke_runs, model, freq):
    start, end = mr.test_window(rx.SMOKE, freq)
    expected = pd.date_range(start, end, freq=freq)
    results = _results(smoke_runs, model)
    assert set(results) == set(rx.read_basin_file(rx.basin_dir(smoke_runs) / "all_basins.txt"))
    for basin, by_freq in results.items():
        xr = by_freq[freq]["xr"]
        assert "datetime" in xr.coords        # stored per time stamp
        stamps = pd.DatetimeIndex(xr["datetime"].values)
        assert stamps.is_unique
        assert list(stamps) == list(expected)


def test_tiled_outputs_are_scored_on_every_hour(smoke_runs):
    """The tester's NSE of the hourly FSSTS-LSTM equals the NSE over all hours of its stored series."""
    from neuralhydrology.evaluation.metrics import nse
    results = _results(smoke_runs, "fssts_hourly")
    for basin, by_freq in results.items():
        d = by_freq["1h"]
        df = mr.unroll(d["xr"], rx.TARGET, "1h").dropna()
        ours = float(nse(xarray.DataArray(df["obs"].to_numpy()), xarray.DataArray(df["sim"].to_numpy())))
        assert np.isclose(d["NSE"], ours, rtol=1e-5, atol=1e-6)


def test_results_script_runs_on_the_smoke_runs(smoke_runs):
    cmd = [sys.executable, str(REPO / "test" / "test_configs" / "hess_note_make_results.py"), "--smoke-test",
           "--out-dir", str(smoke_runs), "--experiments", "gauged"]
    env = {"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}
    done = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    text = (smoke_runs / "results" / "RESULTS.md").read_text()
    assert "## Gauged hourly (4 basins)" in text and "## Gauged daily (4 basins)" in text
    assert "not complete" not in text and "homogeneous" not in text.lower()
    per_basin = pd.read_csv(smoke_runs / "results" / "gauged_hourly" / "metrics_per_basin.csv", dtype={"basin": str})
    assert set(per_basin["model"]) == {"fssts_hourly", "mts", "parallel_hourly"}
    assert per_basin["n_steps"].min() > 0
    assert (per_basin["n_seeds"] == 3).all()
    for name in ["fig_nse_cdf.png", "fig_nse_differences.png", "fig_cost_accuracy.png", "fig_hydrograph_daily.png",
                 "fig_hydrograph_hourly.png"]:
        assert (smoke_runs / "results" / name).is_file(), name
    # every model read the same observations at the same time stamps (daily and hourly test)
    checks = [line for line in text.splitlines() if line.startswith("Check:")]
    assert len(checks) == 2
    for line in checks:
        difference = float(line.split("results: ")[1].split(" mm/h")[0])
        assert difference < 1e-6 and "another's: 0 (" in line, line


def test_ensemble_mean_is_the_mean_of_the_three_seeds(smoke_runs):
    """Recompute one basin's ensemble-mean NSE by hand from the three runs' stored predictions."""
    from neuralhydrology.evaluation.metrics import nse
    per_basin = pd.read_csv(smoke_runs / "results" / "gauged_hourly" / "metrics_per_basin.csv", dtype={"basin": str})
    row = per_basin[per_basin["model"] == "parallel_hourly"].iloc[0]
    start, end = mr.test_window(rx.SMOKE, "1h")
    sims, obs = [], None
    for seed in rx.EXPERIMENT_SEEDS["gauged"]:
        run_dir = sorted((smoke_runs / "runs").glob(f"gauged__parallel_hourly__seed{seed}_*"))[0]
        with (run_dir / "test" / "model_epoch001" / "test_results.p").open("rb") as fp:
            df = mr.unroll(pickle.load(fp)[row["basin"]]["1h"]["xr"], rx.TARGET, "1h").loc[start:end]
        sims.append(df["sim"])
        obs = df["obs"]
    ens = pd.concat(sims, axis=1).mean(axis=1)
    ok = obs.notna() & ens.notna()
    expected = float(nse(xarray.DataArray(obs[ok].to_numpy()), xarray.DataArray(ens[ok].to_numpy())))
    assert np.isclose(row["NSE"], expected, rtol=1e-5, atol=1e-6)


def _run_script(args, timeout=1800):
    cmd = [sys.executable, str(REPO / "test" / "test_configs" / "hess_note_run_experiments.py"), "--smoke-test",
           "--data-dir", str(DATA_DIR)] + args
    env = {"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}
    return subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)


def test_basin_subset_and_number_of_folds_are_stored_and_reused(tmp_path):
    out = tmp_path / "subset"
    done = _run_script(["--out-dir", str(out), "--n-basins", "3", "--n-folds", "3", "--gpus", "-1", "--check-only"])
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    basins = rx.read_basin_file(rx.basin_dir(out) / "all_basins.txt")
    assert len(basins) == 3 and basins == sorted(basins)
    assert set(basins) <= set(rx.read_basin_file(REPO / "test" / "test_data" / "4_basins_test_set.txt"))
    folds = rx.read_folds(out)
    assert set(folds) == set(basins) and sorted(folds.values()) == [1, 2, 3]
    assert rx.stored_n_folds(out) == 3
    assert "random subset of 3 of the 4 basins" in (rx.basin_dir(out) / "subset.txt").read_text()
    assert "Ungauged folds: 3 of 1-1 basins" in done.stdout
    assert len(list((out / "configs").glob("ungauged_fold*.yml"))) == 3 * len(rx.DEFAULT_MODELS) * 3
    assert len(list((out / "configs").glob("gauged__*.yml"))) == len(rx.DEFAULT_MODELS) * 3
    # the same subset again from the same seed
    again = tmp_path / "subset_again"
    assert _run_script(["--out-dir", str(again), "--n-basins", "3", "--n-folds", "3", "--gpus", "-1",
                        "--check-only"]).returncode == 0
    assert rx.read_basin_file(rx.basin_dir(again) / "all_basins.txt") == basins
    assert rx.read_folds(again) == folds
    # later calls reuse the stored basins and folds; other values need a new --out-dir
    done = _run_script(["--out-dir", str(out), "--gpus", "-1", "--check-only"])
    assert done.returncode == 0 and "Ungauged folds: 3 of 1-1 basins" in done.stdout
    assert rx.read_basin_file(rx.basin_dir(out) / "all_basins.txt") == basins
    done = _run_script(["--out-dir", str(out), "--n-basins", "4", "--gpus", "-1", "--check-only"])
    assert done.returncode != 0 and "new --out-dir" in done.stderr
    done = _run_script(["--out-dir", str(out), "--n-folds", "2", "--gpus", "-1", "--check-only"])
    assert done.returncode != 0 and "new --out-dir" in done.stderr
    done = _run_script(["--out-dir", str(out), "--folds", "4", "--gpus", "-1", "--check-only"])
    assert done.returncode != 0 and "--folds must be between 1 and 3" in done.stderr
    # impossible values
    assert _run_script(["--out-dir", str(tmp_path / "a"), "--n-basins", "5", "--gpus", "-1",
                        "--check-only"]).returncode != 0
    assert _run_script(["--out-dir", str(tmp_path / "b"), "--n-basins", "3", "--n-folds", "4", "--gpus", "-1",
                        "--check-only"]).returncode != 0


def test_results_script_uses_the_stored_number_of_folds(tmp_path):
    """Ungauged smoke runs with 3 folds (the smoke default is 2): every basin must be scored, from its own fold."""
    out = tmp_path / "ungauged3"
    models = ["fssts_daily", "parallel_daily"]
    done = _run_script(["--out-dir", str(out), "--n-folds", "3", "--n-basins", "3", "--gpus", "-1", "-1",
                        "--experiments", "ungauged", "--models"] + models + ["--seeds", "111"])
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    cmd = [sys.executable, str(REPO / "test" / "test_configs" / "hess_note_make_results.py"), "--smoke-test",
           "--out-dir", str(out), "--experiments", "ungauged", "--models"] + models + ["--allow-missing-seeds"]
    env = {"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}
    done = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    text = (out / "results" / "RESULTS.md").read_text()
    assert "## Ungauged daily (3 basins)" in text and "ungauged tests: 3 folds" in text
    per_basin = pd.read_csv(out / "results" / "ungauged_daily" / "metrics_per_basin.csv", dtype={"basin": str})
    folds = rx.read_folds(out)
    assert set(per_basin["basin"]) == set(folds)
    for _, row in per_basin.iterrows():
        assert int(row["fold"]) == folds[row["basin"]]

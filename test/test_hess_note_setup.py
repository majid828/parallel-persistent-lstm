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
    assert _days(p["train_start_date"], p["train_end_date"]) == 15 * 365
    assert _days(p["validation_start_date"], p["validation_end_date"]) == 3 * 365
    assert _days(p["test_start_date"], p["test_end_date"]) == 2 * 365
    # water years 1991-2005, 2006-2008 and 2009-2010 (trimmed by leap days to whole 365-d windows)
    assert (p["train_end_date"], p["validation_start_date"], p["test_start_date"], p["test_end_date"]) == \
        ("30/09/2005", "01/10/2005", "01/10/2008", "30/09/2010")
    assert len(rx.STATIC_ATTRIBUTES) == 27 and len(set(rx.STATIC_ATTRIBUTES)) == 27
    assert len(rx.DYNAMIC_INPUTS) == 11


def test_every_config_loads_and_passes_the_persistent_checks(tmp_path):
    runs = list(rx.all_runs(rx.MODEL_ORDER, seeds=[111]))
    assert len(runs) == len(rx.MODEL_ORDER)
    paths = rx.write_configs(tmp_path, DATA_DIR, runs)
    assert rx.check_configs(paths) == []
    for path in paths.values():   # trained, validated and (gauged test) tested on the training basins
        text = path.read_text()
        assert text.count(str(rx.train_basin_file(tmp_path))) == 3
        assert str(rx.ungauged_basin_file(tmp_path)) not in text


def test_default_models_are_the_five_of_the_note():
    assert rx.DEFAULT_MODELS == ["fssts_daily", "parallel_daily", "fssts_hourly", "parallel_hourly", "mts"]
    runs = list(rx.all_runs(rx.DEFAULT_MODELS))
    assert len(runs) == 5 * 3      # 15 training runs; each gives the gauged and the ungauged test
    assert not any(model.startswith("homogeneous") for model, _ in runs)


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
    """Smoke runs on the 4-basin test data with the default models (FSSTS-LSTM, MTS-LSTM and the parallel
    persistent-state LSTM, both resolutions) and the 3 seeds: 2 training basins and 2 held-out basins."""
    out = tmp_path_factory.mktemp("hess_smoke")
    cmd = [sys.executable, str(REPO / "test" / "test_configs" / "hess_note_run_experiments.py"), "--smoke-test",
           "--data-dir", str(DATA_DIR), "--out-dir", str(out), "--gpus", "-1", "-1"]
    env = {"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}
    done = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return out


def _results(out, model, experiment="gauged"):
    run_dir = sorted((out / "runs").glob(f"{experiment}__{model}__seed111_*"))[0]
    with (run_dir / "test" / "model_epoch001" / "test_results.p").open("rb") as fp:
        return pickle.load(fp)


@pytest.mark.parametrize("experiment", ["gauged", "ungauged"])
@pytest.mark.parametrize("model,freq", [("fssts_hourly", "1h"), ("parallel_hourly", "1h"), ("parallel_daily", "1D")])
def test_every_test_time_step_is_predicted_exactly_once(smoke_runs, model, freq, experiment):
    start, end = mr.test_window(rx.SMOKE, freq)
    expected = pd.date_range(start, end, freq=freq)
    results = _results(smoke_runs, model, experiment)
    assert set(results) == set(rx.read_basin_file(rx.basin_files(smoke_runs, experiment)[1]))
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
           "--out-dir", str(smoke_runs)]
    env = {"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}
    done = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    text = (smoke_runs / "results" / "RESULTS.md").read_text()
    for name in ["Gauged hourly", "Gauged daily", "Ungauged hourly", "Ungauged daily"]:
        assert f"## {name} (2 basins)" in text, name
    assert "2 training basins and 2 held-out basins" in text
    assert "not complete" not in text and "homogeneous" not in text.lower()
    train = set(rx.read_basin_file(rx.train_basin_file(smoke_runs)))
    held_out = set(rx.read_basin_file(rx.ungauged_basin_file(smoke_runs)))
    for test, basins in [("gauged_hourly", train), ("gauged_daily", train), ("ungauged_hourly", held_out),
                         ("ungauged_daily", held_out)]:
        per_basin = pd.read_csv(smoke_runs / "results" / test / "metrics_per_basin.csv", dtype={"basin": str})
        models = {"fssts_hourly", "mts", "parallel_hourly"} if test.endswith("hourly") else \
            {"fssts_daily", "mts", "parallel_daily"}
        assert set(per_basin["model"]) == models, test
        assert set(per_basin["basin"]) == basins, test
        assert per_basin["n_steps"].min() > 0
        assert (per_basin["n_seeds"] == 3).all()
    for name in ["fig_nse_cdf.png", "fig_nse_differences.png", "fig_cost_accuracy.png", "fig_hydrograph_daily.png",
                 "fig_hydrograph_hourly.png"]:
        assert (smoke_runs / "results" / name).is_file(), name
    # every model read the same observations at the same time stamps (daily and hourly test)
    checks = [line for line in text.splitlines() if line.startswith("Check:")]
    assert len(checks) == 4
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
    for seed in rx.SEEDS:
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


def test_training_and_held_out_basins_are_disjoint_stored_and_reused(tmp_path):
    out = tmp_path / "split"
    done = _run_script(["--out-dir", str(out), "--n-basins", "2", "--n-ungauged-basins", "2", "--gpus", "-1",
                        "--check-only"])
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    train = rx.read_basin_file(rx.train_basin_file(out))
    held_out = rx.read_basin_file(rx.ungauged_basin_file(out))
    four = set(rx.read_basin_file(REPO / "test" / "test_data" / "4_basins_test_set.txt"))
    assert len(train) == 2 and len(held_out) == 2 and not set(train) & set(held_out)
    assert set(train) | set(held_out) == four
    assert train == sorted(train) and held_out == sorted(held_out)
    assert "Training basins (gauged test): 2" in done.stdout
    assert "Held-out basins (ungauged test, never used in training): 2" in done.stdout
    assert "Training runs (model x seed): 15 selected" in done.stdout
    assert len(list((out / "configs").glob("*.yml"))) == 15
    # the same split again from the same seeds
    again = tmp_path / "split_again"
    assert _run_script(["--out-dir", str(again), "--n-basins", "2", "--n-ungauged-basins", "2", "--gpus", "-1",
                        "--check-only"]).returncode == 0
    assert rx.read_basin_file(rx.train_basin_file(again)) == train
    assert rx.read_basin_file(rx.ungauged_basin_file(again)) == held_out
    # later calls reuse the stored lists; other numbers need a new --out-dir
    done = _run_script(["--out-dir", str(out), "--gpus", "-1", "--check-only"])
    assert done.returncode == 0 and "Training basins (gauged test): 2" in done.stdout
    for extra in (["--n-basins", "3"], ["--n-ungauged-basins", "1"]):
        done = _run_script(["--out-dir", str(out), "--gpus", "-1", "--check-only"] + extra)
        assert done.returncode != 0 and "new --out-dir" in done.stderr, extra
    # without --n-basins: the held-out basins are drawn first, all others train
    rest = tmp_path / "rest"
    done = _run_script(["--out-dir", str(rest), "--n-ungauged-basins", "1", "--gpus", "-1", "--check-only"])
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert len(rx.read_basin_file(rx.train_basin_file(rest))) == 3
    assert len(rx.read_basin_file(rx.ungauged_basin_file(rest))) == 1
    # impossible numbers, and an out-dir of the earlier cross-validation set-up
    assert _run_script(["--out-dir", str(tmp_path / "a"), "--n-basins", "3", "--n-ungauged-basins", "2",
                        "--gpus", "-1", "--check-only"]).returncode != 0
    old = tmp_path / "old" / "basin_lists"
    old.mkdir(parents=True)
    (old / "all_basins.txt").write_text("01022500\n")
    done = _run_script(["--out-dir", str(old.parent), "--gpus", "-1", "--check-only"])
    assert done.returncode != 0 and "cross-validation" in done.stderr


def test_ungauged_test_uses_the_trained_model_on_the_held_out_basins(smoke_runs):
    held_out = set(rx.read_basin_file(rx.ungauged_basin_file(smoke_runs)))
    for model in rx.DEFAULT_MODELS:
        for seed in rx.SEEDS:
            trained, _ = rx.find_complete_run(smoke_runs / "runs", "gauged", model, seed, smoke_runs, rx.SMOKE)
            ungauged, _ = rx.find_complete_run(smoke_runs / "runs", "ungauged", model, seed, smoke_runs, rx.SMOKE)
            assert trained is not None and ungauged is not None
            assert ungauged == rx.ungauged_run_of(trained)
            # the same weights and the same scaler as the training run
            weights = "model_epoch001.pt"
            assert (ungauged / weights).read_bytes() == (trained / weights).read_bytes()
            scaler = "train_data/train_data_scaler.yml"
            assert (ungauged / scaler).read_text() == (trained / scaler).read_text()
            assert sorted(p.name for p in ungauged.glob("model_epoch*.pt")) == [weights]
            with (ungauged / "test" / "model_epoch001" / "test_results.p").open("rb") as fp:
                assert set(pickle.load(fp)) == held_out


def test_a_missing_ungauged_test_is_redone_without_training(smoke_runs):
    """Runs last: delete one ungauged test; the same command then only re-tests that trained run."""
    import shutil
    trained, _ = rx.find_complete_run(smoke_runs / "runs", "gauged", "parallel_daily", 222, smoke_runs, rx.SMOKE)
    shutil.rmtree(rx.ungauged_run_of(trained))
    done = _run_script(["--out-dir", str(smoke_runs), "--gpus", "-1", "--check-only"])
    assert done.returncode == 0
    assert "14 complete (gauged and ungauged test), 1 to test only, 0 to train and test" in done.stdout
    assert "parallel_daily__seed222: ungauged test only" in done.stdout
    done = _run_script(["--out-dir", str(smoke_runs), "--gpus", "-1"])
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert "test     parallel_daily__seed222 on cpu (ungauged only)" in done.stdout
    assert rx.find_complete_run(smoke_runs / "runs", "gauged", "parallel_daily", 222, smoke_runs,
                                rx.SMOKE)[0] == trained   # not trained again
    assert rx.find_complete_run(smoke_runs / "runs", "ungauged", "parallel_daily", 222, smoke_runs,
                                rx.SMOKE)[0] is not None


def test_snow_filter_draws_only_snow_influenced_basins(tmp_path):
    # frac_snow of the 4 test basins: 01022500 0.245, 01547700 0.156, 02064000 0.061, 03015500 0.192
    out = tmp_path / "snow"
    done = _run_script(["--out-dir", str(out), "--min-frac-snow", "0.15", "--n-basins", "2", "--n-ungauged-basins",
                        "1", "--gpus", "-1", "--check-only"])
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    drawn = rx.read_basin_file(rx.train_basin_file(out)) + rx.read_basin_file(rx.ungauged_basin_file(out))
    assert sorted(drawn) == ["01022500", "01547700", "03015500"]
    assert "frac_snow >= 0.15" in (rx.basin_dir(out) / "subset.txt").read_text()
    # the stored lists are checked against a later threshold; too few basins stop with a message
    done = _run_script(["--out-dir", str(out), "--min-frac-snow", "0.2", "--gpus", "-1", "--check-only"])
    assert done.returncode != 0 and "frac_snow below 0.2" in done.stderr
    done = _run_script(["--out-dir", str(tmp_path / "few"), "--min-frac-snow", "0.3", "--n-basins", "2",
                        "--n-ungauged-basins", "1", "--gpus", "-1", "--check-only"])
    assert done.returncode != 0 and "only 0 basins with complete data and frac_snow >= 0.3" in done.stderr


def test_ungauged_only_hourly_experiment_with_training_time(tmp_path):
    """The hourly set-up of the note: snow basins, three hourly models, scored only on the held-out basins."""
    out = tmp_path / "hourly"
    models = ["fssts_hourly", "parallel_hourly", "mts"]
    done = _run_script(["--out-dir", str(out), "--min-frac-snow", "0.15", "--n-basins", "2", "--n-ungauged-basins",
                        "1", "--skip-gauged-test", "--gpus", "-1", "-1", "--models"] + models)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert "9 selected" in done.stdout and "complete fssts_hourly__seed111, ungauged test" in done.stdout
    for model in models:
        for seed in rx.SEEDS:
            trained = rx.find_training_run(out / "runs", model, seed, out, rx.SMOKE)
            assert trained is not None and not (trained / "test").exists()      # no gauged test
            assert rx.find_complete_run(out / "runs", "ungauged", model, seed, out, rx.SMOKE)[0] is not None
    # running again finds everything complete
    done = _run_script(["--out-dir", str(out), "--skip-gauged-test", "--gpus", "-1", "--models"] + models +
                       ["--check-only"])
    assert "9 complete (ungauged test)" in done.stdout
    cmd = [sys.executable, str(REPO / "test" / "test_configs" / "hess_note_make_results.py"), "--smoke-test",
           "--out-dir", str(out), "--experiments", "ungauged", "--models"] + models
    env = {"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}
    done = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    text = (out / "results" / "RESULTS.md").read_text()
    assert "## Ungauged hourly (1 basins)" in text
    assert "Ungauged daily" not in text and "Gauged" not in text      # MTS-LSTM's daily output is not reported
    held_out = set(rx.read_basin_file(rx.ungauged_basin_file(out)))
    per_basin = pd.read_csv(out / "results" / "ungauged_hourly" / "metrics_per_basin.csv", dtype={"basin": str})
    assert set(per_basin["basin"]) == held_out and set(per_basin["model"]) == set(models)
    assert (per_basin["n_seeds"] == 3).all()
    cost = pd.read_csv(out / "results" / "training_cost.csv")
    assert sorted(cost["model"]) == sorted(models) and (cost["runs"] == 3).all()
    assert (cost["hours_per_run"] > 0).all()
    for name in ["fig_nse_cdf.png", "fig_nse_differences.png", "fig_cost_accuracy.png"]:
        assert (out / "results" / name).is_file(), name


def test_cdf_legend_gives_median_nse_and_training_time(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = []
    monkeypatch.setattr(plt, "close", lambda fig: labels.extend(
        t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()))
    per_basin = pd.DataFrame({"experiment": "ungauged", "resolution": "1D", "basin": ["a", "b", "a", "b"],
                              "model": ["fssts_daily", "fssts_daily", "parallel_daily", "parallel_daily"],
                              "NSE": [0.5, 0.7, 0.6, 0.8]})
    mr.plot_cdfs(per_basin, tmp_path / "cdf.png", {"fssts_daily": 1.25, "parallel_daily": 0.2})
    assert labels == ["Parallel persistent LSTM: median = 0.70 (12 min/run)", "FSSTS-LSTM: median = 0.60 (1.2 h/run)",
                      "CDF = 0.5", "NSE = 0", "NSE = 0.5"]
    assert (tmp_path / "cdf.pdf").is_file()

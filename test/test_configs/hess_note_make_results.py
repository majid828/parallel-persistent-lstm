#!/usr/bin/env python
"""
Make the tables, statistics and figures of the HESS technical note from the runs of hess_note_run_experiments.py.

Four tests: gauged daily, gauged hourly, ungauged daily, ungauged hourly. Models compared in each test (default):
FSSTS-LSTM, MTS-LSTM and the parallel persistent-state LSTM (the homogeneous persistent-state LSTM is added when it was
run and is named with --models). For each test and model:

  1. The test predictions of the 3 seeds (111, 222, 333) are averaged time step by time step (ensemble mean; a seed
     without a value at a time step is left out of that step's mean). Gauged tests: the training basins; ungauged
     tests: the held-out basins, never used in training, scored with the same 3 trained models.
  2. Metrics of the ensemble mean per basin on the test period, with NeuralHydrology's implementations, on the time
     steps where observation and prediction are both available: NSE, KGE, Pearson r, Alpha-NSE (sigma_sim/sigma_obs),
     Beta-KGE (mu_sim/mu_obs), FHV (top 2 % flows, %), FLV (bottom 30 %, %), Peak-Timing (mean absolute lag, in time
     steps; search window +-3 days for daily and +-12 h for hourly series, NeuralHydrology's defaults). MTS-LSTM is
     scored on its daily and on its hourly output.
  3. Only basins with results from every model of a test are compared.
  4. Per test: the median over basins per model; the seed spread (median NSE of each single seed); a paired two-sided
     Wilcoxon signed-rank test of the parallel persistent-state LSTM against each other model on the per-basin values
     (for FHV, FLV and Peak-Timing the absolute value, for Alpha-NSE and Beta-KGE the distance to 1, so that smaller is
     better), with Holm's correction over the comparisons of each metric (two with the default models); the share of
     basins where the parallel model is better.
  5. Training cost per model: optimizer updates per epoch (estimate of the run script), median seconds per epoch and
     median training hours per run, from the runs' output.log.
  6. Check: the observations read from every model's results must agree at every time step (all models read the same
     data; the results of different models are stored through different code paths, so differences at float32
     rounding level, below 1e-6 mm/h, are expected); RESULTS.md reports the largest difference and the number of time
     steps observed in one model's results but missing in another's.

Figures (PNG, 400 dpi, two-column width 7.2 in):
  fig_nse_cdf.png (.pdf)   CDF of the per-basin NSE, one panel per test, one line per model
  fig_nse_differences.png  per-basin NSE of the parallel model minus each other model, one panel per test (box:
                           quartiles and median; whiskers: 1.5 x interquartile range; points beyond not drawn)
  fig_cost_accuracy.png    median NSE (gauged tests) against training hours per run
  fig_hydrograph_daily.png / fig_hydrograph_hourly.png
                           observed and ensemble-mean simulated discharge of a representative gauged basin (the basin
                           whose NSE with the parallel model is closest to that model's median): the water year with
                           the largest daily flow, and 10 days around the largest hourly peak

Writes <out-dir>/results/: RESULTS.md (every table), the figures, training_cost.csv, metrics_per_basin_all.csv and one
folder per test with the per-basin metrics, the per-seed NSE and the statistics.

Usage
  PYTHONPATH=$PWD python test/test_configs/hess_note_make_results.py --out-dir ~/hess_note
  ... --experiments gauged                 # only the gauged tests
  ... --allow-missing-seeds                # use the complete runs of a model even if some seeds or folds are missing
  ... --hydrograph-basin 01022500          # draw the hydrographs for this basin instead
"""
import argparse
import pickle
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hess_note_run_experiments as rx  # noqa: E402  (settings, names, folds and the check for complete runs)

METRICS = ["NSE", "KGE", "Pearson-r", "Alpha-NSE", "Beta-KGE", "FHV", "FLV", "Peak-Timing"]
# how a per-basin value is turned into "smaller is better" for the paired tests
DISTANCE = {"NSE": lambda v: -v, "KGE": lambda v: -v, "Pearson-r": lambda v: -v, "Alpha-NSE": lambda v: np.abs(v - 1),
            "Beta-KGE": lambda v: np.abs(v - 1), "FHV": np.abs, "FLV": np.abs, "Peak-Timing": np.abs}
RESOLUTIONS = {"1D": {"name": "daily", "models": ["fssts_daily", "mts", "homogeneous_daily", "parallel_daily"],
                      "parallel": "parallel_daily"},
               "1h": {"name": "hourly", "models": ["fssts_hourly", "mts", "homogeneous_hourly", "parallel_hourly"],
                      "parallel": "parallel_hourly"}}
LOG_EPOCH = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+: Epoch (\d+) average loss")
LOG_START = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+: ### Folder structure created")
# Okabe-Ito colours (colour-vision safe) and line styles, one per model family; observations in black
STYLE = {"fssts": ("#E69F00", "-"), "mts": ("#56B4E9", "--"), "homogeneous": ("#009E73", "-."),
         "parallel": ("#D55E00", "-")}
TESTS = [("gauged", "1D"), ("gauged", "1h"), ("ungauged", "1D"), ("ungauged", "1h")]


def family(model: str) -> str:
    return model.split("_")[0]


def label(model: str) -> str:
    return rx.MODELS[model]["label"]


def test_name(experiment: str, freq: str) -> str:
    return f"{experiment.capitalize()} {RESOLUTIONS[freq]['name']}"


# =====================================================================================================================
# Reading the runs
# =====================================================================================================================

def unroll(xr_ds, target: str, freq: str) -> pd.DataFrame:
    """Observed and simulated series of one basin, indexed by time stamp. Results stored per time stamp ('datetime')
    are used as they are; results stored as (date, time_step) are unrolled with time stamp = date + time_step * freq."""
    sim = xr_ds[f"{target}_sim"]
    if "samples" in sim.dims:
        sim = sim.mean(dim="samples")
    obs = xr_ds[f"{target}_obs"]
    if "datetime" in xr_ds.coords:
        df = pd.DataFrame({"obs": obs.to_series(), "sim": sim.to_series()})
        df.index = pd.DatetimeIndex(df.index)
        return df
    dates = pd.DatetimeIndex(xr_ds.coords["date"].values)
    steps = np.asarray(xr_ds.coords["time_step"].values, dtype=np.int64)
    stamps = (dates.values[:, None] + steps[None, :] * pd.Timedelta(freq).to_timedelta64()).reshape(-1)
    df = pd.DataFrame({"obs": obs.transpose("date", "time_step").values.reshape(-1),
                       "sim": sim.transpose("date", "time_step").values.reshape(-1)}, index=pd.DatetimeIndex(stamps))
    df = df[df["sim"].notna() | df["obs"].notna()]
    return df.groupby(level=0).mean()


def seconds_per_epoch_and_hours(run_dir: Path):
    """Median seconds between consecutive epoch lines (validation included) and training hours of a run."""
    log = run_dir / "output.log"
    stamps, start = [], None
    if log.is_file():
        for line in log.read_text().splitlines():
            m = LOG_EPOCH.match(line)
            if m:
                stamps.append(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
            elif start is None:
                m = LOG_START.match(line)
                if m:
                    start = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    sec = float(np.median([(b - a).total_seconds() for a, b in zip(stamps[:-1], stamps[1:])])) \
        if len(stamps) > 1 else np.nan
    hours = (stamps[-1] - start).total_seconds() / 3600 if stamps and start else np.nan
    return sec, hours


def find_runs(out_dir: Path, experiment: str, model: str, setup: dict):
    """{seed: run_dir} of the complete runs of one test and the list of missing ones. The ungauged test of a seed is
    always the one of that seed's gauged (training) run."""
    runs, missing = {}, []
    for seed in rx.SEEDS:
        run_dir, reason = rx.find_complete_run(out_dir / "runs", experiment, model, seed, out_dir, setup)
        if run_dir is None:
            missing.append(f"{rx.run_name(experiment, model, seed)} ({reason})")
        else:
            runs[seed] = run_dir
    return runs, missing


def load_results(run_dir: Path) -> dict:
    weights = sorted(run_dir.glob("model_epoch*.pt"))
    epoch = int(weights[-1].name[-6:-3])
    with (run_dir / "test" / f"model_epoch{epoch:03d}" / "test_results.p").open("rb") as fp:
        return pickle.load(fp)


# =====================================================================================================================
# Scoring
# =====================================================================================================================

def test_window(setup: dict, freq: str):
    p = setup["periods"]
    start = pd.Timestamp(datetime.strptime(p["test_start_date"], "%d/%m/%Y"))
    end = pd.Timestamp(datetime.strptime(p["test_end_date"], "%d/%m/%Y"))
    if freq == "1h":
        end = end + pd.Timedelta(hours=23)
    return start, end


def basin_metrics(obs: pd.Series, sim: pd.Series, freq: str, metrics=METRICS) -> dict:
    """NeuralHydrology's metrics, each on the time steps where both series are finite (NaN if a metric cannot be
    computed, e.g. FLV for a basin with zero flow)."""
    import xarray
    from neuralhydrology.evaluation.metrics import calculate_metrics
    from neuralhydrology.utils.errors import AllNaNError
    both = obs.notna() & sim.notna()
    out = {m: np.nan for m in metrics}
    out["n_steps"] = int(both.sum())
    if out["n_steps"] < 2:
        return out
    # the full regular time axis is passed: NeuralHydrology drops the missing pairs itself, and its peak timing needs
    # the time stamps to skip peaks next to gaps
    o = xarray.DataArray(obs.to_numpy(float), coords={"datetime": obs.index}, dims="datetime")
    s = xarray.DataArray(sim.to_numpy(float), coords={"datetime": sim.index}, dims="datetime")
    for metric in metrics:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out.update(calculate_metrics(o, s, metrics=[metric], resolution=freq, datetime_coord="datetime"))
        except (AllNaNError, ValueError, ZeroDivisionError, FloatingPointError):
            pass
    return out


def process_model(experiment: str, model: str, freq: str, runs: dict, setup: dict, obs_ref: dict, check: dict):
    """Ensemble-mean metrics per basin, NSE per seed, and (gauged) the ensemble-mean series (float32) of one model in
    one test. runs: {seed: run_dir}."""
    start, end = test_window(setup, freq)
    index = pd.date_range(start, end, freq=freq)
    ens_rows, seed_rows, series = [], [], {}
    if runs:
        results = {seed: load_results(run_dir) for seed, run_dir in runs.items()}
        basins = sorted(set().union(*[set(r) for r in results.values()]))
        for basin in basins:
            obs, sims = None, {}
            for seed, res in results.items():
                if basin not in res or freq not in res[basin]:
                    continue
                df = unroll(res[basin][freq]["xr"], rx.TARGET, freq).reindex(index)
                sims[seed] = df["sim"]
                obs = df["obs"] if obs is None else obs.combine_first(df["obs"])
            if obs is None:
                continue
            sims = pd.DataFrame(sims)
            ens = sims.mean(axis=1, skipna=True)
            # every model reads the same observations: check it
            if basin in obs_ref:
                ref = obs_ref[basin].astype(float)
                both = ref.notna() & obs.notna()
                diff = float(np.max(np.abs(ref[both].to_numpy() - obs[both].to_numpy()))) if both.any() else 0.0
                check["max_abs_obs_difference"] = max(check.get("max_abs_obs_difference", 0.0), diff)
                check["obs_missing_in_a_model"] = check.get("obs_missing_in_a_model", 0) + \
                    int((ref.notna() != obs.notna()).sum())
            else:
                obs_ref[basin] = obs.astype("float32")
            ens_rows.append({"experiment": experiment, "resolution": freq, "model": model, "basin": basin,
                             "n_seeds": sims.shape[1],
                             **basin_metrics(obs, ens, freq)})
            for seed in sims:
                seed_rows.append({"experiment": experiment, "resolution": freq, "model": model, "basin": basin,
                                  "seed": int(seed), **basin_metrics(obs, sims[seed], freq, metrics=["NSE"])})
            if experiment == "gauged":
                series[basin] = ens.astype("float32")
        del results
    return pd.DataFrame(ens_rows), pd.DataFrame(seed_rows), series


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def paired_tests(per_basin: pd.DataFrame, parallel: str) -> pd.DataFrame:
    """Parallel persistent-state LSTM against every other model of the test, per metric."""
    from scipy.stats import wilcoxon
    rows = []
    for metric in METRICS:
        wide = per_basin.pivot(index="basin", columns="model", values=metric)
        if parallel not in wide:
            continue
        block = []
        for other in [m for m in wide.columns if m != parallel]:
            pair = wide[[parallel, other]].dropna()
            d_par, d_other = DISTANCE[metric](pair[parallel].to_numpy()), DISTANCE[metric](pair[other].to_numpy())
            diff = d_other - d_par                                   # > 0: parallel better
            if len(pair) == 0:
                p = np.nan
            elif not np.any(diff != 0):
                p = 1.0
            else:
                p = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
            block.append({"metric": metric, "versus": other, "n_basins": len(pair),
                          "median_parallel": float(np.median(pair[parallel])) if len(pair) else np.nan,
                          "median_other": float(np.median(pair[other])) if len(pair) else np.nan,
                          "share_parallel_better": float(np.mean(diff > 0)) if len(pair) else np.nan,
                          "p_value": p})
        if block:
            adj = holm([b["p_value"] if np.isfinite(b["p_value"]) else 1.0 for b in block])
            for b, a in zip(block, adj):
                b["p_holm"] = float(a)
        rows += block
    return pd.DataFrame(rows)


# =====================================================================================================================
# Figures
# =====================================================================================================================

def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400})
    return plt


def tests_present(per_basin: pd.DataFrame):
    """(experiment, freq) of the tests with results, in the order of TESTS."""
    return [t for t in TESTS if ((per_basin["experiment"] == t[0]) & (per_basin["resolution"] == t[1])).any()]


def panel_grid(plt, n: int, width: float, height_per_row: float, **kwargs):
    """n panels: one row of n (n <= 2) or two columns; returns (fig, flat list of the n axes)."""
    cols = 1 if n == 1 else 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(width if cols == 2 else width / 1.6, height_per_row * rows),
                             squeeze=False, **kwargs)
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


CDF_NAMES = {"fssts": "FSSTS-LSTM", "mts": "MTS-LSTM", "parallel": "Parallel persistent LSTM",
             "homogeneous": "Homogeneous persistent LSTM"}
CDF_ORDER = ["parallel", "mts", "fssts", "homogeneous"]


def format_run_time(hours) -> str:
    if hours is None or not np.isfinite(hours):
        return ""
    if hours * 60 < 1:
        return "<1 min/run"
    return f"{hours * 60:.0f} min/run" if hours < 1 else f"{hours:.1f} h/run"


def plot_cdfs(per_basin: pd.DataFrame, path: Path, hours: dict = None, xmin: float = 0.0):
    """NSE CDFs over basins, one panel per test that was run: CDF (y) against NSE (x), one line per model, each
    model's median as a dashed vertical line in its colour, reference lines at CDF = 0.5 and NSE = 0 and 0.5. The
    legend gives each model's median NSE and its median training time per run (hours: {model: hours per run}). The
    NSE axis starts at xmin; basins below it still count in the CDF and their number is noted in the panel."""
    plt = _pyplot()
    tests = tests_present(per_basin)
    cols = 1 if len(tests) == 1 else 2
    rows = (len(tests) + cols - 1) // cols
    with plt.rc_context({"font.size": 12, "font.weight": "bold", "axes.labelweight": "bold",
                         "axes.titleweight": "bold", "xtick.labelsize": 13, "ytick.labelsize": 13}):
        fig, axes = plt.subplots(rows, cols, figsize=(8.5 * cols, 6 * rows), squeeze=False)
        flat = list(axes.flat)
        for ax in flat[len(tests):]:
            ax.set_visible(False)
        for ax, (experiment, freq), letter in zip(flat, tests, "abcd"):
            sub = per_basin[(per_basin["experiment"] == experiment) & (per_basin["resolution"] == freq)]
            models = sorted([m for m in RESOLUTIONS[freq]["models"] if (sub["model"] == m).any()],
                            key=lambda m: CDF_ORDER.index(family(m)))
            below = []
            for model in models:
                values = np.sort(sub.loc[sub["model"] == model, "NSE"].dropna().to_numpy())
                if len(values) == 0:
                    continue
                colour = STYLE[family(model)][0]
                median = float(np.median(values))
                time = format_run_time((hours or {}).get(model))
                ax.plot(values, np.arange(1, len(values) + 1) / len(values), color=colour, linewidth=2.5,
                        label=f"{CDF_NAMES[family(model)]}: median = {median:.2f}" + (f" ({time})" if time else ""))
                ax.axvline(median, color=colour, linestyle="--", linewidth=1.5)
                if (values < xmin).any():
                    below.append(f"{CDF_NAMES[family(model)]} {int((values < xmin).sum())}")
            ax.axhline(0.5, color="black", linestyle="--", linewidth=1.5, label="CDF = 0.5")
            ax.axvline(0.0, color="black", linestyle=":", linewidth=1.5, label="NSE = 0")
            ax.axvline(0.5, color="black", linestyle=":", linewidth=1.5, label="NSE = 0.5")
            ax.set_xlim(xmin, 1.0)
            ax.set_ylim(0.0, 1.02)
            ax.set_xlabel("NSE", fontsize=15)
            ax.set_ylabel("CDF", fontsize=15)
            ax.set_title(("" if len(tests) == 1 else f"({letter}) ")
                         + f"NSE CDF \u2014 {test_name(experiment, freq)} test basins ({sub['basin'].nunique()})",
                         fontsize=15)
            ax.grid(alpha=0.3)
            ax.legend(loc="upper left", fontsize=10.5, framealpha=0.9)
            if below:
                ax.text(0.99, 0.02, f"basins with NSE < {xmin:g} (not shown, counted in the CDF): "
                        + ", ".join(below), transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                        fontweight="normal", color="0.3", bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        fig.savefig(Path(path).with_suffix(".pdf"))
        plt.close(fig)


def plot_differences(per_basin: pd.DataFrame, path: Path):
    """Per-basin NSE of the parallel model minus each other model (positive: parallel better), one panel per test."""
    plt = _pyplot()
    tests = tests_present(per_basin)
    fig, axes = panel_grid(plt, len(tests), 7.2, 2.7)
    for ax, (experiment, freq), letter in zip(axes, tests, "abcd"):
        sub = per_basin[(per_basin["experiment"] == experiment) & (per_basin["resolution"] == freq)]
        wide = sub.pivot(index="basin", columns="model", values="NSE")
        par = RESOLUTIONS[freq]["parallel"]
        others = [m for m in RESOLUTIONS[freq]["models"] if m != par and m in wide]
        if len(tests) > 1:
            ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold", ha="right")
        ax.set_title(f"{test_name(experiment, freq)} ({len(wide)} basins)", loc="left")
        ax.axhline(0, color="black", linewidth=0.8)
        if par in wide and others:
            diffs = [(wide[par] - wide[o]).dropna().to_numpy() for o in others]
            box = ax.boxplot(diffs, widths=0.55, showfliers=False, patch_artist=True,
                             medianprops={"color": "black", "linewidth": 1.2})
            for patch, other in zip(box["boxes"], others):
                patch.set_facecolor(STYLE[family(other)][0])
                patch.set_alpha(0.6)
            # tick label: the other model, and the share of basins where the parallel model has the higher NSE
            ax.set_xticks(range(1, len(others) + 1),
                          [f"vs {label(o)}\n({np.mean(d > 0) * 100:.0f} % of basins better)"
                           for o, d in zip(others, diffs)])
        else:
            ax.set_xticks([])
            ax.text(0.5, 0.5, "no complete runs", transform=ax.transAxes, ha="center", color="0.4")
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        ax.set_ylabel("NSE of parallel model minus\nNSE of other model (per basin)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_cost_accuracy(table: pd.DataFrame, path: Path):
    """Median NSE of each test against median training hours per run, one panel per test that was run."""
    plt = _pyplot()
    tests = tests_present(table)
    fig, axes = panel_grid(plt, len(tests), 7.2, 2.8)
    for ax, (experiment, freq), letter in zip(axes, tests, "abcd"):
        sub = table[(table["experiment"] == experiment) & (table["resolution"] == freq)]
        for _, row in sub.iterrows():
            colour, _ = STYLE[family(row["model"])]
            ax.scatter(row["hours_per_run"], row["NSE"], color=colour, s=28, zorder=3)
            ax.annotate(label(row["model"]), (row["hours_per_run"], row["NSE"]), textcoords="offset points",
                        xytext=(4, 3), fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("Training time per run (h, log scale)")
        ax.set_ylabel("Median NSE")
        if len(tests) > 1:
            ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold", ha="right")
        ax.set_title(test_name(experiment, freq), loc="left")
        ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def representative_basin(per_basin: pd.DataFrame, freq: str):
    """Gauged basin whose NSE with the parallel model is closest to that model's median NSE."""
    sub = per_basin[(per_basin["experiment"] == "gauged") & (per_basin["resolution"] == freq)
                    & (per_basin["model"] == RESOLUTIONS[freq]["parallel"])].dropna(subset=["NSE"])
    if sub.empty:
        return None
    return sub.loc[(sub["NSE"] - sub["NSE"].median()).abs().idxmin(), "basin"]


def plot_hydrograph(basin: str, freq: str, obs: pd.Series, sims: dict, per_basin: pd.DataFrame, path: Path):
    """Observed and ensemble-mean simulated discharge of one gauged basin: the water year (1 Oct - 30 Sep) with the
    largest daily flow, or 10 days around the largest hourly peak (3 days before, 7 after)."""
    plt = _pyplot()
    obs = obs.astype(float)
    peak = obs.idxmax()
    if freq == "1D":
        wy_start = pd.Timestamp(peak.year if peak.month >= 10 else peak.year - 1, 10, 1)
        window = (wy_start, wy_start + pd.DateOffset(years=1) - pd.Timedelta(days=1))
    else:
        window = (peak - pd.Timedelta(days=3), peak + pd.Timedelta(days=7))
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.plot(obs.loc[window[0]:window[1]], color="black", linewidth=1.4, label="Observed")
    sub = per_basin[(per_basin["experiment"] == "gauged") & (per_basin["resolution"] == freq)
                    & (per_basin["basin"] == basin)].set_index("model")
    for model in RESOLUTIONS[freq]["models"]:
        if model not in sims:
            continue
        colour, ls = STYLE[family(model)]
        nse = sub.loc[model, "NSE"] if model in sub.index else np.nan
        ax.plot(sims[model].astype(float).loc[window[0]:window[1]], color=colour, linestyle=ls, linewidth=1.1,
                label=f"{label(model)} (NSE {nse:.2f})")
    ax.set_ylabel("Discharge (mm h$^{-1}$" + (", daily mean)" if freq == "1D" else ")"))
    ax.grid(alpha=0.25, linewidth=0.5)
    # legend above the axes, so that it never covers the hydrograph
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, borderaxespad=0.0,
              title=f"Basin {basin}, gauged {RESOLUTIONS[freq]['name']} test, ensemble mean of 3 seeds "
                    f"(NSE over the whole test period)", title_fontsize=7, alignment="left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# =====================================================================================================================
# Main
# =====================================================================================================================

def fmt(x, digits=3):
    if isinstance(x, (float, np.floating)):
        return "" if not np.isfinite(x) else f"{x:.{digits}f}"
    return str(x)


def md_table(df: pd.DataFrame) -> list:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return lines + [""]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("hess_note"), help="same --out-dir as the run script")
    parser.add_argument("--experiments", nargs="+", choices=rx.EXPERIMENTS, default=rx.EXPERIMENTS)
    parser.add_argument("--models", nargs="+", choices=rx.MODEL_ORDER, default=rx.DEFAULT_MODELS,
                        help=f"models to compare (default: {' '.join(rx.DEFAULT_MODELS)})")
    parser.add_argument("--cdf-xmin", type=float, default=0.0,
                        help="left end of the NSE axis of the CDF figure (default 0; e.g. -1 to show more basins)")
    parser.add_argument("--allow-missing-seeds", action="store_true",
                        help="use the complete runs of a model even if some seeds are missing")
    parser.add_argument("--hydrograph-basin", default=None, help="basin of the hydrograph figures (8-digit id)")
    parser.add_argument("--smoke-test", action="store_true", help="results of a --smoke-test run")
    args = parser.parse_args(argv)
    setup = rx.SMOKE if args.smoke_test else rx.SETUP
    out_dir = args.out_dir.expanduser().resolve()
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    n_basins = len(rx.read_basin_file(rx.train_basin_file(out_dir)))
    n_held_out = len(rx.read_basin_file(rx.ungauged_basin_file(out_dir)))

    md = ["# HESS technical note: results", "",
          f"Made {datetime.now():%Y-%m-%d %H:%M} by hess_note_make_results.py from `{out_dir / 'runs'}`.", ""]
    env = out_dir / "environment.txt"
    if env.is_file():
        md += ["Environment of the runs:", "", "```", env.read_text().strip(), "```", ""]
    subset = rx.basin_dir(out_dir) / "subset.txt"
    md += [f"Basins: {n_basins} training basins and {n_held_out} held-out basins, never used in training (ungauged "
           f"tests)" + (f"; {subset.read_text().strip()}" if subset.is_file() else "") + ".", ""]
    md += ["Values: metrics of the ensemble mean (the 3 seeds averaged time step by time step) per basin on the test "
           "period, median over the basins that every model of the test has. FHV and FLV in %, Peak-Timing in time "
           "steps (days or hours). Wilcoxon: parallel persistent-state LSTM against each other model, paired, "
           "two-sided, Holm-corrected over the comparisons of a metric; share_parallel_better = share of basins "
           "where the parallel model is better (NSE, KGE, r larger; |FHV|, |FLV|, |Peak-Timing|, |Alpha-NSE - 1|, "
           "|Beta-KGE - 1| smaller).", ""]

    all_basin, cost_rows, series_store = [], [], {}
    for experiment in args.experiments:
        runs = {}
        for model in [m for m in rx.MODEL_ORDER if m in args.models]:
            found, missing = find_runs(out_dir, experiment, model, setup)
            if missing and not args.allow_missing_seeds:
                found = {}
            if found:
                runs[model] = found
            if found and model not in {row["model"] for row in cost_rows}:
                # training time of the training runs (the ungauged test trains nothing)
                trained = [rx.find_training_run(out_dir / "runs", model, seed, out_dir, setup) for seed in found]
                timing = [seconds_per_epoch_and_hours(r) for r in trained if r is not None]
                updates, steps = rx.cost(model, n_basins, setup)
                cost_rows.append({"model": model, "runs": len(timing),
                                  "updates_per_epoch": updates, "steps_per_update": steps,
                                  "sec_per_epoch": float(np.nanmedian([t[0] for t in timing])),
                                  "hours_per_run": float(np.nanmedian([t[1] for t in timing])),
                                  "train_hours_total": float(np.nansum([t[1] for t in timing]))})
            if missing:
                md += [f"- {experiment} {model}: {len(missing)} run(s) not complete"
                       + ("" if args.allow_missing_seeds else " -- model left out (use --allow-missing-seeds)")
                       + f", e.g. {missing[0]}"]
        md += [""]
        for freq, spec in RESOLUTIONS.items():
            if spec["parallel"] not in args.models:   # e.g. MTS-LSTM's daily output in an hourly-only experiment
                continue
            name = test_name(experiment, freq)
            models = [m for m in spec["models"] if m in runs]
            if not models:
                md += [f"## {name}: no complete runs", ""]
                continue
            obs_ref, check, ens_parts, seed_parts, sims = {}, {}, [], [], {}
            for model in models:
                print(f"{name}: {model} ...", flush=True)
                ens, seeds, series = process_model(experiment, model, freq, runs[model], setup, obs_ref, check)
                ens_parts.append(ens)
                seed_parts.append(seeds)
                if series:
                    sims[model] = series
            per_basin = pd.concat(ens_parts, ignore_index=True)
            per_seed = pd.concat(seed_parts, ignore_index=True)
            # compare only basins that every model of the test has
            counts = per_basin.groupby("basin")["model"].nunique()
            common = sorted(counts[counts == len(models)].index)
            per_basin = per_basin[per_basin["basin"].isin(common)]
            per_seed = per_seed[per_seed["basin"].isin(common)]
            out = res_dir / f"{experiment}_{spec['name']}"
            out.mkdir(exist_ok=True)
            per_basin.to_csv(out / "metrics_per_basin.csv", index=False, float_format="%.6g")
            per_seed.to_csv(out / "nse_per_seed.csv", index=False, float_format="%.6g")
            all_basin.append(per_basin)
            if experiment == "gauged":
                series_store[freq] = {"obs": obs_ref, "sims": sims}
            med = per_basin.groupby("model")[METRICS].median().reindex(models)
            med.insert(0, "model", [label(m) for m in models])
            spread = (per_seed.groupby(["model", "seed"])["NSE"].median().groupby("model")
                      .agg(["mean", "min", "max"]).reindex(models))
            spread.insert(0, "model", [label(m) for m in models])
            md += [f"## {name} ({len(common)} basins)", "", "Median over basins:", ""] + \
                md_table(med.reset_index(drop=True))
            md += ["Seed spread: median NSE over basins of each single seed (mean, min, max over the 3 seeds):", ""] + \
                md_table(spread.reset_index(drop=True))
            if spec["parallel"] in models and len(models) > 1:
                tests = paired_tests(per_basin, spec["parallel"])
                tests.to_csv(out / "wilcoxon_parallel_vs_others.csv", index=False, float_format="%.6g")
                show = tests.copy()
                show["versus"] = show["versus"].map(label)
                md += ["Parallel persistent-state LSTM against the others:", ""] + md_table(show)
            md += [f"Check: largest difference between the observations read from the models' results: "
                   f"{check.get('max_abs_obs_difference', 0.0):.3g} mm/h; time steps observed in one model's results "
                   f"and missing in another's: {check.get('obs_missing_in_a_model', 0)} (expected: a difference at "
                   f"float32 rounding level, below 1e-6, and 0 missing time steps).", ""]
    if all_basin:
        per_basin = pd.concat(all_basin, ignore_index=True)
        per_basin.to_csv(res_dir / "metrics_per_basin_all.csv", index=False, float_format="%.6g")
        hours = {row["model"]: row["hours_per_run"] for row in cost_rows}
        plot_cdfs(per_basin, res_dir / "fig_nse_cdf.png", hours, args.cdf_xmin)
        plot_differences(per_basin, res_dir / "fig_nse_differences.png")
        md += ["## Figures", "", "- `fig_nse_cdf.png`: NSE CDFs, one panel per test; the legend gives each model's "
               "median NSE and its median training time per run (over the seeds, from output.log; MTS-LSTM: one run "
               "for both resolutions).",
               "- `fig_nse_differences.png`: per-basin NSE of the parallel model minus each other model."]
        for freq, store in series_store.items():
            basin = args.hydrograph_basin or representative_basin(per_basin, freq)
            if basin is None or basin not in store["obs"]:
                continue
            name = RESOLUTIONS[freq]["name"]
            plot_hydrograph(basin, freq, store["obs"][basin],
                            {m: s[basin] for m, s in store["sims"].items() if basin in s}, per_basin,
                            res_dir / f"fig_hydrograph_{name}.png")
            md += [f"- `fig_hydrograph_{name}.png`: basin {basin}, gauged {name} test."]
        md += [""]
    if cost_rows:
        cost = pd.DataFrame(cost_rows)
        cost.to_csv(res_dir / "training_cost.csv", index=False, float_format="%.6g")
        show = cost.copy()
        show["model"] = [f"{m} ({label(m)})" for m in show["model"]]
        md += ["## Training cost", "", "Training runs (one per model and seed; both tests use the same trained "
               "model). updates_per_epoch and steps_per_update: estimates of the run script (training basins). "
               "sec_per_epoch (validation epochs included) and hours_per_run: medians over the runs, from output.log "
               "(training only, no testing); train_hours_total: sum over the runs. Runs that shared a GPU with other "
               "runs took longer than alone.", ""] + md_table(show)
        if all_basin:
            med = per_basin.groupby(["experiment", "resolution", "model"])["NSE"].median().reset_index()
            joined = med.merge(cost[["model", "hours_per_run"]], on="model")
            plot_cost_accuracy(joined, res_dir / "fig_cost_accuracy.png")
            md += ["- `fig_cost_accuracy.png`: median NSE of each test against training hours per run.", ""]
    (res_dir / "RESULTS.md").write_text("\n".join(md) + "\n")
    print(f"Written: {res_dir / 'RESULTS.md'}")


if __name__ == "__main__":
    main()

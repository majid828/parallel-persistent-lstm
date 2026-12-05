#!/usr/bin/env python
"""
Make the tables, statistics and figures of the HESS technical note from the runs of hess_note_run_experiments.py.

For every experiment (gauged, ungauged), resolution (daily, hourly) and model:

  1. The test predictions of the seeds are averaged time step by time step (ensemble mean). In the ungauged experiment
     each basin's predictions come from the runs of the fold in which it was held out.
  2. Metrics per basin on the test period, with NeuralHydrology's implementations: NSE, KGE, Pearson r, Alpha-NSE
     (sigma_sim/sigma_obs), Beta-KGE (mu_sim/mu_obs), FHV (top 2 % flows), FLV (bottom 30 %), Peak-Timing (window
     +-3 days daily, +-12 h hourly; NeuralHydrology defaults). MTS-LSTM is scored on its daily and its hourly output.
  3. Only basins with results from every model of that experiment and resolution are compared.
  4. Median over basins per model; the seed spread (median NSE of each single seed); a paired two-sided Wilcoxon
     signed-rank test of the parallel persistent-state LSTM against each other model on the per-basin values (for FHV,
     FLV, Peak-Timing the absolute value, for Alpha-NSE and Beta-KGE the distance to 1, so that smaller is better),
     with Holm's correction over the three comparisons of each metric; the share of basins where the parallel model
     is better.
  5. Training cost: optimizer updates per epoch (estimate of the run script), median seconds per epoch and total
     training hours per run, from the runs' output.log.

Writes <out-dir>/results/: RESULTS.md (every table), one folder per experiment and resolution with the per-basin
metrics, the per-seed metrics and the statistics as CSV files, fig_nse_cdf.png (2 x 2 panels) and
fig_cost_accuracy.png.

Usage
  PYTHONPATH=$PWD python test/test_configs/hess_note_make_results.py --out-dir ~/hess_note
  ... --experiments gauged                 # only the gauged runs
  ... --allow-missing-seeds                # use the complete seeds of a model even if others are missing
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
# Okabe-Ito colours (colour-vision safe) and line styles, one per model
STYLE = {"fssts": ("#E69F00", "-"), "mts": ("#56B4E9", "--"), "homogeneous": ("#009E73", "-."),
         "parallel": ("#D55E00", "-")}


def family(model: str) -> str:
    return model.split("_")[0]


def label(model: str) -> str:
    return rx.MODELS[model]["label"]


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
        return pd.DataFrame({"obs": obs.to_series(), "sim": sim.to_series()})
    dates = pd.DatetimeIndex(xr_ds.coords["date"].values)
    steps = np.asarray(xr_ds.coords["time_step"].values, dtype=np.int64)
    stamps = (dates.values[:, None] + steps[None, :] * pd.Timedelta(freq).to_timedelta64()).reshape(-1)
    df = pd.DataFrame({"obs": obs.transpose("date", "time_step").values.reshape(-1),
                       "sim": sim.transpose("date", "time_step").values.reshape(-1)}, index=pd.DatetimeIndex(stamps))
    df = df[df["sim"].notna() | df["obs"].notna()]
    return df.groupby(level=0).mean()


def seconds_per_epoch_and_hours(run_dir: Path):
    """Median seconds between consecutive epoch lines (validation included) and total training hours of a run."""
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
    """{(fold, seed): run_dir} of the complete runs and the list of missing ones."""
    runs, missing = {}, []
    folds = [None] if experiment == "gauged" else list(range(1, setup["n_folds"] + 1))
    for fold in folds:
        for seed in rx.EXPERIMENT_SEEDS[experiment]:
            run_dir, reason = rx.find_complete_run(out_dir / "runs", experiment, fold, model, seed, out_dir, setup)
            if run_dir is None:
                missing.append(f"{rx.run_name(experiment, fold, model, seed)} ({reason})")
            else:
                runs[(fold, seed)] = run_dir
    return runs, missing


def load_model(runs: dict, freq: str) -> dict:
    """{basin: DataFrame(obs, sim_<seed> ...)} of one model at one frequency, over all folds."""
    series = {}
    for (fold, seed), run_dir in sorted(runs.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1])):
        weights = sorted(run_dir.glob("model_epoch*.pt"))
        epoch = int(weights[-1].name[-6:-3])
        with (run_dir / "test" / f"model_epoch{epoch:03d}" / "test_results.p").open("rb") as fp:
            results = pickle.load(fp)
        for basin, by_freq in results.items():
            if freq not in by_freq:
                continue
            df = unroll(by_freq[freq]["xr"], rx.TARGET, freq)
            entry = series.setdefault(basin, {"obs": df["obs"], "sims": {}})
            entry["sims"][seed] = df["sim"]
    return {b: pd.concat([e["obs"].rename("obs"), pd.DataFrame(e["sims"]).add_prefix("sim_")], axis=1)
            for b, e in series.items()}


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


def basin_metrics(obs: pd.Series, sim: pd.Series, freq: str) -> dict:
    """NeuralHydrology's metrics on the time steps where both series are finite."""
    import xarray
    from neuralhydrology.evaluation.metrics import calculate_metrics
    from neuralhydrology.utils.errors import AllNaNError
    pair = pd.concat([obs.rename("o"), sim.rename("s")], axis=1).dropna()
    out = {m: np.nan for m in METRICS}
    out["n_steps"] = len(pair)
    if len(pair) < 2:
        return out
    full = pd.concat([obs.rename("o"), sim.rename("s")], axis=1)   # keep the time axis regular for peak timing
    o = xarray.DataArray(full["o"].to_numpy(float), coords={"datetime": full.index}, dims="datetime")
    s = xarray.DataArray(full["s"].to_numpy(float), coords={"datetime": full.index}, dims="datetime")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # e.g. all-NaN slices inside the peak search
            out.update(calculate_metrics(o, s, metrics=METRICS, resolution=freq, datetime_coord="datetime"))
    except (AllNaNError, ValueError, ZeroDivisionError):
        pass
    return out


def score(experiment: str, freq: str, data: dict, setup: dict):
    """Per-basin metrics of the ensemble mean, per-seed metrics, and the common basins."""
    start, end = test_window(setup, freq)
    models = list(data)
    common = sorted(set.intersection(*[set(d) for d in data.values()]))
    ens_rows, seed_rows = [], []
    for basin in common:
        for model in models:
            df = data[model][basin].loc[start:end]
            sims = df.filter(like="sim_")
            ens_rows.append({"experiment": experiment, "resolution": freq, "model": model, "basin": basin,
                             "n_seeds": sims.shape[1], **basin_metrics(df["obs"], sims.mean(axis=1, skipna=True),
                                                                       freq)})
            for col in sims:
                seed_rows.append({"experiment": experiment, "resolution": freq, "model": model, "basin": basin,
                                  "seed": int(col[4:]), **basin_metrics(df["obs"], sims[col], freq)})
    return pd.DataFrame(ens_rows), pd.DataFrame(seed_rows), common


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
    """Parallel persistent-state LSTM against every other model, per metric."""
    from scipy.stats import wilcoxon
    rows = []
    for metric in METRICS:
        wide = per_basin.pivot(index="basin", columns="model", values=metric)
        others = [m for m in wide.columns if m != parallel]
        block = []
        for other in others:
            pair = wide[[parallel, other]].dropna()
            d_par, d_other = DISTANCE[metric](pair[parallel].to_numpy()), DISTANCE[metric](pair[other].to_numpy())
            diff = d_other - d_par                                   # > 0: parallel better
            try:
                p = wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue if np.any(diff != 0) else 1.0
            except ValueError:
                p = np.nan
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


def plot_cdfs(per_basin: pd.DataFrame, path: Path):
    """NSE CDFs over basins: rows gauged/ungauged, columns daily/hourly. Basins with NSE < -1 are counted in each
    curve's start (the x axis starts at -1)."""
    plt = _pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey=True)
    letters = iter("abcd")
    for i, experiment in enumerate(rx.EXPERIMENTS):
        for j, freq in enumerate(RESOLUTIONS):
            ax = axes[i, j]
            sub = per_basin[(per_basin["experiment"] == experiment) & (per_basin["resolution"] == freq)]
            ax.text(-0.02, 1.04, f"({next(letters)})", transform=ax.transAxes, fontweight="bold", ha="right")
            if sub.empty:
                ax.text(0.5, 0.5, "no complete runs", transform=ax.transAxes, ha="center", color="0.4")
            for model in RESOLUTIONS[freq]["models"]:
                values = np.sort(sub.loc[sub["model"] == model, "NSE"].dropna().to_numpy())
                if len(values) == 0:
                    continue
                colour, ls = STYLE[family(model)]
                ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", color=colour,
                        linestyle=ls, linewidth=1.3, label=f"{label(model)} ({np.median(values):.3f})")
            n = sub["basin"].nunique()
            ax.set_title(f"{experiment.capitalize()}, {RESOLUTIONS[freq]['name']} ({n} basins)", loc="left")
            ax.set_xlim(-1.0, 1.0)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.25, linewidth=0.5)
            if not sub.empty:
                ax.legend(loc="upper left", title="model (median NSE)", title_fontsize=7)
    for ax in axes[1, :]:
        ax.set_xlabel("NSE (test period)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative share of basins")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_cost_accuracy(table: pd.DataFrame, path: Path):
    """Median NSE (gauged) against median training hours per run, one panel per resolution."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, freq in zip(axes, RESOLUTIONS):
        sub = table[(table["experiment"] == "gauged") & (table["resolution"] == freq)]
        for _, row in sub.iterrows():
            colour, _ = STYLE[family(row["model"])]
            ax.scatter(row["hours_per_run"], row["NSE"], color=colour, s=28, zorder=3)
            ax.annotate(label(row["model"]), (row["hours_per_run"], row["NSE"]), textcoords="offset points",
                        xytext=(4, 3), fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("Training time per run (h, log scale)")
        ax.set_ylabel("Median NSE, gauged test")
        ax.set_title(f"{RESOLUTIONS[freq]['name'].capitalize()}", loc="left")
        ax.grid(alpha=0.25, linewidth=0.5)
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
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return lines + [""]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("hess_note"), help="same --out-dir as the run script")
    parser.add_argument("--experiments", nargs="+", choices=rx.EXPERIMENTS, default=rx.EXPERIMENTS)
    parser.add_argument("--allow-missing-seeds", action="store_true",
                        help="use the complete runs of a model even if some seeds or folds are missing")
    parser.add_argument("--smoke-test", action="store_true", help="results of a --smoke-test run")
    args = parser.parse_args(argv)
    setup = rx.SMOKE if args.smoke_test else rx.SETUP
    out_dir = args.out_dir.expanduser().resolve()
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    md = ["# HESS technical note: results", "",
          f"Made {datetime.now():%Y-%m-%d %H:%M} by hess_note_make_results.py from `{out_dir / 'runs'}`.", ""]
    env = out_dir / "environment.txt"
    if env.is_file():
        md += ["Environment of the runs:", "", "```", env.read_text().strip(), "```", ""]
    md += ["Values: metrics of the ensemble mean (seeds averaged time step by time step) per basin on the test period, "
           "median over the basins that every model of the panel has. Peak-Timing in time steps (days or hours). "
           "Wilcoxon: parallel persistent-state LSTM against each other model, two-sided, Holm-corrected over the "
           "three comparisons of a metric; 'share better' = share of basins where the parallel model is better "
           "(|FHV|, |FLV|, |Peak-Timing|, |Alpha-NSE - 1|, |Beta-KGE - 1| smaller; NSE, KGE, r larger).", ""]

    all_basin, all_seed, cost_rows = [], [], []
    n_basins = len(rx.read_basin_file(rx.basin_dir(out_dir) / "all_basins.txt"))
    for experiment in args.experiments:
        runs = {}
        for model in rx.MODEL_ORDER:
            found, missing = find_runs(out_dir, experiment, model, setup)
            if missing and not args.allow_missing_seeds:
                found = {}
            if found:
                runs[model] = found
            if missing:
                md += [f"- {experiment} {model}: {len(missing)} run(s) not complete"
                       + ("" if args.allow_missing_seeds else " -- model left out (use --allow-missing-seeds)")
                       + f", e.g. {missing[0]}"]
            if found:
                timing = [seconds_per_epoch_and_hours(r) for r in found.values()]
                updates, steps = rx.cost(model, n_basins, setup)
                cost_rows.append({"experiment": experiment, "model": model, "runs": len(found),
                                  "updates_per_epoch": updates, "steps_per_update": steps,
                                  "sec_per_epoch": float(np.nanmedian([t[0] for t in timing])),
                                  "hours_per_run": float(np.nanmedian([t[1] for t in timing])),
                                  "train_hours_total": float(np.nansum([t[1] for t in timing]))})
        md += [""]
        for freq, spec in RESOLUTIONS.items():
            models = [m for m in spec["models"] if m in runs]
            print(f"{experiment} {spec['name']}: reading {len(models)} model(s) ...", flush=True)
            if not models:
                md += [f"## {experiment.capitalize()}, {spec['name']}: no complete runs", ""]
                continue
            data = {m: load_model(runs[m], freq) for m in models}
            per_basin, per_seed, common = score(experiment, freq, data, setup)
            out = res_dir / f"{experiment}_{spec['name']}"
            out.mkdir(exist_ok=True)
            per_basin.to_csv(out / "metrics_per_basin.csv", index=False, float_format="%.6g")
            per_seed.to_csv(out / "metrics_per_seed.csv", index=False, float_format="%.6g")
            all_basin.append(per_basin)
            all_seed.append(per_seed)
            med = per_basin.groupby("model")[METRICS].median().reindex(models)
            med.insert(0, "model", [label(m) for m in models])
            spread = (per_seed.groupby(["model", "seed"])["NSE"].median().groupby("model")
                      .agg(["mean", "min", "max"]).reindex(models))
            spread.insert(0, "model", [label(m) for m in models])
            md += [f"## {experiment.capitalize()}, {spec['name']} ({len(common)} basins)", "",
                   "Median over basins:", ""] + md_table(med.reset_index(drop=True))
            md += ["Seed spread of the median NSE (single seeds):", ""] + \
                md_table(spread.reset_index(drop=True).rename(columns={"mean": "mean", "min": "min", "max": "max"}))
            if spec["parallel"] in models and len(models) > 1:
                tests = paired_tests(per_basin, spec["parallel"])
                tests.to_csv(out / "wilcoxon_parallel_vs_others.csv", index=False, float_format="%.6g")
                show = tests.copy()
                show["versus"] = show["versus"].map(label)
                md += ["Parallel persistent-state LSTM against the others:", ""] + md_table(show)
    if all_basin:
        per_basin = pd.concat(all_basin, ignore_index=True)
        per_basin.to_csv(res_dir / "metrics_per_basin_all.csv", index=False, float_format="%.6g")
        plot_cdfs(per_basin, res_dir / "fig_nse_cdf.png")
        md += ["Figure: `fig_nse_cdf.png` (NSE CDFs).", ""]
    if cost_rows:
        cost = pd.DataFrame(cost_rows)
        cost.to_csv(res_dir / "training_cost.csv", index=False, float_format="%.6g")
        show = cost.copy()
        show["model"] = [f"{m} ({label(m)})" for m in show["model"]]
        md += ["## Training cost", "", "Updates per epoch and steps per update: estimates of the run script for the "
               "gauged experiment. Seconds per epoch (validation epochs included) and hours per run: medians over the "
               "runs, from output.log.", ""] + md_table(show)
        if all_basin:
            med = (per_basin.groupby(["experiment", "resolution", "model"])["NSE"].median().reset_index())
            joined = med.merge(cost[["experiment", "model", "hours_per_run"]], on=["experiment", "model"])
            plot_cost_accuracy(joined, res_dir / "fig_cost_accuracy.png")
            md += ["Figure: `fig_cost_accuracy.png` (median NSE against training time).", ""]
    (res_dir / "RESULTS.md").write_text("\n".join(md) + "\n")
    print(f"Written: {res_dir / 'RESULTS.md'}")


if __name__ == "__main__":
    main()

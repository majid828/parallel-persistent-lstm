#!/usr/bin/env python
"""
Make the results of the daily seq_length = 365 comparison (parallel_persistent_run_seq365_comparison.py):

    FSSTS-LSTM-365  vs  Persistent LSTM (homogeneous)  vs  Persistent LSTM (parallel)

for each basin group, as the manuscript's results were made (majid828/persistent-lstm-paper-analysis,
Results_Section_3.2.py and 3.3.py, and make_paper_results.py in this folder):

  1. For every model and basin, the simulated series of the seeds are averaged time step by time step (seeds without a
     value at a time step are left out of that step's mean). No prediction is clipped.
  2. NSE, KGE, Pearson r, Alpha-NSE, Beta-NSE and KGE beta are computed from that mean against the observations, on the
     days where both are available, over the whole test period (the same days for all three models).
  3. The table value is the median over the group's basins.

Also: which model wins in how many basins (head-to-head), the seed-to-seed spread, and the training time per epoch.
The figures are drawn in the style of the manuscript's daily figures (Figs. 5-7 and 9b-c): hydrographs of the seed
mean and the NSE CDF over the basins.

Usage
  python parallel_persistent_make_seq365_results.py --out-dir ~/seq365_comparison             # same --out-dir as parallel_persistent_run_seq365_comparison.py
  python parallel_persistent_make_seq365_results.py --out-dir ~/seq365_comparison --all-hydrographs   # a hydrograph for every basin
  python parallel_persistent_make_seq365_results.py --out-dir ~/seq365_comparison --allow-missing-seeds   # e.g. after --seeds 555
  python parallel_persistent_make_seq365_results.py --out-dir ~/seq365_comparison --groups all   # the all-basins runs

Basins that NeuralHydrology's tester left out of a run (no usable data in the test period) are left out of every
model's scores, so all three models are always compared on the same basins; RESULTS.md says how many.

Writes to <out-dir>/results/: RESULTS.md (all tables), and one folder per basin group with the table, the head-to-head
table, the metrics of every basin and of every seed, the seed spread, the hydrograph data and the figures.
parallel_persistent_run_seq365_comparison.py must be in the same folder as this file: the basins, seeds and models are read from it.
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parallel_persistent_run_seq365_comparison as rsc  # noqa: E402  (basins, seeds, models and the check for complete runs)

METRICS = ["NSE", "KGE", "Pearson-r", "Alpha-NSE", "Beta-NSE", "Beta-KGE"]
TABLE_ROWS = ["NSE", "KGE", "Pearson-r", "Alpha-NSE", "Beta-NSE", "KGE beta", "sec/epoch"]
ALIASES = {"KGE beta": "Beta-KGE"}

# Hydrographs drawn by default: the basins of the manuscript's daily hydrograph figures (Figs. 5, 6 and 7)
FIGURE_BASINS = {"nonstationary": ["13331500", "08014500"], "snow_pnw": ["12040500"]}

# Figure style of the manuscript's daily figures (Results_Section_3.2.py and 3.3.py, as in make_paper_results.py):
# matplotlib's built-in default style, DejaVu Sans, then these settings.
BASE_RC = {"font.family": "DejaVu Sans"}
RC_DAILY = {"font.size": 18, "axes.titlesize": 22, "axes.labelsize": 22, "axes.labelweight": "bold",
            "legend.fontsize": 17, "legend.title_fontsize": 17, "xtick.labelsize": 18, "ytick.labelsize": 18,
            "xtick.direction": "in", "ytick.direction": "in", "axes.linewidth": 1.8, "savefig.dpi": 400}
STYLE_DAILY = {"dpi": 400, "figsize": (22, 8), "cdf_figsize": (11, 8), "linewidth": 2.8}
# observed and FSSTS-365 as in the manuscript, the homogeneous persistent LSTM in the manuscript's persistent orange,
# the parallel persistent LSTM in green
COLOURS = {"observed": "#9467bd", "fssts_365": "#08519c", "persistent_homogeneous": "#ff7f0e",
           "persistent_parallel": "#2ca02c"}
LINESTYLES = {"fssts_365": "--", "persistent_homogeneous": "-.", "persistent_parallel": ":"}
LABELS = {"fssts_365": "FSSTS LSTM (Seq-365 d)", "persistent_homogeneous": "Persistent LSTM (homogeneous)",
          "persistent_parallel": "Persistent LSTM (parallel)"}

LOG_EPOCH = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+: Epoch (\d+) average loss")


def label(model: str) -> str:
    return rsc.MODELS[model]["label"]


# =====================================================================================================================
# Reading the runs
# =====================================================================================================================

def model_series(xr_ds, target: str) -> pd.DataFrame:
    """Observed and simulated daily series of one basin as a DataFrame indexed by date.

    Persistent-state results store one value per time stamp ('datetime'); the other models store (date, time_step)
    with one time step per day."""
    sim = xr_ds[f"{target}_sim"]
    if "samples" in sim.dims:
        sim = sim.mean(dim="samples")
    obs = xr_ds[f"{target}_obs"]
    if "date" not in xr_ds.coords:
        return pd.DataFrame({"obs": obs.to_series(), "sim": sim.to_series()})
    obs, sim = obs.isel(time_step=-1), sim.isel(time_step=-1)
    index = pd.DatetimeIndex(xr_ds.coords["date"].values)
    return pd.DataFrame({"obs": obs.values.ravel(), "sim": sim.values.ravel()}, index=index)


def seconds_per_epoch(run_dir: Path) -> float:
    """Median time between consecutive 'Epoch N average loss' lines of the run's output.log (validation included)."""
    stamps = []
    log = run_dir / "output.log"
    if log.is_file():
        for line in log.read_text().splitlines():
            m = LOG_EPOCH.match(line)
            if m:
                stamps.append(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    if len(stamps) < 2:
        return np.nan
    return float(np.median([(b - a).total_seconds() for a, b in zip(stamps[:-1], stamps[1:])]))


def load_group(runs_dir: Path, group: str, seeds, allow_missing: bool):
    """Every model's per-seed test series of one basin group."""
    import pickle
    from neuralhydrology.utils.config import Config

    spec = rsc.GROUPS[group]
    data, missing = {}, []
    for model in rsc.MODEL_ORDER:
        runs = {}
        for seed in seeds:
            run_dir, reason = rsc.find_complete_run(runs_dir, group, model, seed)
            if run_dir is None:
                missing.append(f"{rsc.run_name(group, model, seed)} ({reason})")
            else:
                runs[seed] = run_dir
        if runs:
            data[model] = {"runs": runs}
    if (missing and not allow_missing) or not data:
        return None, missing

    for model, d in data.items():
        cfg = Config(next(iter(d["runs"].values())) / "config.yml")
        target = cfg.target_variables[0]
        epoch = cfg.epochs
        series = {}
        for seed, run_dir in d["runs"].items():
            with (run_dir / "test" / f"model_epoch{epoch:03d}" / "test_results.p").open("rb") as fp:
                results = pickle.load(fp)
            for basin in spec["basins"]:
                if basin not in results:      # no usable data in the test period: left out by the tester
                    continue
                freq = list(results[basin].keys())[0]
                s = model_series(results[basin][freq]["xr"], target)
                series.setdefault(basin, {"obs": s["obs"], "sims": {}})["sims"][seed] = s["sim"]
        for basin, sb in series.items():
            sb["sims"] = pd.DataFrame(sb["sims"])
        d.update({"target": target, "series": series,
                  "sec_per_epoch": float(np.nanmedian([seconds_per_epoch(r) for r in d["runs"].values()])),
                  "commits": sorted({str(Config(r / "config.yml").as_dict().get("commit_hash"))
                                     for r in d["runs"].values()})})
    return data, missing


# =====================================================================================================================
# Scoring
# =====================================================================================================================

def test_window():
    parse = lambda s: pd.Timestamp(datetime.strptime(s, "%d/%m/%Y"))  # noqa: E731
    return parse(rsc.PERIODS["test_start_date"]), parse(rsc.PERIODS["test_end_date"])


def paper_metrics(obs: pd.Series, sim: pd.Series, ddof: int = 0) -> dict:
    """NSE, KGE (Gupta et al. 2009), Pearson r, Alpha-NSE, Beta-NSE and KGE beta on the days where both the observation
    and the simulation are finite, as in the manuscript's analysis scripts (population standard deviations)."""
    pair = pd.concat([obs.rename("o"), sim.rename("s")], axis=1).dropna()
    out = {k: np.nan for k in METRICS}
    out.update({"n_days": len(pair), "first": pair.index.min() if len(pair) else None,
                "last": pair.index.max() if len(pair) else None})
    if len(pair) < 2:
        return out
    o, s = pair["o"].to_numpy(float), pair["s"].to_numpy(float)
    mo, ms, so, ss = o.mean(), s.mean(), o.std(ddof=ddof), s.std(ddof=ddof)
    denom = np.sum((o - mo) ** 2)
    out["NSE"] = 1.0 - np.sum((s - o) ** 2) / denom if denom > 0 else np.nan
    if so > 0:
        out["Alpha-NSE"] = ss / so
        out["Beta-NSE"] = (ms - mo) / so
    if so > 0 and ss > 0:
        out["Pearson-r"] = float(np.corrcoef(o, s)[0, 1])
    if mo != 0:
        out["Beta-KGE"] = ms / mo
    if mo != 0 and so > 0 and ss > 0:
        out["KGE"] = 1.0 - np.sqrt((out["Pearson-r"] - 1) ** 2 + (out["Alpha-NSE"] - 1) ** 2 + (out["Beta-KGE"] - 1) ** 2)
    return out


def score_group(group: str, data: dict):
    """Ensemble metrics per basin, each seed's metrics per basin, and the plotted series per basin."""
    start, end = test_window()
    # basins that every model has results for, in every seed used (the tester leaves out basins without test data)
    basins = [b for b in rsc.GROUPS[group]["basins"]
              if all(b in d["series"] and d["series"][b]["sims"].shape[1] == len(d["runs"]) for d in data.values())]
    ref = data[next(m for m in rsc.MODEL_ORDER if m in data)]  # observations are the same in every run
    ens_rows, seed_rows, plotted = [], [], {}
    for basin in basins:
        obs = ref["series"][basin]["obs"].loc[start:end].astype(float)
        frame = {"observed": obs}
        for model, d in data.items():
            sims = d["series"][basin]["sims"].loc[start:end].astype(float)
            ens = sims.mean(axis=1, skipna=True)
            ens_rows.append({"group": group, "model": model, "basin": basin, "n_seeds": sims.shape[1],
                             **paper_metrics(obs, ens)})
            for seed in sims:
                seed_rows.append({"group": group, "model": model, "basin": basin, "seed": seed,
                                  **paper_metrics(obs, sims[seed])})
            frame[model] = ens
            frame[f"{model}_seed_min"] = sims.min(axis=1)
            frame[f"{model}_seed_max"] = sims.max(axis=1)
        plotted[basin] = pd.DataFrame(frame)
    return pd.DataFrame(ens_rows), pd.DataFrame(seed_rows), plotted


# =====================================================================================================================
# Tables and figures
# =====================================================================================================================

def group_table(per_basin: pd.DataFrame, data: dict) -> pd.DataFrame:
    """Median over the basins of the seed-mean metrics; models as columns, plus the differences of the parallel model."""
    med = per_basin.groupby("model")[METRICS].median()
    models = [m for m in rsc.MODEL_ORDER if m in data]
    table = pd.DataFrame({label(m): [data[m]["sec_per_epoch"] if r == "sec/epoch" else med.loc[m, ALIASES.get(r, r)]
                                     for r in TABLE_ROWS] for m in models}, index=TABLE_ROWS)
    par = label("persistent_parallel")
    for other in ["persistent_homogeneous", "fssts_365"]:
        if par in table and label(other) in table:
            table[f"Parallel - {'Homogeneous' if other.startswith('persistent') else 'FSSTS-365'}"] = \
                table[par] - table[label(other)]
    return table


def head_to_head(per_basin: pd.DataFrame, metric: str = "NSE") -> pd.DataFrame:
    """Number of basins in which the row model has a better seed-mean metric than the column model."""
    wide = per_basin.pivot(index="basin", columns="model", values=metric)
    models = [m for m in rsc.MODEL_ORDER if m in wide]
    out = pd.DataFrame(index=[label(m) for m in models], columns=[label(m) for m in models], dtype=object)
    for a in models:
        for b in models:
            if a == b:
                out.loc[label(a), label(b)] = "-"
            else:
                pair = wide[[a, b]].dropna()
                better = (pair[a] - 1).abs() < (pair[b] - 1).abs() if metric == "KGE beta" else pair[a] > pair[b]
                out.loc[label(a), label(b)] = f"{int(better.sum())} of {len(pair)}"
    return out


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _paper_style(plt):
    return plt.style.context(["default", {**BASE_RC, **RC_DAILY}])


def _bold(ax, legend=None):
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontweight("bold")


def plot_hydrograph(basin: str, df: pd.DataFrame, path: Path):
    """Observations and seed means of one basin over the test period (style of the manuscript's Figs. 5-7)."""
    from matplotlib.ticker import StrMethodFormatter
    plt = _pyplot()
    path.parent.mkdir(parents=True, exist_ok=True)
    start, end = test_window()
    df = df.reindex(pd.date_range(start, end, freq="D"))
    s = STYLE_DAILY
    with _paper_style(plt):
        fig, ax = plt.subplots(figsize=s["figsize"])
        ax.plot(df.index, df["observed"], label="Observed", linewidth=s["linewidth"], color=COLOURS["observed"],
                linestyle="-", zorder=5)
        for model in rsc.MODEL_ORDER:
            if model in df:
                ax.plot(df.index, df[model], label=LABELS[model], linewidth=s["linewidth"], color=COLOURS[model],
                        linestyle=LINESTYLES[model])
        ax.set_title(f"Basin {basin} — Daily Ensemble Comparison (Seq-365 d)", fontweight="bold")
        ax.set_xlabel("Date", fontweight="bold")
        ax.set_ylabel("Discharge (mm/day)", fontweight="bold")
        ax.grid(True, alpha=0.30)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.2f}"))
        ax.set_xlim(start, end)
        _bold(ax)
        _bold(ax, ax.legend(loc="upper right", frameon=True, fontsize=17, borderpad=0.8, labelspacing=0.5))
        plt.tight_layout()
        fig.savefig(path, dpi=s["dpi"], bbox_inches="tight")
        plt.close(fig)


def plot_cdf(group: str, per_basin: pd.DataFrame, path: Path):
    """CDF of the per-basin NSE of the seed means (style of the manuscript's Figs. 9b-c). When basins have NSE below
    -1, the x axis starts at -1 and the figure states how many basins of each model lie left of it (the CDF itself is
    computed over all basins, so each curve starts at the share of basins below -1)."""
    plt = _pyplot()
    path.parent.mkdir(parents=True, exist_ok=True)
    s = STYLE_DAILY
    finite = per_basin.pivot(index="basin", columns="model", values="NSE").notna().all(axis=1)
    n_basins = int(finite.sum())              # basins with an NSE in every model (no observations: no NSE)
    below = {m: int((per_basin.loc[per_basin["model"] == m, "NSE"] < -1).sum()) for m in rsc.MODEL_ORDER}
    with _paper_style(plt):
        fig, ax = plt.subplots(figsize=s["cdf_figsize"])
        ax.axhline(0.5, linestyle="--", linewidth=2.2, color="black", alpha=0.75, label="CDF = 0.5")
        for model in rsc.MODEL_ORDER:
            values = np.sort(per_basin.loc[per_basin["model"] == model, "NSE"].dropna().to_numpy())
            if len(values) == 0:
                continue
            median = np.median(values)
            ax.plot(values, np.arange(1, len(values) + 1) / len(values), linewidth=3.0, color=COLOURS[model],
                    linestyle=LINESTYLES[model], label=f"{LABELS[model]} median = {median:.2f}")
            ax.axvline(median, linestyle="--", linewidth=2.0, alpha=0.85, color=COLOURS[model])
        ax.axvline(0.0, linestyle=":", linewidth=2.2, color="black", alpha=0.85, label="NSE = 0")
        ax.axvline(0.5, linestyle=":", linewidth=2.2, color="black", alpha=0.85, label="NSE = 0.5")
        if any(below.values()):
            ax.set_xlim(-1.0, 1.02)
            short = {"fssts_365": "FSSTS-365", "persistent_homogeneous": "homogeneous",
                     "persistent_parallel": "parallel"}
            ax.text(0.02, 0.40, "Basins with NSE < −1 (left of the axis):\n" + ", ".join(
                f"{short[m]} {n}" for m, n in below.items() if m in set(per_basin["model"])),
                transform=ax.transAxes, ha="left", va="top", fontsize=15, color="#444444", linespacing=1.3)
        ax.set_xlabel("NSE", fontweight="bold")
        ax.set_ylabel("CDF", fontweight="bold")
        ax.set_title(f"NSE CDF — {n_basins} Test Basins (Seq-365 d)", fontweight="bold")
        ax.grid(True, alpha=0.30)
        _bold(ax)
        _bold(ax, ax.legend(frameon=True, loc="upper left", fontsize=15, borderpad=0.8, labelspacing=0.5))
        plt.tight_layout()
        fig.savefig(path, dpi=s["dpi"], bbox_inches="tight")
        plt.close(fig)


def fmt(x):
    if isinstance(x, str):
        return x
    return "" if pd.isna(x) else f"{x:.3f}"


def md_table(df: pd.DataFrame, first: str) -> list:
    lines = [f"| {first} | " + " | ".join(df.columns) + " |", "|---|" + "---:|" * len(df.columns)]
    lines += [f"| {idx} | " + " | ".join(fmt(v) for v in row) + " |" for idx, row in df.iterrows()]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("seq365_comparison"),
                        help="the --out-dir of parallel_persistent_run_seq365_comparison.py (default ./seq365_comparison)")
    parser.add_argument("--groups", nargs="+", choices=list(rsc.GROUPS),
                        help="default: nonstationary, snow_pnw and, if it was run, all")
    parser.add_argument("--seeds", type=int, nargs="+", choices=rsc.SEEDS, help="default: all five")
    parser.add_argument("--all-hydrographs", action="store_true", help="also plot every basin's hydrograph")
    parser.add_argument("--allow-missing-seeds", action="store_true",
                        help="use the seeds (and models) that are complete, e.g. after a single-seed run")
    args = parser.parse_args(argv)

    out_dir = args.out_dir.expanduser().resolve()
    runs_dir = out_dir / "runs"
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    has_all = rsc.load_all_group(out_dir)          # basin list written by --groups all, if that was run
    if args.groups and "all" in args.groups and not has_all:
        sys.exit(f"No all-basins runs in {out_dir}: {rsc.basin_list_path(out_dir, 'all')} is missing.")
    groups = args.groups or list(rsc.PAPER_GROUPS) + (["all"] if has_all else [])
    seeds = args.seeds or rsc.SEEDS
    start, end = test_window()

    md = ["# Daily seq_length = 365 comparison: FSSTS-LSTM-365 vs persistent LSTM (homogeneous) vs (parallel)", "",
          f"Made {datetime.now():%Y-%m-%d %H:%M} by parallel_persistent_make_seq365_results.py from the runs in `{runs_dir}`.", ""]
    env = out_dir / "environment.txt"
    if env.is_file():
        md += ["Environment of the runs (environment.txt):", "", "```", env.read_text().strip(), "```", ""]
    md += ["Every value: the seeds' simulations averaged day by day, metrics computed from that mean over the test "
           f"period {start:%Y-%m-%d} to {end:%Y-%m-%d} (the same days for all three models), median over the group's "
           "basins. `sec/epoch`: median time per training epoch (validation epochs included); it depends on the "
           "machine and on how many runs shared it.", ""]

    for group in groups:
        print(f"{group}: reading the runs ...", flush=True)
        data, missing = load_group(runs_dir, group, seeds, args.allow_missing_seeds)
        grp_dir = res_dir / group
        if data is None:
            print(f"  skipped: {len(missing)} run(s) not complete, e.g. {missing[0] if missing else '-'}")
            md += [f"## {rsc.GROUPS[group]['title']}: not made", "", f"{len(missing)} run(s) not complete:", ""] + \
                  [f"- {m}" for m in missing] + ["", "Use --allow-missing-seeds to use the complete ones.", ""]
            continue
        per_basin, per_seed, plotted = score_group(group, data)
        grp_dir.mkdir(parents=True, exist_ok=True)
        per_basin.to_csv(grp_dir / "ensemble_metrics_per_basin.csv", index=False, float_format="%.10g")
        per_seed.to_csv(grp_dir / "metrics_per_seed_and_basin.csv", index=False, float_format="%.10g")
        spread = (per_seed.groupby(["model", "seed"])[METRICS].median().groupby("model")
                  .agg(["mean", "std", "min", "max"]))
        spread.columns = [f"{a}_{b}" for a, b in spread.columns]
        spread.to_csv(grp_dir / "seed_spread_of_basin_medians.csv", float_format="%.6g")
        table = group_table(per_basin, data)
        table.to_csv(grp_dir / "table_median_over_basins.csv", float_format="%.6g")
        h2h = {metric: head_to_head(per_basin, metric) for metric in ["NSE", "KGE"]}
        for metric, df in h2h.items():
            df.to_csv(grp_dir / f"head_to_head_{metric}.csv")
        hydro_dir = grp_dir / "hydrograph_data"
        hydro_dir.mkdir(exist_ok=True)
        for basin, df in plotted.items():
            df.to_csv(hydro_dir / f"{basin}.csv", index_label="date", float_format="%.6g")

        basins = rsc.GROUPS[group]["basins"] if args.all_hydrographs else FIGURE_BASINS.get(group, [])
        for basin in basins:
            if basin in plotted:              # a basin without results in every run has no hydrograph
                plot_hydrograph(basin, plotted[basin], grp_dir / "figures" / f"hydrograph_{basin}.png")
        plot_cdf(group, per_basin, grp_dir / "figures" / "nse_cdf.png")

        n_seeds = per_basin.groupby("model")["n_seeds"].max()
        days = per_basin.groupby("model")["n_days"].median()
        n_scored = per_basin["basin"].nunique()
        n_group = len(rsc.GROUPS[group]["basins"])
        no_nse = int((~per_basin.pivot(index="basin", columns="model", values="NSE").notna().all(axis=1)).sum())
        md += [f"## {rsc.GROUPS[group]['title']}", "",
               f"{n_scored} basins scored"
               + (f" ({n_group - n_scored} of the group's {n_group} left out: not tested in every run, no usable "
                  f"test data)" if n_scored < n_group else "")
               + (f"; {no_nse} of them without an NSE for every model (no observations or no predictions in the "
                  f"test period), so the medians and the CDF use {n_scored - no_nse}" if no_nse else "")
               + "; seeds per model: "
               + ", ".join(f"{label(m)} {int(n)}" for m, n in n_seeds.items())
               + "; days scored per basin (median): "
               + ", ".join(f"{label(m)} {int(n)}" for m, n in days.items()) + ".", "",
               "Median over the basins:", ""] + md_table(table, "Metric") + \
              ["", "Head-to-head, NSE (basins in which the row model is better than the column model):", ""] + \
              md_table(h2h["NSE"], "Model") + \
              ["", "Head-to-head, KGE:", ""] + md_table(h2h["KGE"], "Model")
        commits = sorted({c for d in data.values() for c in d["commits"]})
        md += ["", f"Code commit recorded in these runs: {', '.join(commits)}.", ""]
        left_out_file = rsc.basin_list_path(out_dir, group).with_name("seq365_all_basins_left_out.txt")
        if group == "all" and left_out_file.is_file():
            left_out_lines = [ln for ln in left_out_file.read_text().splitlines() if ln.strip()]
            md += [f"Left out of the basin-list file before training ({len(left_out_lines)} basin(s), not in the "
                   f"{n_group} above):", ""] + [f"- {ln}" for ln in left_out_lines] + [""]
        if missing:
            md += [f"Incomplete runs left out ({len(missing)}): " + "; ".join(missing), ""]
        print("  median over basins:\n  " + table.round(3).to_string().replace("\n", "\n  "))
        print("  head-to-head NSE (row better than column):\n  " + h2h["NSE"].to_string().replace("\n", "\n  "))
        print(f"  written to {grp_dir}")

    (res_dir / "RESULTS.md").write_text("\n".join(md) + "\n")
    (res_dir / "scoring.json").write_text(json.dumps(
        {"seeds": seeds, "test_period": [str(start.date()), str(end.date())], "periods": rsc.PERIODS,
         "basins": {g: rsc.GROUPS[g]["basins"] for g in groups}}, indent=1))
    print(f"\nAll tables: {res_dir / 'RESULTS.md'}")


if __name__ == "__main__":
    main()

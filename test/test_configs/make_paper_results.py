#!/usr/bin/env python
"""
Make the results of the manuscript

    "Persistent-State Training for Long Short-Term Memory Networks in High-Resolution Streamflow Simulations"

from the runs of run_paper_experiments.py: Tables 3, 5 and 8, the hydrographs of Figs. 4-7 and the NSE CDFs of
Fig. 9, each with the published values next to the rerun.

Every number is computed as in the manuscript's analysis scripts (majid828/persistent-lstm-paper-analysis,
scripts/Results_Section_3.1.py, 3.2.py, 3.3.py):

  1. For every model and basin, the simulated series of the 5 seeds are averaged time step by time step (seeds
     without a value at a time step are left out of that step's mean). No prediction is clipped.
  2. NSE, KGE, Pearson r, Alpha-NSE, Beta-NSE and KGE beta are computed from that mean against the observations, on
     the time steps where both are available, inside the section's scoring window (SCORING below).
  3. The table value is the median over the section's basins. Hydrographs show the same 5-seed mean.

The figures are drawn with the plotting code of the same analysis scripts (sizes, fonts, colours, line styles, titles
and legend text), so they look like the published Figs. 4-7 and 9: Fig. 4 and Fig. 9a as in Results_Section_3.1.py,
Figs. 5-7, 9b and 9c as in Results_Section_3.2.py and 3.3.py.

Usage
  python make_paper_results.py --out-dir ~/paper_reproduction            # same --out-dir as run_paper_experiments.py
  python make_paper_results.py --out-dir ~/paper_reproduction --all-hydrographs   # a hydrograph for every basin

Writes to <out-dir>/results/: RESULTS.md (all tables, rerun next to published), one folder per section with the
table (paper layout), the metrics of every basin, the seed-to-seed spread, the hydrograph data and the figures.
run_paper_experiments.py must be in the same folder as this file: the basins, seeds and models are read from it.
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
import run_paper_experiments as rpe  # noqa: E402  (basins, seeds, models and the check for complete runs)

# =====================================================================================================================
# How each section was scored in the manuscript
# =====================================================================================================================

SCORING = {
    # Results_Section_3.1.py: every model scored hourly, in m3/s, against the 15-min USGS discharge averaged to
    # hourly (an hour needs all four 15-min values); 15-min predictions averaged to hourly the same way; from
    # 1 Nov 2012; sample standard deviations (ddof=1). The hourly observations of the persistent hourly runs are only
    # drawn in the hydrographs (Fig. 4, "Observed hourly"), not scored.
    "3.1": {"start": "2012-11-01", "end": "2013-11-30", "frequency": "1h", "units": "m3s",
            "observations": "persistent_15min", "std_ddof": 1,
            "plotted_observations": {"observed_hourly": "persistent_hourly"}},
    # Results_Section_3.2.py: daily, mm/d, from test start + 90 days; observations from the persistent runs.
    "3.2": {"start": "2012-12-30", "end": "2013-10-30", "frequency": None, "units": "native",
            "observations": "persistent", "std_ddof": 0},
    # Results_Section_3.3.py: daily, mm/d, from test start + 60 days; observations from the persistent runs.
    "3.3": {"start": "2012-11-30", "end": "2013-10-30", "frequency": None, "units": "native",
            "observations": "persistent", "std_ddof": 0},
}

# Published values (manuscript Tables 3, 5 and 8), shown next to the rerun.
PAPER = {
    "3.1": {"mts_hourly": {"NSE": 0.728, "KGE": 0.704, "Pearson-r": 0.884, "Alpha-NSE": 0.732, "Beta-NSE": -0.091,
                           "sec/epoch": 3},
            "persistent_15min": {"NSE": 0.770, "KGE": 0.793, "Pearson-r": 0.894, "Alpha-NSE": 0.860,
                                 "Beta-NSE": 0.014, "sec/epoch": 96},
            "persistent_hourly": {"NSE": 0.686, "KGE": 0.721, "Pearson-r": 0.855, "Alpha-NSE": 0.775,
                                  "Beta-NSE": -0.070, "sec/epoch": 24}},
    "3.2": {"persistent": {"NSE": 0.764, "KGE": 0.651, "Pearson-r": 0.934, "Alpha-NSE": 0.885, "Beta-NSE": 0.105},
            "fssts_180": {"NSE": 0.822, "KGE": 0.733, "Pearson-r": 0.945, "Alpha-NSE": 0.839, "Beta-NSE": -0.034},
            "fssts_270": {"NSE": 0.839, "KGE": 0.719, "Pearson-r": 0.953, "Alpha-NSE": 0.830, "Beta-NSE": -0.039},
            "fssts_365": {"NSE": 0.840, "KGE": 0.757, "Pearson-r": 0.956, "Alpha-NSE": 0.858, "Beta-NSE": -0.041}},
    "3.3": {"persistent": {"NSE": 0.709950, "KGE": 0.721690, "Alpha-NSE": 0.803692, "Beta-NSE": -0.023019,
                           "Pearson-r": 0.848051, "Beta-KGE": 0.982592},
            "fssts_365": {"NSE": 0.710659, "KGE": 0.731080, "Alpha-NSE": 0.834692, "Beta-NSE": -0.052437,
                          "Pearson-r": 0.854794, "Beta-KGE": 0.948863}},
}

# Rows and columns of each table as in the manuscript
TABLES = {
    "3.1": {"name": "Table 3", "layout": "models_as_rows", "order": ["mts_hourly", "persistent_15min", "persistent_hourly"],
            "metrics": ["NSE", "KGE", "Pearson-r", "Alpha-NSE", "Beta-NSE", "sec/epoch"]},
    "3.2": {"name": "Table 5", "layout": "metrics_as_rows", "order": ["persistent", "fssts_180", "fssts_270", "fssts_365"],
            "metrics": ["NSE", "KGE", "Pearson-r", "Alpha-NSE", "Beta-NSE"]},
    "3.3": {"name": "Table 8", "layout": "metrics_as_rows", "order": ["persistent", "fssts_365"],
            "metrics": ["NSE", "KGE", "Alpha-NSE", "Beta-NSE", "Pearson-r", "KGE r", "KGE alpha", "KGE beta"]},
}
METRICS = ["NSE", "KGE", "Pearson-r", "Alpha-NSE", "Beta-NSE", "Beta-KGE"]
ALIASES = {"KGE r": "Pearson-r", "KGE alpha": "Alpha-NSE", "KGE beta": "Beta-KGE"}  # the KGE components

# Hydrograph figures of the manuscript: (figure, section, basin)
FIGURES = [("fig4", "3.1", "12035000"), ("fig5", "3.2", "13331500"), ("fig6", "3.2", "08014500"),
           ("fig7", "3.3", "12040500")]
CDF_FIGURES = {"3.1": "fig9a", "3.2": "fig9b", "3.3": "fig9c"}

# Figure style of the manuscript, taken from the plotting code of its analysis scripts.
# Every figure starts from matplotlib's built-in default style with its own font, DejaVu Sans (the font of the
# published figures), so that a matplotlibrc file or style set elsewhere on the machine cannot change the figures.
BASE_RC = {"font.family": "DejaVu Sans"}
# Section 3.1 (Results_Section_3.1.py; Fig. 4 and Fig. 9a): matplotlib's default style with these sizes.
STYLE_31 = {"dpi": 300, "figsize": (18, 6), "cdf_figsize": (10, 7), "title": 20, "label": 18, "tick": 15,
            "legend": 14, "lw_obs": 2.0, "lw_model": 1.5, "alpha_obs": 0.90, "alpha_model": 0.85}
# Fig. 4: (column of the plotted data, legend label, line style, line width, alpha), drawn in this order with
# matplotlib's default colour cycle
LINES_31 = [("observed", "Observed 15-min (hourly mean)", "-", "lw_obs", "alpha_obs"),
            ("observed_hourly", "Observed hourly", "--", "lw_obs", "alpha_obs"),
            ("persistent_hourly", "Persistent hourly", "-", "lw_model", "alpha_model"),
            ("persistent_15min", "Persistent 15-min (hourly mean)", "-", "lw_model", "alpha_model"),
            ("mts_hourly", "MTS-LSTM hourly", "-", "lw_model", "alpha_model")]
CDF_LABELS_31 = {"persistent_hourly": "Persistent hourly ensemble", "persistent_15min": "Persistent 15-min ensemble",
                 "mts_hourly": "MTS hourly ensemble"}
# Sections 3.2 and 3.3 (Results_Section_3.2.py and 3.3.py; Figs. 5-7, 9b and 9c)
RC_DAILY = {"font.size": 18, "axes.titlesize": 22, "axes.labelsize": 22, "axes.labelweight": "bold",
            "legend.fontsize": 17, "legend.title_fontsize": 17, "xtick.labelsize": 18, "ytick.labelsize": 18,
            "xtick.direction": "in", "ytick.direction": "in", "axes.linewidth": 1.8, "savefig.dpi": 400}
STYLE_DAILY = {"dpi": 400, "figsize": (22, 8), "cdf_figsize": (11, 8), "linewidth": 2.8,
               "colours": {"observed": "#9467bd", "persistent": "#ff7f0e", "fssts_180": "#9ecae1",
                           "fssts_270": "#4292c6", "fssts_365": "#08519c"}}
# legend labels as printed in the published figures
HYDROGRAPH_LABELS_DAILY = {"persistent": "Persistent LSTM", "fssts_180": "FSSTS LSTM (Seq-180 d)",
                           "fssts_270": "FSSTS LSTM (Seq-270 d)", "fssts_365": "FSSTS LSTM (Seq-365 d)"}
CDF_LABELS_DAILY = {"3.2": {"persistent": "Persistent LSTM", "fssts_180": "FSSTS LSTM (Seq-180) ",
                            "fssts_270": "FSSTS LSTM (Seq-270) ", "fssts_365": "FSSTS LSTM (Seq-365) "},
                    "3.3": {"persistent": "Persistent LSTM", "fssts_365": "FSSTS LSTM (Seq-365 d)"}}

LOG_EPOCH = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+: Epoch (\d+) average loss")


# =====================================================================================================================
# Reading the runs
# =====================================================================================================================

def model_series(xr_ds, target: str, freq: str, lowest_freq: str) -> pd.DataFrame:
    """Observed and simulated series of one basin as a DataFrame indexed by time stamp.

    Persistent-state results store one value per time stamp ('datetime'); the other models store (date, time_step),
    which is unrolled to time stamps as NeuralHydrology's own nh-results-ensemble does.
    """
    from neuralhydrology.datautils.utils import get_frequency_factor
    sim = xr_ds[f"{target}_sim"]
    if "samples" in sim.dims:
        sim = sim.mean(dim="samples")
    if "date" not in xr_ds.coords:
        return pd.DataFrame({"obs": xr_ds[f"{target}_obs"].to_series(), "sim": sim.to_series()})
    factor = int(get_frequency_factor(lowest_freq, freq))
    stamps = pd.date_range(start=xr_ds.coords["date"].values[0],
                           end=xr_ds.coords["date"].values[-1] + pd.Timedelta(days=1, seconds=-1), freq=freq)
    mask = np.ones(factor).astype(bool)
    mask[:-len(xr_ds.coords["time_step"])] = False
    stamps = stamps[np.tile(mask, len(xr_ds.coords["date"]))]

    def unroll(da):
        return da.isel(time_step=slice(-factor, None)).stack(datetime=["date", "time_step"]).values

    return pd.DataFrame({"obs": unroll(xr_ds[f"{target}_obs"]), "sim": unroll(sim)}, index=stamps)


def seconds_per_epoch(run_dir: Path) -> float:
    """Median time between consecutive 'Epoch N average loss' lines of the run's output.log."""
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


def load_section(runs_dir: Path, section: str, allow_missing: bool):
    """Every model's per-seed test series of one section, in the target's own unit and frequency."""
    import pickle
    from neuralhydrology.datautils.utils import sort_frequencies
    from neuralhydrology.utils.config import Config

    spec = rpe.SECTIONS[section]
    data, missing = {}, []
    for model in spec["models"]:
        runs = {}
        for seed in rpe.SEEDS:
            run_dir, reason = rpe.find_complete_run(runs_dir, section, model, seed)
            if run_dir is None:
                missing.append(f"{rpe.run_name(section, model, seed)} ({reason})")
            else:
                runs[seed] = run_dir
        if runs:
            data[model] = {"runs": runs}
    if missing and not allow_missing:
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
                freqs = sort_frequencies(list(results[basin].keys()))
                freq = freqs[-1]                                        # the model's finest frequency
                s = model_series(results[basin][freq]["xr"], target, freq, freqs[0])
                series.setdefault(basin, {"obs": s["obs"], "sims": {}})["sims"][seed] = s["sim"]
                d["freq"] = freq
        for basin, sb in series.items():
            sb["sims"] = pd.DataFrame(sb["sims"])
        d.update({"target": target, "series": series,
                  "data_dirs": sorted({str(Config(r / "config.yml").data_dir) for r in d["runs"].values()}),
                  "sec_per_epoch": float(np.nanmedian([seconds_per_epoch(r) for r in d["runs"].values()])),
                  "commits": sorted({str(Config(r / "config.yml").as_dict().get("commit_hash")) for r in d["runs"].values()})})
    return data, missing


# =====================================================================================================================
# Scoring (as in Results_Section_3.x.py)
# =====================================================================================================================

def to_m3s_factor(target: str, area_km2: float) -> float:
    t = target.lower()
    if "cfs" in t:
        return 0.028316846592
    if "mm_per_hour" in t or "mm/h" in t:
        return area_km2 * 1e3 / 3600.0      # 1 mm over 1 km2 = 1000 m3
    if "mm/d" in t or "mm_per_day" in t:
        return area_km2 * 1e3 / 86400.0
    raise ValueError(f"unknown unit of target '{target}'")


def scored(series: pd.Series, native_freq: str, factor: float, sc: dict) -> pd.Series:
    """Scoring window, unit factor, then (if asked) the mean over each interval of the scoring frequency, kept only
    where the interval is complete (an hour needs all four 15-min values). As in the analysis scripts, the window is
    applied to the model's own time steps before averaging, so a partly covered interval at its edge is dropped."""
    window = slice(pd.Timestamp(sc["start"]), pd.Timestamp(sc["end"]))
    s = series.loc[window].astype(float) * factor
    freq = sc.get("frequency")
    if freq:
        need = int(round(pd.Timedelta(pd.tseries.frequencies.to_offset(freq)) /
                         pd.Timedelta(pd.tseries.frequencies.to_offset(native_freq))))
        if need > 1:
            counts = s.resample(freq).count()
            s = s.resample(freq).mean().where(counts >= need)
    return s.loc[pd.Timestamp(sc["start"]): pd.Timestamp(sc["end"])]


def paper_metrics(obs: pd.Series, sim: pd.Series, ddof: int) -> dict:
    """NSE, KGE (Gupta et al. 2009), Pearson r, Alpha-NSE, Beta-NSE and KGE beta on the time steps where both the
    observation and the simulation are finite, as in the manuscript's analysis scripts."""
    pair = pd.concat([obs.rename("o"), sim.rename("s")], axis=1).dropna()
    out = {k: np.nan for k in METRICS}
    out.update({"n_steps": len(pair), "first": pair.index.min() if len(pair) else None,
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


def score_section(section: str, data: dict, data_dir: Path = None):
    """Ensemble metrics per basin, each seed's metrics per basin, and the plotted series per basin."""
    from neuralhydrology.datasetzoo.camelsus import load_camels_us_attributes
    sc = SCORING[section]
    basins = rpe.SECTIONS[section]["basins"]
    if sc["units"] == "m3s":
        # basin areas (CAMELS area_gages2): from --data-dir, else from the first data folder of the runs that exists
        candidates = [data_dir] if data_dir else [Path(p) for d in data.values() for p in d["data_dirs"]]
        found = [c for c in candidates if (c / "camels_attributes_v2.0").is_dir()]
        if not found:
            sys.exit(f"CAMELS attributes not found in {[str(c) for c in candidates]}; give the CAMELS-US folder "
                     f"with --data-dir")
        areas = load_camels_us_attributes(found[0], basins=basins)["area_gages2"]
        factor = lambda d, b: to_m3s_factor(d["target"], float(areas.loc[b]))  # noqa: E731
    else:
        factor = lambda d, b: 1.0  # noqa: E731
    ref = data[sc["observations"]]
    ens_rows, seed_rows, plotted = [], [], {}
    for basin in basins:
        obs = scored(ref["series"][basin]["obs"], ref["freq"], factor(ref, basin), sc)
        frame = {"observed": obs}
        for model, d in data.items():
            sb = d["series"][basin]
            sims = pd.DataFrame({seed: scored(sb["sims"][seed], d["freq"], factor(d, basin), sc) for seed in sb["sims"]})
            ens = sims.mean(axis=1, skipna=True)
            ens_rows.append({"section": section, "model": model, "basin": basin, "n_seeds": sims.shape[1],
                             **paper_metrics(obs, ens, sc["std_ddof"])})
            for seed in sims:
                seed_rows.append({"section": section, "model": model, "basin": basin, "seed": seed,
                                  **paper_metrics(obs, sims[seed], sc["std_ddof"])})
            frame[model] = ens
            frame[f"{model}_seed_min"] = sims.min(axis=1)
            frame[f"{model}_seed_max"] = sims.max(axis=1)
        for name, model in sc.get("plotted_observations", {}).items():
            if model in data:
                d = data[model]
                frame[name] = scored(d["series"][basin]["obs"], d["freq"], factor(d, basin), sc)
        plotted[basin] = pd.DataFrame(frame)
    return pd.DataFrame(ens_rows), pd.DataFrame(seed_rows), plotted


# =====================================================================================================================
# Tables and figures
# =====================================================================================================================

def section_table(section: str, per_basin: pd.DataFrame, data: dict) -> pd.DataFrame:
    """The rerun's table in the manuscript's layout (median over basins of the 5-seed ensemble metrics)."""
    spec = TABLES[section]
    med = per_basin.groupby("model")[METRICS].median()
    value = lambda model, metric: (data[model]["sec_per_epoch"] if metric == "sec/epoch"  # noqa: E731
                                   else med.loc[model, ALIASES.get(metric, metric)])
    if spec["layout"] == "models_as_rows":
        return pd.DataFrame([[value(m, k) for k in spec["metrics"]] for m in spec["order"]],
                            index=[rpe.MODELS[(section, m)]["label"] for m in spec["order"]], columns=spec["metrics"])
    table = pd.DataFrame({rpe.MODELS[(section, m)]["label"]: [value(m, k) for k in spec["metrics"]]
                          for m in spec["order"]}, index=spec["metrics"])
    if section == "3.3":
        table["Persistent - FSSTS"] = table.iloc[:, 0] - table.iloc[:, 1]
    return table


def comparison(section: str, per_basin: pd.DataFrame, data: dict) -> pd.DataFrame:
    """Rerun next to the published value, for every model and metric of the section's table."""
    med = per_basin.groupby("model")[METRICS].median()
    rows = []
    for model in TABLES[section]["order"]:
        for metric in TABLES[section]["metrics"]:
            key = ALIASES.get(metric, metric)
            rerun = data[model]["sec_per_epoch"] if metric == "sec/epoch" else med.loc[model, key]
            paper = PAPER[section][model].get(key if metric != "sec/epoch" else metric, np.nan)
            rows.append({"model": rpe.MODELS[(section, model)]["label"], "metric": metric, "rerun": rerun,
                         "paper": paper, "rerun - paper": rerun - paper})
    return pd.DataFrame(rows)


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _paper_style(plt, rc=None):
    """matplotlib's built-in default style, DejaVu Sans, then the section's own settings (rc)."""
    return plt.style.context(["default", {**BASE_RC, **(rc or {})}])


def _bold(ax, legend=None):
    """Bold tick labels and legend text, as in the analysis scripts (bold_ticks, bold_legend)."""
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontweight("bold")


def plot_hydrograph(section: str, basin: str, df: pd.DataFrame, path: Path):
    """Hydrograph of one basin (observations and 5-seed means), drawn as the published Fig. 4 (Section 3.1,
    Results_Section_3.1.py: save_hourly_plot) or Figs. 5-7 (Sections 3.2 and 3.3, Results_Section_3.2/3.3.py:
    save_basin_outputs). Gaps in the data stay gaps in the lines."""
    from matplotlib.ticker import StrMethodFormatter
    plt = _pyplot()
    sc = SCORING[section]
    path.parent.mkdir(parents=True, exist_ok=True)

    if section == "3.1":
        s = STYLE_31
        df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
        with _paper_style(plt):
            fig, ax = plt.subplots(figsize=s["figsize"])
            for column, label, linestyle, linewidth, alpha in LINES_31:
                if column in df:
                    ax.plot(df.index, df[column], label=label, linestyle=linestyle, linewidth=s[linewidth],
                            alpha=s[alpha])
            ax.set_title(f"{basin} — ensemble comparison, hourly mean, m³/s", fontsize=s["title"],
                         fontweight="bold")
            ax.set_xlabel("Date", fontsize=s["label"], fontweight="bold")
            ax.set_ylabel("Discharge (m³/s)", fontsize=s["label"], fontweight="bold")
            ax.tick_params(axis="both", labelsize=s["tick"], width=1.5)
            _bold(ax)
            ax.grid(True, alpha=0.25)
            _bold(ax, ax.legend(loc="upper right", fontsize=s["legend"], frameon=True))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.1f}"))
            plt.tight_layout()
            fig.savefig(path, dpi=s["dpi"])
            plt.close(fig)
        return

    s = STYLE_DAILY
    start, end = pd.Timestamp(sc["start"]), pd.Timestamp(sc["end"])
    df = df.reindex(pd.date_range(start, end, freq="D"))
    with _paper_style(plt, RC_DAILY):
        fig, ax = plt.subplots(figsize=s["figsize"])
        ax.plot(df.index, df["observed"], label="Observed", linewidth=s["linewidth"],
                color=s["colours"]["observed"], linestyle="-", zorder=5)
        for model in rpe.SECTIONS[section]["models"]:
            if model in df:
                ax.plot(df.index, df[model], label=HYDROGRAPH_LABELS_DAILY[model], linewidth=s["linewidth"],
                        color=s["colours"][model], linestyle="-." if model == "persistent" else "--")
        # the Section 3.2 figures have an empty second title line (Results_Section_3.2.py), the Section 3.3 one not
        ax.set_title(f"Basin {basin} — Daily Ensemble Comparison" + ("\n " if section == "3.2" else ""),
                     fontweight="bold")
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


def plot_cdf(section: str, per_basin: pd.DataFrame, path: Path):
    """NSE CDF over the section's basins (per-basin NSE of the 5-seed mean), drawn as the published Fig. 9a
    (Results_Section_3.1.py: save_nse_cdf_plot) or Figs. 9b and 9c (Results_Section_3.2/3.3.py: save_cdf_nse_plot)."""
    plt = _pyplot()
    path.parent.mkdir(parents=True, exist_ok=True)

    def nse_values(model):
        return np.sort(per_basin.loc[per_basin["model"] == model, "NSE"].dropna().to_numpy())

    if section == "3.1":
        s = STYLE_31
        with _paper_style(plt):
            fig, ax = plt.subplots(figsize=s["cdf_figsize"])
            for model, name in CDF_LABELS_31.items():
                values = nse_values(model)
                if len(values) == 0:
                    continue
                median = np.nanmedian(values)
                ax.plot(values, np.arange(1, len(values) + 1) / len(values), linewidth=2.5,
                        label=f"{name} median = {median:.2f}")
                ax.axvline(median, linestyle="--", linewidth=1.5)
            ax.axhline(0.5, color="black", linestyle="--", linewidth=1.8, label="CDF = 0.5")
            ax.axvline(0.0, color="black", linestyle=":", linewidth=1.8, label="NSE = 0")
            ax.axvline(0.5, color="black", linestyle=":", linewidth=1.8, label="NSE = 0.5")
            ax.set_title("NSE CDF — Test Basins", fontsize=s["title"], fontweight="bold")
            ax.set_xlabel("NSE", fontsize=s["label"], fontweight="bold")
            ax.set_ylabel("CDF", fontsize=s["label"], fontweight="bold")
            ax.tick_params(axis="both", labelsize=s["tick"], width=1.5)
            _bold(ax)
            ax.grid(True, alpha=0.25)
            _bold(ax, ax.legend(loc="upper left", fontsize=s["legend"], frameon=True))
            plt.tight_layout()
            fig.savefig(path, dpi=s["dpi"])
            plt.close(fig)
        return

    s = STYLE_DAILY
    with _paper_style(plt, RC_DAILY):
        fig, ax = plt.subplots(figsize=s["cdf_figsize"])
        ax.axhline(0.5, linestyle="--", linewidth=2.2, color="black", alpha=0.75, label="CDF = 0.5")
        for model, name in CDF_LABELS_DAILY[section].items():
            values = nse_values(model)
            if len(values) == 0:
                continue
            median = np.median(values)
            ax.plot(values, np.arange(1, len(values) + 1) / len(values), linewidth=3.0,
                    label=f"{name} median = {median:.2f}")
            ax.axvline(median, linestyle="--", linewidth=2.0, alpha=0.85)
        ax.axvline(0.0, linestyle=":", linewidth=2.2, color="black", alpha=0.85, label="NSE = 0")
        ax.axvline(0.5, linestyle=":", linewidth=2.2, color="black", alpha=0.85, label="NSE = 0.5")
        ax.set_xlabel("NSE", fontweight="bold")
        ax.set_ylabel("CDF", fontweight="bold")
        ax.set_title("NSE CDF — Test Basins", fontweight="bold")
        ax.grid(True, alpha=0.30)
        _bold(ax)
        _bold(ax, ax.legend(frameon=True, loc="upper left", fontsize=15, borderpad=0.8, labelspacing=0.5))
        plt.tight_layout()
        fig.savefig(path, dpi=s["dpi"], bbox_inches="tight")
        plt.close(fig)


def fmt(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("paper_reproduction"),
                        help="the --out-dir of run_paper_experiments.py (default ./paper_reproduction)")
    parser.add_argument("--sections", nargs="+", choices=list(rpe.SECTIONS), help="default: all three")
    parser.add_argument("--all-hydrographs", action="store_true", help="also plot every basin's hydrograph")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="CAMELS-US folder for the basin areas (default: the data folder recorded in the runs)")
    parser.add_argument("--allow-missing-seeds", action="store_true",
                        help="use the seeds that are complete (the manuscript used all five)")
    args = parser.parse_args(argv)

    out_dir = args.out_dir.expanduser().resolve()
    runs_dir = out_dir / "runs"
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    sections = args.sections or list(rpe.SECTIONS)

    md = ["# Persistent-State LSTM manuscript: rerun results", "",
          f"Made {datetime.now():%Y-%m-%d %H:%M} by make_paper_results.py from the runs in `{runs_dir}`.", ""]
    env = out_dir / "environment.txt"
    if env.is_file():
        md += ["Environment of the runs (environment.txt):", "", "```", env.read_text().strip(), "```", ""]
    md += ["Every value: the seeds' simulations (5 per model, as in the manuscript) averaged time step by time step, "
           "metrics computed from that mean, "
           "median over the section's basins, scored as in the manuscript's analysis scripts. "
           "`paper` = the published value. Time per epoch depends on the machine and on how many runs share it.", ""]

    for section in sections:
        print(f"Section {section}: reading the runs ...", flush=True)
        data, missing = load_section(runs_dir, section, args.allow_missing_seeds)
        sec_dir = res_dir / f"section_{section}"
        if data is None:
            print(f"  skipped: {len(missing)} run(s) not complete, e.g. {missing[0]}")
            md += [f"## Section {section}: not made", "", f"{len(missing)} run(s) not complete:", ""] + \
                  [f"- {m}" for m in missing] + [""]
            continue
        per_basin, per_seed, plotted = score_section(section, data, args.data_dir)
        sec_dir.mkdir(parents=True, exist_ok=True)
        per_basin.to_csv(sec_dir / "ensemble_metrics_per_basin.csv", index=False, float_format="%.10g")
        per_seed.to_csv(sec_dir / "metrics_per_seed_and_basin.csv", index=False, float_format="%.10g")
        spread = (per_seed.groupby(["model", "seed"])[METRICS].median().groupby("model")
                  .agg(["mean", "std", "min", "max"]))
        spread.columns = [f"{a}_{b}" for a, b in spread.columns]
        spread.to_csv(sec_dir / "seed_spread_of_basin_medians.csv", float_format="%.6g")
        table = section_table(section, per_basin, data)
        name = TABLES[section]["name"]
        table.to_csv(sec_dir / f"{name.lower().replace(' ', '')}_rerun.csv", float_format="%.6g")
        comp = comparison(section, per_basin, data)
        comp.to_csv(sec_dir / f"{name.lower().replace(' ', '')}_rerun_vs_paper.csv", index=False, float_format="%.6g")
        hydro_dir = sec_dir / "hydrograph_data"
        hydro_dir.mkdir(exist_ok=True)
        for basin, df in plotted.items():
            df.to_csv(hydro_dir / f"{basin}.csv", index_label="datetime", float_format="%.6g")

        figures = [(f, b) for f, s, b in FIGURES if s == section]
        if args.all_hydrographs:
            figures += [("hydrograph", b) for b in rpe.SECTIONS[section]["basins"]]
        for fig, basin in figures:
            plot_hydrograph(section, basin, plotted[basin], sec_dir / "figures" / f"{fig}_{basin}.png")
        plot_cdf(section, per_basin, sec_dir / "figures" / f"{CDF_FIGURES[section]}_nse_cdf.png")

        sc = SCORING[section]
        n_seeds = sorted(per_basin.groupby("model")["n_seeds"].max().unique())
        steps = per_basin.groupby("model")["n_steps"].median()
        md += [f"## Section {section}: {name}", "",
               f"{rpe.SECTIONS[section]['title']}; {len(rpe.SECTIONS[section]['basins'])} basins; "
               f"seeds per model: {', '.join(map(str, n_seeds))}; scored {sc['start']} to {sc['end']}"
               + (f", at {sc['frequency']}" if sc.get("frequency") else ", daily")
               + (", in m3/s" if sc["units"] == "m3s" else "")
               + f", against the observations of the {rpe.MODELS[(section, sc['observations'])]['label']} runs; "
               f"time steps scored per basin (median): "
               + ", ".join(f"{rpe.MODELS[(section, m)]['label']} {int(n)}" for m, n in steps.items()) + ".", "",
               "| Model | Metric | Rerun | Paper | Rerun - paper |", "|---|---|---:|---:|---:|"]
        md += [f"| {r.model} | {r.metric} | {fmt(r.rerun)} | {fmt(r.paper)} | {fmt(r['rerun - paper'])} |"
               for _, r in comp.iterrows()]
        commits = sorted({c for d in data.values() for c in d["commits"]})
        md += ["", f"Code commit recorded in these runs: {', '.join(commits)}.", ""]
        if missing:
            md += [f"Incomplete runs left out ({len(missing)}): " + "; ".join(missing), ""]
        print(f"  {name} (rerun):\n" + table.round(3).to_string().replace("\n", "\n  "))
        print(f"  written to {sec_dir}")

    (res_dir / "RESULTS.md").write_text("\n".join(md) + "\n")
    (res_dir / "scoring.json").write_text(json.dumps({"seeds": rpe.SEEDS, "scoring": SCORING,
                                                      "basins": {s: rpe.SECTIONS[s]["basins"] for s in sections}},
                                                     indent=1))
    print(f"\nAll tables, rerun next to published: {res_dir / 'RESULTS.md'}")


if __name__ == "__main__":
    main()

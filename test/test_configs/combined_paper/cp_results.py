"""Tables, statistics and figures of the combined paper, from whatever runs of combined_paper.py are finished.

Scoring (every test):
  * For a model, evaluation and resolution, the predictions of its seeds are averaged time step by time step (seed
    ensemble); metrics are computed per basin on that mean with NeuralHydrology's implementations. Single-seed NSE is
    kept for the seed spread. Each test uses its own seeds only ('seeds: 3' = the first 3), and each paired comparison
    the seeds both models have, so that ensembles of equal size are compared (more members score better by themselves).
  * Every model of a resolution is scored on the same window: the test period, ending at the last time step that every
    persistent model predicts (persistent models predict whole segments only). Each model is scored on the steps of
    that window where it has a prediction and an observation (results report the number of steps).
  * Comparisons are paired per basin: median difference with a bootstrap 95 % interval (basins resampled), two-sided
    Wilcoxon signed-rank test, Holm's correction over the comparisons of one table, share of basins where a model is
    better. For FHV, FLV, Peak-Timing the absolute value, for Alpha-NSE and Beta-KGE the distance to 1 is compared
    (smaller is better). With statistics.equivalence_margin (NSE units), a two one-sided Wilcoxon test (TOST) also
    asks whether two models are practically equivalent (|median difference| < margin): p_equiv.
  * Regime studies (data.regimes): every comparison is also made within each regime, with Holm's correction over the
    regimes and comparisons of a table, and by season (DJF, MAM, JJA, SON). The tuning test chooses each strategy's
    variant on the VALIDATION period only and reports the chosen variants on the test period.
Writes <out-dir>/results/: RESULTS.md, tables/*.csv, figures/*.png|pdf, cache/ (per-basin metrics, reused).
"""
import json
import pickle
from dataclasses import replace
import re
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import cp_setup as S

HIGHER_BETTER = {"NSE", "KGE", "Pearson-r"}
DISTANCE = {"NSE": lambda v: -v, "KGE": lambda v: -v, "Pearson-r": lambda v: -v, "Alpha-NSE": lambda v: np.abs(v - 1),
            "Beta-KGE": lambda v: np.abs(v - 1), "FHV": np.abs, "FLV": np.abs, "Peak-Timing": np.abs,
            "Peak-MAPE": np.abs}
LOG_EPOCH = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+: Epoch (\d+) average validation loss: [-\d.e]+"
                       r"(?: -- Median validation metrics: (.*))?$")
TARGET = "qobs_mm_per_hour"


# ======================================================================================================================
# Reading predictions
# ======================================================================================================================
class Context:
    def __init__(self, cfg: dict, out_dir: Path):
        import combined_paper as CP
        self.CP = CP
        self.cfg, self.out = cfg, out_dir
        self.res_dir = out_dir / "results"
        for sub in ("tables", "figures", "cache"):
            (self.res_dir / sub).mkdir(parents=True, exist_ok=True)
        train_file, held_file = S.basin_files(out_dir)
        self.train_basins = S.read_basins(train_file)
        self.held_basins = S.read_basins(held_file)
        self.n_train = len(self.train_basins)
        self.plan = S.build_plan(cfg)
        self.metrics = list(cfg["statistics"]["metrics"])
        self.notes = []
        self.windows = {res: self._common_window(res) for res in ("daily", "hourly")}
        self.regimes = S.regimes_of(out_dir)                                   # {basin: regime}, regime studies only
        self.regime_order = [g["name"] for g in (cfg["data"].get("regimes") or {}).get("groups", [])] \
            if cfg["data"].get("regimes") else []

    def window_of(self, res: str, period: str = "test"):
        return self.windows[res] if period == "test" else self._common_window(res, period)

    # -- run lookup ----------------------------------------------------------------------------------------------------
    def diag_of(self, spec, seed):
        return self.plan.trainings.get((spec.id, seed), {}).get("diag")

    def trained(self, spec, seed):
        run, _ = self.CP.find_training(self.out, spec, seed, self.cfg, self.n_train, self.diag_of(spec, seed),
                                       need="trained")
        return run

    def result_files(self, tag: str, spec: S.Spec) -> dict:
        """{seed: results pickle} of one evaluation of a model (tag 'gauged' = the training run's own test)."""
        out = {}
        for seed in self.cfg["seeds"]:
            run = self.trained(spec, seed)
            if run is None:
                continue
            if tag == "gauged":
                from neuralhydrology.utils.config import Config
                epochs = Config(run / "config.yml").epochs
                f = run / "test" / f"model_epoch{epochs:03d}" / "test_results.p"
            else:
                d = self.CP.eval_dir(self.out, tag, spec, seed)
                details = {"kind": tag if tag in ("trainperiod", "validation") else "x"}
                f = self.CP.eval_result_file(d, details)
                meta = d / "eval.json"
                if not meta.is_file() or json.loads(meta.read_text()).get("trained_run") != str(run):
                    continue
            if f.is_file():
                out[seed] = f
        return out

    # -- scoring window --------------------------------------------------------------------------------------------------
    def _common_window(self, res: str, period: str = "test"):
        p = self.cfg["periods"][period]
        start = pd.Timestamp(S.date(p[0]))
        end = pd.Timestamp(S.date(p[1])) + (pd.Timedelta(hours=23) if res == "hourly" else pd.Timedelta(0))
        n = S.n_days(p) * S.STEPS_PER_DAY[res]
        last = n
        lengths = set()
        for (model_id, seed), entry in self.plan.trainings.items():
            spec = S.effective(entry["spec"], self.cfg)
            if spec.persistent and spec.resolution == res:
                lengths.add(spec.length)
        lengths |= {4 if res == "daily" else 24}       # continuous evaluations of FSSTS models
        for details in self.plan.evals.values():       # warm-up evaluations (cut into shorter segments)
            if details.get("kind") == "warmup" and details.get("resolution") == res and details.get("segment"):
                lengths.add(int(details["segment"]))
        for L in lengths:
            last = min(last, (n // L) * L)
        step = pd.Timedelta("1D") if res == "daily" else pd.Timedelta("1h")
        end = min(end, start + (last - 1) * step)
        return start, end


def unroll(xr_ds, target: str, freq: str) -> pd.DataFrame:
    sim = xr_ds[f"{target}_sim"]
    if "samples" in sim.dims:
        sim = sim.mean(dim="samples")
    obs = xr_ds[f"{target}_obs"]
    if "datetime" in xr_ds.coords:
        df = pd.DataFrame({"obs": obs.to_series(), "sim": sim.to_series()})
        df.index = pd.DatetimeIndex(df.index)
        return df.groupby(level=0).mean()
    dates = pd.DatetimeIndex(xr_ds.coords["date"].values)
    steps = np.asarray(xr_ds.coords["time_step"].values, dtype=np.int64)
    stamps = (dates.values[:, None] + steps[None, :] * pd.Timedelta(freq).to_timedelta64()).reshape(-1)
    df = pd.DataFrame({"obs": obs.transpose("date", "time_step").values.reshape(-1),
                       "sim": sim.transpose("date", "time_step").values.reshape(-1)}, index=pd.DatetimeIndex(stamps))
    df = df[df["sim"].notna() | df["obs"].notna()]
    return df.groupby(level=0).mean()


def target_of(res_dict: dict) -> str:
    xr = next(iter(res_dict.values()))["xr"]
    names = [v[:-4] for v in xr.data_vars if v.endswith("_obs")]
    return names[0] if names else TARGET


def basin_metrics(obs: pd.Series, sim: pd.Series, freq: str, metrics) -> dict:
    import xarray
    from neuralhydrology.evaluation.metrics import calculate_metrics
    both = obs.notna() & sim.notna()
    out = {m: np.nan for m in metrics}
    out["n_steps"] = int(both.sum())
    if out["n_steps"] < 2:
        return out
    o = xarray.DataArray(obs.to_numpy(float), coords={"datetime": obs.index}, dims="datetime")
    s = xarray.DataArray(sim.to_numpy(float), coords={"datetime": sim.index}, dims="datetime")
    for metric in metrics:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out.update(calculate_metrics(o, s, metrics=[metric], resolution=freq, datetime_coord="datetime"))
        except Exception:  # noqa: BLE001 - a metric that cannot be computed for a basin stays NaN
            pass
    return out


def ensemble(ctx: Context, files: dict, res: str, keep_series: bool = False, window=None):
    """Seed-ensemble series per basin: {basin: (obs, mean sim, {seed: sim})} on the common window."""
    freq = S.FREQ[res]
    start, end = window or ctx.windows[res]
    index = pd.date_range(start, end, freq=freq)
    obs, sums, counts, seeds = {}, {}, {}, {}
    for seed, f in files.items():
        with f.open("rb") as fp:
            res_all = pickle.load(fp)
        for basin, r in res_all.items():
            if freq not in r:
                continue
            df = unroll(r[freq]["xr"], target_of(r), freq).reindex(index)
            s = df["sim"].to_numpy(float)
            if basin not in sums:
                sums[basin], counts[basin] = np.zeros(len(index)), np.zeros(len(index))
                obs[basin] = df["obs"].to_numpy(float)
            ok = np.isfinite(s)
            sums[basin][ok] += s[ok]
            counts[basin][ok] += 1
            seeds.setdefault(basin, {})[seed] = s.astype(np.float32)
        del res_all
    out = {}
    for basin in sums:
        mean = np.where(counts[basin] > 0, sums[basin] / np.maximum(counts[basin], 1), np.nan)
        out[basin] = (pd.Series(obs[basin], index=index), pd.Series(mean, index=index),
                      {k: pd.Series(v, index=index) for k, v in seeds[basin].items()})
    return out


def model_metrics(ctx: Context, tag: str, spec: S.Spec, res: str, window=None, name_suffix="", seeds=None):
    """Per-basin metrics of the seed ensemble (and per-seed NSE), cached in results/cache. `seeds`: use only these
    seeds (those of a test, or those two compared models both have)."""
    files = ctx.result_files(tag, spec)
    if seeds is not None:
        files = {s: f for s, f in files.items() if s in set(seeds)}
    if not files:
        return None
    seeds_used = sorted(files)
    key = f"{tag}__{spec.safe}__{res}{name_suffix}__seeds{'-'.join(map(str, seeds_used))}"
    cache = ctx.res_dir / "cache" / f"{key}.csv"
    stamp = max(f.stat().st_mtime for f in files.values())
    if cache.is_file() and cache.stat().st_mtime >= stamp:
        df = pd.read_csv(cache, dtype={"basin": str})
        if sorted(json.loads(df["seeds"].iloc[0])) == seeds_used:
            return df
    rows = []
    for basin, (obs, mean, per_seed) in ensemble(ctx, files, res, window=window).items():
        row = {"basin": basin, "model": spec.id, "tag": tag, "resolution": res, "seeds": json.dumps(seeds_used),
               **basin_metrics(obs, mean, S.FREQ[res], ctx.metrics)}
        for seed, s in per_seed.items():
            row[f"NSE_seed{seed}"] = basin_metrics(obs, s, S.FREQ[res], ["NSE"])["NSE"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


# ======================================================================================================================
# Statistics
# ======================================================================================================================
def holm(pvalues):
    p = np.asarray(pvalues, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def bootstrap_median_ci(values, n_boot: int, conf: float, seed: int = 0):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(v, size=(n_boot, len(v)), replace=True), axis=1)
    a = (1 - conf) / 2
    return float(np.quantile(meds, a)), float(np.quantile(meds, 1 - a))


def paired(ctx: Context, a: pd.DataFrame, b: pd.DataFrame, metric: str = "NSE") -> dict:
    """Paired comparison of model a against model b on the basins both have (a better: positive 'improvement')."""
    from scipy.stats import wilcoxon
    m = a[["basin", metric]].merge(b[["basin", metric]], on="basin", suffixes=("_a", "_b")).dropna()
    if len(m) < 3:
        return {"n_basins": len(m), "median_diff": float(np.median(m[f"{metric}_a"] - m[f"{metric}_b"]))
                if len(m) else np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "share_better": np.nan}
    da, db = DISTANCE[metric](m[f"{metric}_a"].to_numpy()), DISTANCE[metric](m[f"{metric}_b"].to_numpy())
    improvement = db - da                        # > 0: a is better
    diff = m[f"{metric}_a"].to_numpy() - m[f"{metric}_b"].to_numpy()
    lo, hi = bootstrap_median_ci(diff, int(ctx.cfg["statistics"]["n_bootstrap"]), float(ctx.cfg["statistics"]["confidence"]))
    try:
        p = float(wilcoxon(da, db).pvalue) if np.any(da != db) else 1.0
    except ValueError:
        p = np.nan
    out = {"n_basins": len(m), "median_diff": float(np.median(diff)), "ci_low": lo, "ci_high": hi, "p": p,
           "share_better": float(np.mean(improvement > 0))}
    margin = ctx.cfg["statistics"].get("equivalence_margin")
    if margin and metric in HIGHER_BETTER:
        out["p_equiv"] = tost(improvement, float(margin))
    return out


def tost(diff, margin: float) -> float:
    """Two one-sided Wilcoxon signed-rank tests: p of 'the median difference lies within (-margin, margin)'."""
    from scipy.stats import wilcoxon
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    if len(d) < 5:
        return np.nan
    try:
        lower = wilcoxon(d + margin, alternative="greater").pvalue
        upper = wilcoxon(d - margin, alternative="less").pvalue
    except ValueError:
        return np.nan
    return float(max(lower, upper))


def summarize(ctx: Context, df: pd.DataFrame, metric: str = "NSE") -> dict:
    v = df[metric].to_numpy(float)
    lo, hi = bootstrap_median_ci(v, int(ctx.cfg["statistics"]["n_bootstrap"]), float(ctx.cfg["statistics"]["confidence"]))
    seed_cols = [c for c in df.columns if c.startswith("NSE_seed")]
    seed_meds = [float(np.nanmedian(df[c])) for c in seed_cols] if metric == "NSE" else []
    return {"median": float(np.nanmedian(v)), "ci_low": lo, "ci_high": hi, "n_basins": int(np.isfinite(v).sum()),
            "seed_min": min(seed_meds) if seed_meds else np.nan, "seed_max": max(seed_meds) if seed_meds else np.nan,
            "n_seeds": len(seed_cols)}


# ======================================================================================================================
# Training cost and validation curves
# ======================================================================================================================
def run_cost(ctx: Context, spec: S.Spec) -> dict:
    """Median over seeds: training minutes (diagnostics time removed), minutes per epoch, peak GPU memory."""
    minutes, per_epoch, mem = [], [], []
    for seed in ctx.cfg["seeds"]:
        run = ctx.trained(spec, seed)
        if run is None or not (run / "epochs.csv").is_file():
            continue
        ep = pd.read_csv(run / "epochs.csv")
        sec = ep["seconds"] - ep.get("diagnostics_seconds", 0)
        minutes.append(sec.sum() / 60)
        per_epoch.append(sec.median() / 60)
        mem.append(ep["peak_gpu_mb"].max())
    med = lambda x: float(np.median(x)) if x else np.nan  # noqa: E731
    return {"train_minutes": med(minutes), "minutes_per_epoch": med(per_epoch), "peak_gpu_mb": med(mem),
            "n_runs_timed": len(minutes)}


def validation_curve(ctx: Context, spec: S.Spec) -> pd.DataFrame:
    """Median validation NSE after each validated epoch against cumulative training minutes, for every seed."""
    rows = []
    for seed in ctx.cfg["seeds"]:
        run = ctx.trained(spec, seed)
        if run is None or not (run / "epochs.csv").is_file():
            continue
        ep = pd.read_csv(run / "epochs.csv")
        cum = ((ep["seconds"] - ep.get("diagnostics_seconds", 0)).cumsum() / 60).to_numpy()
        for line in (run / "output.log").read_text().splitlines():
            m = LOG_EPOCH.match(line)
            if not m or not m.group(3):
                continue
            epoch = int(m.group(2))
            vals = dict(kv.split(": ") for kv in m.group(3).split(", "))
            if "NSE" in vals and epoch <= len(cum):
                rows.append({"model": spec.id, "seed": seed, "epoch": epoch, "minutes": cum[epoch - 1],
                             "NSE": float(vals["NSE"])})
    return pd.DataFrame(rows)


# ======================================================================================================================
# Tests
# ======================================================================================================================
def test_seeds(ctx: Context, test: str) -> list:
    """The seeds a test asks for ('seeds: 3' = the first 3): every model of the test is scored on these only, so that
    all its seed ensembles have the same number of members (an ensemble of more seeds scores better by itself)."""
    return S.seeds_of(ctx.cfg, ctx.cfg["tests"].get(test) or {})


def paired_tables(ctx: Context, tag: str, a: S.Spec, b: S.Spec, res: str, seeds=None):
    """Metrics of two models on the seeds both have (of `seeds`), for a paired comparison of equal-sized ensembles."""
    common = set(ctx.result_files(tag, a)) & set(ctx.result_files(tag, b))
    if seeds is not None:
        common &= set(seeds)
    if not common:
        return None, None
    return (model_metrics(ctx, tag, a, res, seeds=sorted(common)),
            model_metrics(ctx, tag, b, res, seeds=sorted(common)))


def specs_of(ctx: Context, test: str, res: str):
    if test not in ctx.cfg["tests"]:
        return []
    return S.test_models(ctx.cfg, test, [res])


def main_test(ctx: Context):
    rows, per_basin, stats, curves, pair_stats = [], [], [], [], []
    ref = ctx.cfg["statistics"]["reference"]
    seeds = test_seeds(ctx, "main")
    for res in ("daily", "hourly"):
        specs = specs_of(ctx, "main", res)
        by_id = {s.id: s for s in specs}
        for tag in ("gauged", "ungauged"):
            tables = {}
            for spec in specs:
                df = model_metrics(ctx, tag, spec, res, seeds=seeds)
                if df is None or df.empty:
                    continue
                tables[spec.id] = df
                per_basin.append(df)
                summ = {m: float(np.nanmedian(df[m])) for m in ctx.metrics if m in df}
                rows.append({"resolution": res, "test": tag, "model": spec.id, "label": S.describe(spec),
                             **{f"median_{k}": v for k, v in summ.items()},
                             **{f"NSE_{k}": v for k, v in summarize(ctx, df).items()},
                             "n_steps_median": float(df["n_steps"].median()), **run_cost(ctx, spec)})
            r = ref.get(res)
            if r in tables:
                comps = [(r, other) for other in tables if other != r]
                ps = []
                for a, b in comps:
                    ta, tb = paired_tables(ctx, tag, by_id[a], by_id[b], res, seeds)
                    if ta is None or tb is None or ta.empty or tb.empty:
                        continue
                    for metric in ctx.metrics:
                        out = paired(ctx, ta, tb, metric)
                        stats.append({"resolution": res, "test": tag, "model": a, "against": b, "metric": metric,
                                      **out})
                        ps.append(out.get("p", np.nan))
            # the pairs of statistics.regime_comparisons over all basins (e.g. homogeneous against FSSTS-LSTM),
            # a family of its own for Holm's correction, so that the reference comparisons above are unchanged
            for a, b in comparison_pairs(ctx, res):
                if a not in tables or b not in tables:
                    continue
                ta, tb = paired_tables(ctx, tag, by_id[a], by_id[b], res, seeds)
                if ta is None or tb is None or ta.empty or tb.empty:
                    continue
                for metric in ctx.metrics:
                    pair_stats.append({"resolution": res, "test": tag, "model": a, "against": b, "metric": metric,
                                       **paired(ctx, ta, tb, metric)})
        for spec in specs:
            if spec.strategy != "mts" or res == "daily":
                c = validation_curve(ctx, spec)
                if not c.empty:
                    curves.append(c.assign(resolution=res))
    out = {"summary": pd.DataFrame(rows), "per_basin": pd.concat(per_basin) if per_basin else pd.DataFrame(),
           "stats": pd.DataFrame(stats), "curves": pd.concat(curves) if curves else pd.DataFrame(),
           "pair_stats": pd.DataFrame(pair_stats)}
    for key in ("stats", "pair_stats"):
        if not out[key].empty:
            out[key]["p_holm"] = np.nan
            for _, idx in out[key].groupby(["resolution", "test", "metric"]).groups.items():
                out[key].loc[idx, "p_holm"] = holm(out[key].loc[idx, "p"])
    return out


def depth_test(ctx: Context):
    rows, gains, main_gains = [], [], []
    seeds = test_seeds(ctx, "depth_and_carry")
    for res in ("daily", "hourly"):
        specs = specs_of(ctx, "depth_and_carry", res)
        for tag in ("ungauged", "gauged"):
            tables = {}
            for spec in specs:
                df = model_metrics(ctx, tag, spec, res, seeds=seeds)
                if df is None or df.empty:
                    continue
                tables[spec.id] = df
                rows.append({"resolution": res, "test": tag, "model": spec.id, "family": spec.family,
                             "depth_days": spec.depth_days(), "nocarry": spec.nocarry, "strategy": spec.strategy,
                             **summarize(ctx, df), **run_cost(ctx, spec)})
            for spec in specs:
                if spec.persistent and not spec.nocarry:
                    twin = replace(spec, nocarry=True, burn_in=0, diag=False)
                    if spec.id in tables and twin.id in tables:
                        ta, tb = paired_tables(ctx, tag, spec, twin, res, seeds)
                        if ta is None or tb is None or ta.empty or tb.empty:
                            continue
                        out = paired(ctx, ta, tb)
                        m = ta[["basin", "NSE"]].merge(tb[["basin", "NSE"]], on="basin", suffixes=("", "_nocarry"))
                        gains.append({"resolution": res, "test": tag, "model": spec.id, "strategy": spec.strategy,
                                      "depth_days": spec.depth_days(), **out,
                                      "per_basin": json.dumps(dict(zip(m["basin"], m["NSE"] - m["NSE_nocarry"])))})
            # +nocarry twins of models trained in another test (the main homogeneous models): carry minus reset on
            # the seeds both have. Kept apart from 'gains' (own Holm family) so the depth figures do not change.
            for spec in specs:
                if spec.persistent and spec.nocarry:
                    carry = replace(spec, nocarry=False)
                    if carry.id in tables:
                        continue
                    ta, tb = paired_tables(ctx, tag, carry, spec, res, seeds)
                    if ta is None or tb is None or ta.empty or tb.empty:
                        continue
                    out = paired(ctx, ta, tb)
                    main_gains.append({"resolution": res, "test": tag, "model": carry.id, "strategy": carry.strategy,
                                       "depth_days": carry.depth_days(), "median_carry": float(ta["NSE"].median()),
                                       "median_reset": float(tb["NSE"].median()), **out})
    g = pd.DataFrame(gains)
    if not g.empty:
        g["p_holm"] = np.nan
        for _, idx in g.groupby(["resolution", "test"]).groups.items():
            g.loc[idx, "p_holm"] = holm(g.loc[idx, "p"])
    gm = pd.DataFrame(main_gains)
    if not gm.empty:
        gm["p_holm"] = np.nan
        for _, idx in gm.groupby(["resolution", "test"]).groups.items():
            gm.loc[idx, "p_holm"] = holm(gm.loc[idx, "p"])
    return {"summary": pd.DataFrame(rows), "gains": g, "gains_main": gm}


def state_age_test(ctx: Context):
    diag, perf = [], []
    t = ctx.cfg["tests"].get("state_age")
    if not t:
        return {}
    for res in ("daily", "hourly"):
        for spec in specs_of(ctx, "state_age", res):
            for seed in S.seeds_of(ctx.cfg, t):
                run = ctx.trained(spec, seed)
                if run is not None and (run / "state_diagnostics.csv").is_file():
                    d = pd.read_csv(run / "state_diagnostics.csv")
                    diag.append(d.assign(model=spec.id, seed=seed, resolution=res, family=spec.family,
                                         strategy=spec.strategy, n_basins=spec.n_basins or ctx.n_train,
                                         burn_in=spec.burn_in))
            df = model_metrics(ctx, "ungauged", spec, res, seeds=S.seeds_of(ctx.cfg, t))
            if df is not None and not df.empty:
                perf.append({"resolution": res, "model": spec.id, "strategy": spec.strategy,
                             "basins_per_batch": (spec.n_basins or ctx.n_train) if spec.strategy == "parallel" else 1,
                             "burn_in": spec.burn_in, **summarize(ctx, df), **run_cost(ctx, spec)})
    d = pd.concat(diag, ignore_index=True) if diag else pd.DataFrame()
    summary = pd.DataFrame()
    if not d.empty:
        summary = d.groupby(["resolution", "model"]).agg(
            state_age_median=("state_age", "median"), state_age_p90=("state_age", lambda x: np.quantile(x, 0.9)),
            h_gap_median=("h_gap", "median"), c_gap_median=("c_gap", "median"),
            grad_cos_median=("grad_cos", "median"),
            loss_gap_median=("loss_cached", lambda x: np.nan), n_probes=("h_gap", "size")).reset_index()
        lg = d.assign(loss_gap=(d["loss_cached"] - d["loss_fresh"]) / d["loss_fresh"].abs())
        summary["loss_gap_median"] = summary["model"].map(lg.groupby("model")["loss_gap"].median())
    return {"diagnostics": d, "summary": summary, "performance": pd.DataFrame(perf)}


def memory_test(ctx: Context):
    t = ctx.cfg["tests"].get("memory_horizon")
    if not t:
        return {}
    rows, impulse_rows, impulse_curves = [], [], []
    seeds = test_seeds(ctx, "memory_horizon")
    for res in ("daily", "hourly"):
        for spec in specs_of(ctx, "memory_horizon", res):
            base = model_metrics(ctx, "ungauged", spec, res, seeds=seeds)
            if base is not None and not base.empty:
                rows.append({"resolution": res, "model": spec.id, "kind": "native", "steps": np.inf,
                             **summarize(ctx, base)})
            if spec.persistent:
                for k in t["context"].get(res, []):
                    df = model_metrics(ctx, f"context{k}", spec, res, seeds=seeds)
                    if df is not None and not df.empty:
                        rows.append({"resolution": res, "model": spec.id, "kind": "context", "steps": int(k),
                                     **summarize(ctx, df)})
                for w in t["warmup"].get(res, []):
                    df = model_metrics(ctx, f"warmup{w}", spec, res, seeds=seeds)
                    if df is not None and not df.empty:
                        rows.append({"resolution": res, "model": spec.id, "kind": "warmup", "steps": int(w),
                                     **summarize(ctx, df)})
            ir, curve = impulse(ctx, spec, res, t["impulse"])
            impulse_rows += ir
            if curve is not None:
                impulse_curves.append(curve)
    return {"horizon": pd.DataFrame(rows), "impulse": pd.DataFrame(impulse_rows),
            "impulse_curves": pd.concat(impulse_curves) if impulse_curves else pd.DataFrame()}


def impulse(ctx: Context, spec: S.Spec, res: str, settings: dict):
    """How long a change of one water year's precipitation stays in the simulated flow (seed-ensemble means)."""
    pert_files, base_files = ctx.result_files("impulse", spec), ctx.result_files("ungauged", spec)
    seeds = sorted(set(pert_files) & set(base_files))
    if not seeds:
        return [], None
    window = (ctx.windows[res][0], ctx.windows[res][1])
    pert = ensemble(ctx, {s: pert_files[s] for s in seeds}, res, window=window)
    base = ensemble(ctx, {s: base_files[s] for s in seeds}, res, window=window)
    wy = int(settings["water_year"])
    p_start, p_end = pd.Timestamp(f"{wy - 1}-10-01"), pd.Timestamp(f"{wy}-10-01")
    rows, curves = [], []
    for basin in sorted(set(pert) & set(base)):
        d = (pert[basin][1] - base[basin][1]).abs()
        d = d.resample("1D").mean() if res == "hourly" else d
        during = d[(d.index >= p_start) & (d.index < p_end)]
        after = d[d.index >= p_end]
        ref = during.mean()
        if not np.isfinite(ref) or ref <= 0 or after.empty:
            continue
        roll = after.rolling(30, min_periods=15).mean() / ref
        below = roll[roll < 0.05]
        censored = below.empty
        memory = float((below.index[0] - p_end).days) if not censored else float((after.index[-1] - p_end).days)
        rows.append({"resolution": res, "model": spec.id, "basin": basin, "memory_days": memory,
                     "censored": censored, "carryover": float(after.sum() / during.sum())})
        rel = (after / ref)
        curves.append(pd.DataFrame({"day": (rel.index - p_end).days, "rel": rel.to_numpy(), "basin": basin}))
    if not curves:
        return rows, None
    c = pd.concat(curves)
    curve = c.groupby("day")["rel"].agg(median="median", q25=lambda x: x.quantile(0.25),
                                        q75=lambda x: x.quantile(0.75)).reset_index()
    return rows, curve.assign(model=spec.id, resolution=res)


def train_deploy_test(ctx: Context):
    t = ctx.cfg["tests"].get("train_deploy")
    if not t:
        return {}
    rows = []
    for res in ("daily", "hourly"):
        window = S.windowed_steps(ctx.cfg, res)
        warm = int(ctx.cfg["resolutions"][res]["warmup"])
        for spec in specs_of(ctx, "train_deploy", res):
            for mode in t["modes"]:
                if spec.persistent:
                    tag = {"windowed": f"context{window}", "continuous_warm": "ungauged",
                           "continuous_cold": "warmup0"}[mode]
                else:
                    tag = {"windowed": "ungauged", "continuous_warm": f"continuous{warm}",
                           "continuous_cold": "continuous0"}[mode]
                df = model_metrics(ctx, tag, spec, res, seeds=test_seeds(ctx, "train_deploy"))
                if df is not None and not df.empty:
                    native = (mode == "continuous_warm") if spec.persistent else (mode == "windowed")
                    rows.append({"resolution": res, "model": spec.id, "strategy": spec.strategy, "mode": mode,
                                 "native": native, **summarize(ctx, df),
                                 "per_basin": json.dumps(dict(zip(df["basin"], df["NSE"])))})
    return {"summary": pd.DataFrame(rows)}


def cost_test(ctx: Context):
    out = {}
    from cp_special import MICROBENCHMARK_DIR
    mb = ctx.out / "cost" / MICROBENCHMARK_DIR / "microbenchmark.csv"
    if not mb.is_file():                               # results of version 1 (before the memory and rounding fixes)
        mb = ctx.out / "cost" / "microbenchmark" / "microbenchmark.csv"
    if mb.is_file():
        df = pd.read_csv(mb)
        # epoch cost of every case for the same number of training basins (microbenchmark.epoch_basins, default:
        # this study's): timed seconds per update x updates per epoch at that basin count
        from cp_special import updates_per_epoch_case
        cfg_mb = ctx.cfg["tests"]["cost"]["microbenchmark"]
        n_epoch = int(cfg_mb.get("epoch_basins") or ctx.n_train)
        cases = {c["name"]: c for c in cfg_mb["cases"]}
        upd = []
        for _, r in df.iterrows():
            c = cases.get(r["name"])
            rows = (n_epoch if c["batch"] == "all" else int(c["batch"])) if c else int(r["rows"])
            upd.append(updates_per_epoch_case(c, ctx.cfg, n_epoch, rows) if c else r["updates_per_epoch"])
        df["epoch_basins"] = n_epoch
        df["updates_per_epoch"] = upd
        df["minutes_per_epoch"] = df["seconds_per_update"] * df["updates_per_epoch"] / 60
        out["microbenchmark"] = df
        out["microbenchmark_source"] = pd.DataFrame([{"folder": mb.parent.name}])
    rows = []
    for f in sorted((ctx.out / "cost" / "scaling").glob("*/done.json")):
        rows.append(json.loads(f.read_text()))
    if rows:
        out["scaling"] = pd.DataFrame(rows)
    out["epoch_breakdown"] = epoch_breakdown(ctx)
    return out


def epoch_breakdown(ctx: Context) -> pd.DataFrame:
    """Where the time of a training epoch goes, for the models of the main comparison: the epoch's wall time
    (epochs.csv, diagnostics removed, as in run_cost), the update intervals (updates.csv: from one logged update to
    the next, batch loading included; the first one runs from the start of the epoch, so it also holds the start of
    the data loader and sampler) and the median interval times the number of updates, which is what the scaling runs
    and the microbenchmark report per epoch. Medians over the epochs and seeds of a model."""
    rows = []
    for res in ("daily", "hourly"):
        for spec in specs_of(ctx, "main", res):
            for seed in ctx.cfg["seeds"]:
                run = ctx.trained(spec, seed)
                if run is None or not (run / "epochs.csv").is_file() or not (run / "updates.csv").is_file():
                    continue
                ep = pd.read_csv(run / "epochs.csv")
                up = pd.read_csv(run / "updates.csv")
                sec = ep.set_index("epoch")["seconds"] - ep.set_index("epoch").get("diagnostics_seconds", 0)
                upd = up.groupby("epoch")["seconds"].agg(["sum", "median", "count", "first"])
                for epoch, total in sec.items():
                    if epoch not in upd.index:
                        continue
                    rows.append({"resolution": res, "model": spec.id, "seed": seed, "epoch": int(epoch),
                                 "epoch_seconds": float(total), "update_seconds": float(upd.loc[epoch, "sum"]),
                                 "median_update_seconds": float(upd.loc[epoch, "median"]),
                                 "first_update_seconds": float(upd.loc[epoch, "first"]),
                                 "updates": int(upd.loc[epoch, "count"])})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["other_seconds"] = df["epoch_seconds"] - df["update_seconds"]
    g = df.groupby(["resolution", "model"])
    out = g[["epoch_seconds", "update_seconds", "other_seconds", "median_update_seconds", "first_update_seconds",
             "updates"]].median()
    out["epochs"] = g.size()
    out["total_minutes"] = g["epoch_seconds"].sum() / g["seed"].nunique() / 60
    out["median_update_x_updates_minutes"] = out["median_update_seconds"] * out["updates"] / 60
    return out.reset_index()


# ======================================================================================================================
# Low flows: simulated flows at or below zero, and a direct low-flow volume error
# ======================================================================================================================
def low_flow_metrics(obs: pd.Series, sim: pd.Series, low: float = 0.3) -> dict:
    """Low-flow diagnostics of one basin on the steps that have both series. FLV (Yilmaz et al., 2008) works on
    logarithms, for which NeuralHydrology sets simulated flows <= 0 to 1e-6, so a few such steps can dominate it.
    These diagnostics use the flows themselves:
    - le0: share of steps with simulated flow <= 0;
    - fdc_bias: volume bias (%) of the low segment of the flow duration curve (the lowest `low` share of the sorted
      flows, simulated and observed sorted separately): 100 (sum sim - sum obs) / sum obs; negative = too little;
    - time_bias: the same on the time steps when the observed flow is at or below its `low` quantile (paired in time)."""
    both = obs.notna() & sim.notna()
    o, s = obs[both].to_numpy(float), sim[both].to_numpy(float)
    out = {"n_steps": int(both.sum()), "n_le0": int(np.sum(s <= 0)), "le0": np.nan, "fdc_bias": np.nan,
           "time_bias": np.nan}
    if len(o) < 10:
        return out
    out["le0"] = float(np.mean(s <= 0))
    n_low = max(1, int(round(low * len(o))))
    o_low, s_low = np.sort(o)[:n_low], np.sort(s)[:n_low]
    if np.sum(o_low) > 0:
        out["fdc_bias"] = float(100 * (np.sum(s_low) - np.sum(o_low)) / np.sum(o_low))
    mask = o <= np.quantile(o, low)
    if np.sum(o[mask]) > 0:
        out["time_bias"] = float(100 * (np.sum(s[mask]) - np.sum(o[mask])) / np.sum(o[mask]))
    return out


def low_flow_test(ctx: Context):
    """Low-flow diagnostics of the models of the main comparison (seed ensemble; le0 also per seed), cached."""
    seeds = test_seeds(ctx, "main")
    per_basin, rows = [], []
    for res in ("daily", "hourly"):
        for tag in ("gauged", "ungauged"):
            for spec in specs_of(ctx, "main", res):
                files = ctx.result_files(tag, spec)
                files = {k: v for k, v in files.items() if seeds is None or k in set(seeds)}
                if not files:
                    continue
                key = f"lowflow__{tag}__{spec.safe}__{res}__seeds{'-'.join(map(str, sorted(files)))}"
                cache = ctx.res_dir / "cache" / f"{key}.csv"
                stamp = max(f.stat().st_mtime for f in files.values())
                if cache.is_file() and cache.stat().st_mtime >= stamp:
                    df = pd.read_csv(cache, dtype={"basin": str})
                else:
                    recs = []
                    for basin, (obs, mean, per_seed) in ensemble(ctx, files, res).items():
                        r = {"basin": basin, "model": spec.id, "tag": tag, "resolution": res,
                             **low_flow_metrics(obs, mean)}
                        seed_le0 = [low_flow_metrics(obs, v)["le0"] for v in per_seed.values()]
                        r["le0_seed_mean"] = float(np.nanmean(seed_le0)) if seed_le0 else np.nan
                        recs.append(r)
                    df = pd.DataFrame(recs)
                    df.to_csv(cache, index=False)
                per_basin.append(df)
                n_boot, conf = int(ctx.cfg["statistics"]["n_bootstrap"]), float(ctx.cfg["statistics"]["confidence"])
                row = {"resolution": res, "test": tag, "model": spec.id, "n_basins": len(df),
                       "steps_le0_share": float(df["n_le0"].sum() / max(df["n_steps"].sum(), 1)),
                       "basins_with_le0": int((df["n_le0"] > 0).sum()),
                       "median_le0_seed_mean": float(df["le0_seed_mean"].median())}
                for m in ("fdc_bias", "time_bias"):
                    lo, hi = bootstrap_median_ci(df[m], n_boot, conf)
                    row.update({f"median_{m}": float(df[m].median()), f"{m}_ci_low": lo, f"{m}_ci_high": hi,
                                f"share_{m}_negative": float((df[m].dropna() < 0).mean())})
                rows.append(row)
    return {"summary": pd.DataFrame(rows), "per_basin": pd.concat(per_basin) if per_basin else pd.DataFrame()}


def where_test(ctx: Context, main: dict, depth: dict):
    t = ctx.cfg["tests"].get("where_it_helps")
    if not t:
        return {}
    attrs = S.basin_attributes(ctx.cfg, ctx.train_basins + ctx.held_basins,
                               list(dict.fromkeys(list(t["attributes"]) + ["baseflow_index"])), ctx.out)
    tag = t.get("basins", "ungauged")            # gauged: training basins in the test period; ungauged: held out
    if tag not in ("gauged", "ungauged"):
        raise SystemExit(f"where_it_helps.basins must be gauged or ungauged, not {tag!r}")
    rows, corr, sig = [], [], []
    from scipy.stats import spearmanr
    for res in ("daily", "hourly"):
        for model, ref in t["comparisons"].get(res, []):
            a, b = S.parse_model(model), S.parse_model(ref)
            da, db = paired_tables(ctx, tag, a, b, res)
            if da is None or db is None or da.empty or db.empty:
                continue
            m = da[["basin", "NSE"]].merge(db[["basin", "NSE"]], on="basin", suffixes=("", "_ref"))
            m["dNSE"] = m["NSE"] - m["NSE_ref"]
            m = m.merge(attrs, left_on="basin", right_index=True, how="left")
            label = f"{model} vs {ref}"
            for _, r in m.iterrows():
                rows.append({"resolution": res, "comparison": label, "basin": r["basin"], "dNSE": r["dNSE"],
                             **{k: r.get(k, np.nan) for k in t["attributes"]}})
            for k in t["attributes"]:
                ok = m[["dNSE", k]].dropna()
                if len(ok) >= 5:
                    rho, p = spearmanr(ok["dNSE"], ok[k])
                    lo, hi = bootstrap_spearman_ci(ok["dNSE"].to_numpy(), ok[k].to_numpy(),
                                                   int(ctx.cfg["statistics"]["n_bootstrap"]),
                                                   float(ctx.cfg["statistics"]["confidence"]))
                    corr.append({"resolution": res, "comparison": label, "attribute": k, "spearman_rho": rho,
                                 "rho_ci_low": lo, "rho_ci_high": hi, "p": p, "n": len(ok)})
        for spec in specs_of(ctx, "main", res):
            df = model_metrics(ctx, tag, spec, res, seeds=test_seeds(ctx, "main"))
            if df is None or df.empty:
                continue
            for metric in t["signatures"]:
                if metric in df:
                    sig.append({"resolution": res, "model": spec.id, "metric": metric,
                                "median_abs_error": float(np.nanmedian(DISTANCE[metric](df[metric].to_numpy())))})
    corr = _holm_by(pd.DataFrame(corr), ["resolution", "comparison"])
    return {"per_basin": pd.DataFrame(rows), "correlations": corr, "signatures": pd.DataFrame(sig)}


def bootstrap_spearman_ci(x, y, n_boot: int, conf: float, seed: int = 0):
    """Bootstrap interval (basins resampled) of Spearman's rho: the dose-response of a gain to a basin attribute."""
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(min(n_boot, 2000), len(x)))
    rx, ry = np.apply_along_axis(rankdata, 1, x[idx]), np.apply_along_axis(rankdata, 1, y[idx])
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    rho = np.where(den > 0, (rx * ry).sum(axis=1) / np.where(den > 0, den, 1), np.nan)
    a = (1 - conf) / 2
    return float(np.nanquantile(rho, a)), float(np.nanquantile(rho, 1 - a))


def ordering_test(ctx: Context):
    t = ctx.cfg["tests"].get("ordering_bias")
    if not t:
        return {}
    rows = []
    p = ctx.cfg["periods"]["train"]
    for res in ("daily", "hourly"):
        for spec in specs_of(ctx, "ordering_bias", res):
            files = {s: f for s, f in ctx.result_files("trainperiod", spec).items()
                     if s in set(test_seeds(ctx, "ordering_bias"))}
            if not files:
                continue
            start, end = pd.Timestamp(S.date(p[0])), pd.Timestamp(S.date(p[1]))
            ens = ensemble(ctx, files, res, window=(start, end))
            for basin, (obs, sim, _) in ens.items():
                wy = obs.index.year + (obs.index.month >= 10)
                for year in np.unique(wy):
                    o, s = obs[wy == year], sim[wy == year]
                    ok = o.notna() & s.notna()
                    if ok.sum() < 30:
                        continue
                    nse = 1 - np.sum((s[ok] - o[ok]) ** 2) / np.sum((o[ok] - o[ok].mean()) ** 2)
                    rows.append({"resolution": res, "model": spec.id, "basin": basin, "water_year": int(year),
                                 "NSE": float(nse)})
    df = pd.DataFrame(rows)
    slopes = []
    if not df.empty:
        med = df.groupby(["resolution", "model", "water_year"])["NSE"].median().reset_index()
        for (res, model), g in med.groupby(["resolution", "model"]):
            if len(g) >= 3:
                slope = np.polyfit(g["water_year"], g["NSE"], 1)[0]
                slopes.append({"resolution": res, "model": model, "NSE_trend_per_decade": 10 * slope})
    return {"per_year": df, "trend": pd.DataFrame(slopes)}


def synthetic_test(ctx: Context):
    rows = []
    for f in sorted((ctx.out / "synthetic" / "runs").glob("*/done.json")):
        info = json.loads(f.read_text())
        nse = list(info["nse"].values())
        rows.append({"tau": info["tau"], "model": info["model"], "seed": info["seed"],
                     "NSE_median": float(np.median(nse)), **{f"R2_{k}": v for k, v in info["probe_r2"].items()},
                     "train_minutes": info["train_seconds"] / 60})
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    summary = df.groupby(["tau", "model"]).agg(NSE=("NSE_median", "mean"), NSE_sd=("NSE_median", "std"),
                                               R2_gw=("R2_gw", "mean"), R2_soil=("R2_soil", "mean"),
                                               R2_swe=("R2_swe", "mean"), n_seeds=("seed", "size")).reset_index()
    return {"runs": df, "summary": summary}


def missing_test(ctx: Context):
    f = ctx.out / "missing_forcing" / "predictions.csv"
    if not f.is_file():
        return {}
    p = pd.read_csv(f, dtype={"basin": str}, parse_dates=["date"])
    ens = p.groupby(["test", "model", "eval_mode", "basin", "date"])[["obs", "sim"]].mean().reset_index()
    rows = []
    for (test, model, mode, basin), g in ens.groupby(["test", "model", "eval_mode", "basin"]):
        ok = g["obs"].notna() & g["sim"].notna()
        o, s = g.loc[ok, "obs"], g.loc[ok, "sim"]
        rows.append({"test": test, "model": model, "eval_mode": mode, "basin": basin,
                     "NSE": float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))})
    df = pd.DataFrame(rows)
    # the rows score different days (the reset rule leaves out whole segments with missing forcing, the carry rule
    # only the missing steps): score all rows of a basin again on the days that every row has
    ens = ens.assign(ok=ens["obs"].notna() & ens["sim"].notna())
    n_rows = ens.groupby(["test", "model", "eval_mode"]).ngroups
    have = ens[ens["ok"]].groupby(["basin", "date"]).size()
    common = have[have == n_rows].reset_index()[["basin", "date"]]
    c = ens[ens["ok"]].merge(common, on=["basin", "date"])
    common_rows = []
    for (test, model, mode, basin), g in c.groupby(["test", "model", "eval_mode", "basin"]):
        o, s = g["obs"], g["sim"]
        common_rows.append({"test": test, "model": model, "eval_mode": mode, "basin": basin, "n_days": len(g),
                            "NSE": float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))})
    dc = pd.DataFrame(common_rows)
    days = ens[ens["ok"]].groupby(["test", "model", "eval_mode", "basin"]).size().rename("n_days").reset_index()
    df = df.merge(days, on=["test", "model", "eval_mode", "basin"], how="left")
    summ = df.groupby(["test", "model", "eval_mode"]).agg(NSE=("NSE", "median"), n_days=("n_days", "median"))
    out = {"per_basin": df, "summary": summ.reset_index()}
    if not dc.empty:
        out["per_basin_common"] = dc
        out["summary_common"] = dc.groupby(["test", "model", "eval_mode"]).agg(
            NSE=("NSE", "median"), n_days=("n_days", "median")).reset_index()
    return out


# ======================================================================================================================
# Regime studies: tuning on validation, per-regime and seasonal comparisons
# ======================================================================================================================
def _holm_by(df: pd.DataFrame, keys: list, col: str = "p", out: str = "p_holm"):
    if df.empty or col not in df:
        return df
    df[out] = np.nan
    for _, idx in df.groupby(keys).groups.items():
        df.loc[idx, out] = holm(df.loc[idx, col])
    return df


def tuning_test(ctx: Context):
    """Each strategy's variants (learning rate, update budget, basins or segments per batch): the variant with the
    best median NSE on the VALIDATION period of the training basins is chosen; the chosen variants are then compared
    on the test period (gauged and held-out basins). The test period plays no part in the choice."""
    t = ctx.cfg["tests"].get("tuning")
    if not t:
        return {}
    seeds = test_seeds(ctx, "tuning")
    rows, chosen, stats = [], [], []
    for res in ("daily", "hourly"):
        specs = specs_of(ctx, "tuning", res)
        if not specs:
            continue
        win = ctx.window_of(res, "validation")
        res_rows = []
        for spec in specs:
            row = {"resolution": res, "strategy": spec.strategy, "model": spec.id, "label": S.describe(spec),
                   "lr_factor": spec.lr_factor, "epochs": S.epochs_of(spec, ctx.cfg, ctx.n_train),
                   "updates": S.epochs_of(spec, ctx.cfg, ctx.n_train) * S.updates_per_epoch(spec, ctx.cfg, ctx.n_train)}
            for tag, col, window in (("validation", "validation_NSE", win), ("gauged", "test_gauged_NSE", None),
                                     ("ungauged", "test_ungauged_NSE", None)):
                df = model_metrics(ctx, tag, spec, res, window=window, seeds=seeds)
                row[col] = float(np.nanmedian(df["NSE"])) if df is not None and not df.empty else np.nan
            row.update(run_cost(ctx, spec))
            res_rows.append(row)
        df = pd.DataFrame(res_rows)
        df["chosen"] = False
        winners = {}
        for strategy, g in df.groupby("strategy"):
            g = g.dropna(subset=["validation_NSE"])
            if g.empty:
                continue
            best = g.sort_values(["validation_NSE", "model"], ascending=[False, True]).index[0]
            df.loc[best, "chosen"] = True
            winners[strategy] = df.loc[best, "model"]
            chosen.append({"resolution": res, "strategy": strategy, "model": winners[strategy],
                           "validation_NSE": df.loc[best, "validation_NSE"], "n_variants": len(g),
                           "n_variants_planned": int((df["strategy"] == strategy).sum())})
        counts = df.groupby("strategy").size()
        if counts.nunique() > 1:
            ctx.notes.append(f"tuning ({res}): unequal numbers of variants per strategy {dict(counts)} -- the budget "
                             f"is not the same for every strategy")
        rows.append(df)
        by_id = {s.id: s for s in specs}
        pairs = [(a, b) for a, b in (("parallel", "fssts"), ("homogeneous", "fssts"), ("parallel", "homogeneous"))
                 if a in winners and b in winners]
        for tag in ("gauged", "ungauged"):
            for a, b in pairs:
                ta, tb = paired_tables(ctx, tag, by_id[winners[a]], by_id[winners[b]], res, seeds)
                if ta is None or tb is None or ta.empty or tb.empty:
                    continue
                for metric in ctx.metrics:
                    stats.append({"resolution": res, "test": tag, "model": winners[a], "against": winners[b],
                                  "metric": metric, **paired(ctx, ta, tb, metric)})
    st = _holm_by(pd.DataFrame(stats), ["resolution", "test", "metric"])
    return {"variants": pd.concat(rows) if rows else pd.DataFrame(), "chosen": pd.DataFrame(chosen), "stats": st}


def comparison_pairs(ctx: Context, res: str, test: str = "main"):
    """(model, against) pairs of the regime and seasonal tables: statistics.regime_comparisons, else the reference
    model against every other model of the test."""
    pairs = (ctx.cfg["statistics"].get("regime_comparisons") or {}).get(res)
    ids = [s.id for s in specs_of(ctx, test, res)]
    if pairs:
        return [(a, b) for a, b in pairs if a in ids and b in ids]
    ref = ctx.cfg["statistics"]["reference"].get(res)
    return [(ref, o) for o in ids if ref in ids and o != ref]


def regime_test(ctx: Context, tuning: dict):
    """Main comparison (and the tuned variants) within each regime: median NSE per model, paired tests of each pair
    of statistics.regime_comparisons with Holm's correction over regimes and pairs (per resolution, test, metric)."""
    if not ctx.regimes:
        return {}
    order = ctx.regime_order or sorted(set(ctx.regimes.values()))
    seeds = test_seeds(ctx, "main")
    summary, stats = [], []
    sources = [("main", lambda res: comparison_pairs(ctx, res))]
    chosen = tuning.get("chosen") if tuning else None
    if chosen is not None and not chosen.empty:
        def tuned_pairs(res):
            w = dict(zip(chosen[chosen["resolution"] == res]["strategy"], chosen[chosen["resolution"] == res]["model"]))
            return [(w[a], w[b]) for a, b in (("parallel", "fssts"), ("homogeneous", "fssts")) if a in w and b in w]
        sources.append(("tuned", tuned_pairs))
    for source, pairs_of in sources:
        test_name = "main" if source == "main" else "tuning"
        s_seeds = seeds if source == "main" else test_seeds(ctx, "tuning")
        for res in ("daily", "hourly"):
            pairs = pairs_of(res)
            ids = list(dict.fromkeys([m for pair in pairs for m in pair]))
            specs = {s.id: s for s in specs_of(ctx, test_name, res)}
            for tag in ("gauged", "ungauged"):
                tables = {}
                for a, b in pairs:
                    if a not in specs or b not in specs:
                        continue
                    ta, tb = paired_tables(ctx, tag, specs[a], specs[b], res, s_seeds)
                    if ta is None or tb is None or ta.empty or tb.empty:
                        continue
                    tables[a], tables[b] = ta, tb
                    for regime in order:
                        basins = {b_ for b_, r in ctx.regimes.items() if r == regime}
                        sa, sb = ta[ta["basin"].isin(basins)], tb[tb["basin"].isin(basins)]
                        for metric in ctx.metrics:
                            stats.append({"source": source, "resolution": res, "test": tag, "regime": regime,
                                          "model": a, "against": b, "metric": metric, **paired(ctx, sa, sb, metric)})
                for model_id in ids:
                    if model_id not in tables:
                        continue
                    df = tables[model_id]
                    for regime in order:
                        sel = df[df["basin"].isin({b_ for b_, r in ctx.regimes.items() if r == regime})]
                        summary.append({"source": source, "resolution": res, "test": tag, "regime": regime,
                                        "model": model_id, "n_basins": int(sel["NSE"].notna().sum()),
                                        "median_NSE": float(np.nanmedian(sel["NSE"])) if len(sel) else np.nan,
                                        "median_KGE": float(np.nanmedian(sel["KGE"])) if "KGE" in sel and len(sel)
                                        else np.nan})
    st = pd.DataFrame(stats)
    st = _holm_by(st, ["source", "resolution", "test", "metric"])
    if "p_equiv" in st:
        st = _holm_by(st, ["source", "resolution", "test", "metric"], "p_equiv", "p_equiv_holm")
    return {"summary": pd.DataFrame(summary), "stats": st}


SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def seasonal_metrics(ctx: Context, tag: str, spec: S.Spec, res: str, seeds: list) -> pd.DataFrame:
    """Per basin and season: NSE (against the season's own mean flow) and percent bias of the seed ensemble."""
    files = {s: f for s, f in ctx.result_files(tag, spec).items() if s in set(seeds)}
    if not files:
        return pd.DataFrame()
    used = sorted(files)
    cache = ctx.res_dir / "cache" / f"seasonal__{tag}__{spec.safe}__{res}__seeds{'-'.join(map(str, used))}.csv"
    stamp = max(f.stat().st_mtime for f in files.values())
    if cache.is_file() and cache.stat().st_mtime >= stamp:
        return pd.read_csv(cache, dtype={"basin": str})
    rows = []
    for basin, (obs, sim, _) in ensemble(ctx, files, res).items():
        month = obs.index.month
        for season, months in SEASONS.items():
            sel = np.isin(month, months) & obs.notna().to_numpy() & sim.notna().to_numpy()
            o, s = obs.to_numpy(float)[sel], sim.to_numpy(float)[sel]
            if len(o) < 30 or np.sum((o - o.mean()) ** 2) <= 0:
                continue
            rows.append({"basin": basin, "model": spec.id, "tag": tag, "resolution": res, "season": season,
                         "NSE": float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)),
                         "pbias": float(100 * (s.sum() - o.sum()) / o.sum()) if o.sum() > 0 else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def seasonal_test(ctx: Context):
    """Skill by season for the pairs of statistics.regime_comparisons, in every regime and over all basins: is the
    gain of a persistent model where its memory should matter (e.g. the late snowmelt season, JJA, hourly)?"""
    t = ctx.cfg["statistics"].get("seasonal")
    if not t:
        return {}
    rows = []
    regimes = ctx.regimes
    groups = (["all"] + (ctx.regime_order or sorted(set(regimes.values())))) if regimes else ["all"]
    for res in ("daily", "hourly"):
        pairs = comparison_pairs(ctx, res)
        specs = {s.id: s for s in specs_of(ctx, "main", res)}
        for tag in [x for x in ("gauged", "ungauged") if x in t.get("basins", ["gauged"])]:
            for a, b in pairs:
                if a not in specs or b not in specs:
                    continue
                common = set(ctx.result_files(tag, specs[a])) & set(ctx.result_files(tag, specs[b])) \
                    & set(test_seeds(ctx, "main"))
                if not common:
                    continue
                da = seasonal_metrics(ctx, tag, specs[a], res, sorted(common))
                db = seasonal_metrics(ctx, tag, specs[b], res, sorted(common))
                if da.empty or db.empty:
                    continue
                m = da.merge(db, on=["basin", "season"], suffixes=("_a", "_b"))
                for group in groups:
                    sel = m if group == "all" else m[m["basin"].map(regimes).eq(group)]
                    for season in SEASONS:
                        s = sel[sel["season"] == season]
                        a_df = s[["basin", "NSE_a"]].rename(columns={"NSE_a": "NSE"})
                        b_df = s[["basin", "NSE_b"]].rename(columns={"NSE_b": "NSE"})
                        out = paired(ctx, a_df, b_df, "NSE")
                        rows.append({"resolution": res, "test": tag, "regime": group, "season": season, "model": a,
                                     "against": b, **out,
                                     "median_pbias_model": float(np.nanmedian(s["pbias_a"])) if len(s) else np.nan,
                                     "median_pbias_against": float(np.nanmedian(s["pbias_b"])) if len(s) else np.nan})
    df = _holm_by(pd.DataFrame(rows), ["resolution", "test", "model", "against"])
    return {"by_season": df}


def basin_groups(ctx: Context, main: dict):
    rows = []
    pb = main.get("per_basin")
    if pb is None or pb.empty:
        return pd.DataFrame()
    groups = dict(ctx.cfg.get("basin_groups") or {})
    for regime in ctx.regime_order or sorted(set(ctx.regimes.values())):
        groups[f"regime: {regime}"] = [b for b, r in ctx.regimes.items() if r == regime]
    for group, basins in groups.items():
        sel = pb[pb["basin"].isin([str(b).zfill(8) for b in basins])]
        for (res, tag, model), g in sel.groupby(["resolution", "tag", "model"]):
            rows.append({"group": group, "resolution": res, "test": tag, "model": model, "n_basins": len(g),
                         "median_NSE": float(g["NSE"].median())})
    return pd.DataFrame(rows)


def sampler_state_age(ctx: Context):
    """State age (updates between producing and using a cached state) of the repository's own samplers: one epoch,
    synthetic window lists, no data needed. For this study's training basins and for every basin count listed in
    tests.state_age.sampler_basins ('train' = this study's), e.g. all of CAMELS-US: the state age of the
    homogeneous strategy grows with the number of basins, so a small study alone would understate it."""
    t = ctx.cfg["tests"].get("state_age") or {}
    counts = []
    for n in t.get("sampler_basins") or ["train"]:
        n = ctx.n_train if n == "train" else int(n)
        if n >= 1 and n not in counts:
            counts.append(n)
    return pd.concat([_sampler_state_age(ctx, n) for n in counts], ignore_index=True)


def _sampler_state_age(ctx: Context, N: int):
    import random
    from neuralhydrology.training.basetrainer import BasinChronoInterleaveBatchSampler
    from neuralhydrology.training.parallel_sampler import ParallelBasinBatchSampler
    rows = []
    windows = S.n_days(ctx.cfg["periods"]["train"]) // 12
    step = np.timedelta64(1, "D")
    t0 = np.datetime64("1990-10-01", "ns")
    items, owner, idx = {}, {}, 0
    for b in range(N):
        items[b] = []
        for k in range(windows):
            s = t0 + k * 12 * step
            items[b].append((idx, s, s + 11 * step))
            owner[idx] = b
            idx += 1

    def ages(batches):
        last, out = {}, []
        for t, batch in enumerate(batches):
            seen = set()
            for i in batch:
                b = owner[i]
                if b in last and b not in seen:
                    out.append(t - last[b])
                seen.add(b)
            for i in batch:
                last[owner[i]] = t
        return np.array(out)

    for n in sorted({1, 4, 8, 16, 32, 64, 128, 256, N}):
        if n > N:
            continue
        s = ParallelBasinBatchSampler(items, n_basins_per_batch=n, step=step, fill_partial_batches=True, seed=111)
        s.set_epoch(1)
        a = ages(list(s))
        rows.append({"strategy": "parallel", "basins_per_batch": n, "mean": a.mean(), "median": np.median(a),
                     "p05": np.quantile(a, 0.05), "p95": np.quantile(a, 0.95), "max": a.max()})
    for B in (8,):
        b2b = {b: [[i for i, _, _ in its[j:j + B]] for j in range(0, len(its), B)] for b, its in items.items()}
        s = BasinChronoInterleaveBatchSampler(b2b, seed=111)
        s.set_epoch(1)
        a = ages(list(s))
        rows.append({"strategy": "homogeneous", "basins_per_batch": 1, "mean": a.mean(), "median": np.median(a),
                     "p05": np.quantile(a, 0.05), "p95": np.quantile(a, 0.95), "max": a.max()})
    del random
    return pd.DataFrame(rows).assign(n_train=N, segment_days=12)


# ======================================================================================================================
# Report
# ======================================================================================================================
def fmt(x, digits=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    if isinstance(x, (float, np.floating)):
        return f"{x:.{digits}f}"
    return str(x)


def md(df: pd.DataFrame, cols=None, digits=3) -> list:
    if df is None or df.empty:
        return ["(no results yet)", ""]
    cols = cols or list(df.columns)
    cols = [c for c in cols if c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        lines.append("| " + " | ".join(fmt(r[c], digits) for c in cols) + " |")
    return lines + [""]


def save(ctx: Context, name: str, df):
    if isinstance(df, pd.DataFrame) and not df.empty:
        df.to_csv(ctx.res_dir / "tables" / f"{name}.csv", index=False)


def make_all(cfg: dict, out_dir: Path, args=None):
    import cp_figures as F
    ctx = Context(cfg, out_dir)
    print(f"Scoring window: daily {ctx.windows['daily'][0]:%Y-%m-%d} – {ctx.windows['daily'][1]:%Y-%m-%d}, "
          f"hourly {ctx.windows['hourly'][0]:%Y-%m-%d %H:%M} – {ctx.windows['hourly'][1]:%Y-%m-%d %H:%M}")
    res = {}
    steps = [("main", lambda: main_test(ctx)), ("depth", lambda: depth_test(ctx)),
             ("state_age", lambda: state_age_test(ctx)), ("memory", lambda: memory_test(ctx)),
             ("train_deploy", lambda: train_deploy_test(ctx)), ("cost", lambda: cost_test(ctx)),
             ("ordering", lambda: ordering_test(ctx)), ("synthetic", lambda: synthetic_test(ctx)),
             ("missing", lambda: missing_test(ctx)), ("low_flow", lambda: low_flow_test(ctx))]
    for name, fn in steps:
        print(f"  {name} ...", flush=True)
        try:
            res[name] = fn()
        except Exception as err:  # noqa: BLE001 - one failing part must not stop the report
            import traceback
            traceback.print_exc()
            res[name] = {}
            ctx.notes.append(f"{name}: failed ({type(err).__name__}: {err})")
    res["where"] = where_test(ctx, res.get("main", {}), res.get("depth", {}))
    res["groups"] = basin_groups(ctx, res.get("main", {}))
    for name, fn in (("tuning", lambda: tuning_test(ctx)), ("regimes", lambda: regime_test(ctx, res.get("tuning", {}))),
                     ("seasonal", lambda: seasonal_test(ctx))):
        print(f"  {name} ...", flush=True)
        try:
            res[name] = fn()
        except Exception as err:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            res[name] = {}
            ctx.notes.append(f"{name}: failed ({type(err).__name__}: {err})")
    try:
        res["sampler"] = sampler_state_age(ctx)
    except Exception as err:  # noqa: BLE001
        res["sampler"] = pd.DataFrame()
        ctx.notes.append(f"sampler state age: {err}")
    for name, part in res.items():
        if isinstance(part, dict):
            for k, v in part.items():
                save(ctx, f"{name}_{k}", v.drop(columns=["per_basin"], errors="ignore")
                     if isinstance(v, pd.DataFrame) and "per_basin" in v.columns and k != "per_basin" else v)
        else:
            save(ctx, name, part)
    fctx = F.FigureContext.gather(ctx, res)
    try:
        print(f"  figure data: {fctx.dump(res)}", flush=True)
    except Exception as err:  # noqa: BLE001 - the figures do not need the file
        ctx.notes.append(f"figure data not saved ({type(err).__name__}: {err})")
    print("  figures ...", flush=True)
    figures = F.make_figures(fctx, res)
    ctx.notes += fctx.notes
    write_report(ctx, res, figures)
    print(f"Wrote {ctx.res_dir / 'RESULTS.md'} and {len(figures)} figure(s) in {ctx.res_dir / 'figures'}")


def write_report(ctx: Context, res: dict, figures: list):
    cfg = ctx.cfg
    L = [f"# Combined paper: results ({datetime.now():%Y-%m-%d %H:%M})", ""]
    if cfg.get("_smoke"):
        L += ["**SMOKE TEST on the repository's 4-basin test data: the numbers mean nothing.**", ""]
    w = ctx.windows
    L += [f"Training basins: {ctx.n_train}; held-out (ungauged) basins: {len(ctx.held_basins)}. Seeds: {cfg['seeds']}. "
          f"Scoring window: daily {w['daily'][0]:%Y-%m-%d} to {w['daily'][1]:%Y-%m-%d}; hourly "
          f"{w['hourly'][0]:%Y-%m-%d %H:%M} to {w['hourly'][1]:%Y-%m-%d %H:%M}. Metrics of the seed-ensemble mean; "
          f"95 % intervals: bootstrap over basins ({cfg['statistics']['n_bootstrap']} resamples).", ""]
    m = res.get("main", {})
    L += ["## 1. Main comparison", ""]
    L += md(m.get("summary"), ["resolution", "test", "model", "NSE_median", "NSE_ci_low", "NSE_ci_high",
                               "median_KGE", "NSE_seed_min", "NSE_seed_max", "NSE_n_basins", "train_minutes",
                               "peak_gpu_mb"])
    st = m.get("stats")
    if st is not None and not st.empty:
        L += ["Paired tests of the reference model against each other model (NSE):", ""]
        L += md(st[st["metric"] == "NSE"], ["resolution", "test", "model", "against", "median_diff", "ci_low",
                                            "ci_high", "p_holm", "share_better", "n_basins"], 4)
    ps = m.get("pair_stats")
    if ps is not None and not ps.empty:
        L += ["Paired tests of the pairs of statistics.regime_comparisons over all basins (NSE; Holm's correction over "
              "these pairs; p_equiv: TOST, |median difference| < statistics.equivalence_margin):", ""]
        L += md(ps[ps["metric"] == "NSE"], ["resolution", "test", "model", "against", "median_diff", "ci_low",
                                            "ci_high", "p_holm", "p_equiv", "share_better", "n_basins"], 4)
    L += ["## 2. Carrying the state at every gradient depth", ""]
    d = res.get("depth", {})
    L += md(d.get("summary"), ["resolution", "test", "model", "depth_days", "median", "ci_low", "ci_high",
                               "seed_min", "seed_max", "train_minutes"])
    L += ["Effect of carrying the state (model minus its +nocarry twin, NSE):", ""]
    L += md(d.get("gains"), ["resolution", "test", "model", "depth_days", "median_diff", "ci_low", "ci_high",
                             "p_holm", "share_better", "n_basins"], 4)
    if d.get("gains_main") is not None and not d["gains_main"].empty:
        L += ["Effect of carrying the state for the models of the main comparison (carry minus its +nocarry twin on the "
              "seeds of this test; Holm's correction within each resolution and basin set):", ""]
        L += md(d["gains_main"], ["resolution", "test", "model", "median_carry", "median_reset", "median_diff",
                                  "ci_low", "ci_high", "p_holm", "share_better", "n_basins"], 4)
    L += ["## 3. State age: staleness of reused states", ""]
    sa = res.get("state_age", {})
    L += ["State age of the samplers (updates between producing and using a cached state; 12-day segments), for "
          "this study's training basins and for the basin counts in tests.state_age.sampler_basins:", ""]
    L += md(res.get("sampler"), ["n_train", "strategy", "basins_per_batch", "mean", "median", "p95", "max"], 1)
    L += md(sa.get("summary"), ["resolution", "model", "state_age_median", "state_age_p90", "h_gap_median",
                                "c_gap_median", "loss_gap_median", "grad_cos_median", "n_probes"], 4)
    L += md(sa.get("performance"), ["resolution", "model", "basins_per_batch", "burn_in", "median", "ci_low",
                                    "ci_high", "train_minutes"])
    L += ["## 4. Memory horizon", ""]
    mh = res.get("memory", {})
    L += md(mh.get("horizon"), ["resolution", "model", "kind", "steps", "median", "ci_low", "ci_high"])
    imp = mh.get("impulse")
    if imp is not None and not imp.empty:
        s = imp.groupby(["resolution", "model"]).agg(memory_days_median=("memory_days", "median"),
                                                     censored=("censored", "mean"),
                                                     carryover_median=("carryover", "median"),
                                                     n_basins=("basin", "size")).reset_index()
        L += ["Impulse response (precipitation of one water year x factor): days until the change in simulated "
              "flow falls below 5 % of its size during the perturbed year (censored = share of basins where it never "
              "did before the end of the test period):", ""]
        L += md(s, digits=2)
    L += ["## 5. Train–deploy consistency", ""]
    L += md(res.get("train_deploy", {}).get("summary"), ["resolution", "model", "mode", "native", "median",
                                                         "ci_low", "ci_high"])
    L += ["## 6. Cost", ""]
    c = res.get("cost", {})
    L += md(c.get("microbenchmark"), ["name", "status", "seconds_per_update", "updates_per_epoch",
                                      "minutes_per_epoch", "peak_gpu_mb"], 4)
    L += md(c.get("scaling"), ["model", "n_basins", "seconds_per_update", "updates_per_epoch", "minutes_per_epoch",
                               "peak_gpu_mb"], 4)
    L += ["## 7. Where carrying the state helps", ""]
    wh = res.get("where", {})
    L += md(wh.get("correlations"), ["resolution", "comparison", "attribute", "spearman_rho", "rho_ci_low",
                                     "rho_ci_high", "p_holm", "n"])
    L += md(wh.get("signatures"), ["resolution", "model", "metric", "median_abs_error"])
    L += ["Basin groups:", ""] + md(res.get("groups"))
    L += ["## 8. Ordering within an epoch", ""] + md(res.get("ordering", {}).get("trend"), digits=4)
    L += ["## 9. Synthetic basins with known memory", ""] + md(res.get("synthetic", {}).get("summary"))
    L += ["## 10. Missing forcing", ""] + md(res.get("missing", {}).get("summary"))
    if ctx.regimes:
        L += ["## 11. Regimes: where the persistent strategies should help", ""]
        how = ctx.out / "basin_lists" / "subset.txt"
        if how.is_file():
            L += ["```", how.read_text().strip(), "```", ""]
        rg = res.get("regimes", {})
        L += ["Median NSE by regime (seed ensembles):", ""]
        L += md(rg.get("summary"), ["source", "resolution", "test", "regime", "model", "median_NSE", "median_KGE",
                                    "n_basins"])
        st = rg.get("stats")
        if st is not None and not st.empty:
            L += ["Paired comparisons within each regime (NSE; Holm over regimes and pairs; p_equiv_holm: "
                  "equivalence within the margin of statistics.equivalence_margin):", ""]
            L += md(st[st["metric"] == "NSE"], ["source", "resolution", "test", "regime", "model", "against",
                                                "median_diff", "ci_low", "ci_high", "p_holm", "p_equiv_holm",
                                                "share_better", "n_basins"], 4)
            L += ["Low and high flows within each regime (FLV, FHV: smaller absolute bias is better):", ""]
            L += md(st[st["metric"].isin(["FLV", "FHV"]) & (st["source"] == "main")],
                    ["resolution", "test", "regime", "model", "against", "metric", "median_diff", "p_holm",
                     "share_better", "n_basins"], 3)
    tu = res.get("tuning", {})
    if tu:
        L += ["## 12. Equal-budget tuning, chosen on the validation period", ""]
        L += md(tu.get("chosen"), ["resolution", "strategy", "model", "validation_NSE", "n_variants",
                                   "n_variants_planned"])
        L += md(tu.get("variants"), ["resolution", "strategy", "model", "lr_factor", "updates", "validation_NSE",
                                     "test_gauged_NSE", "test_ungauged_NSE", "train_minutes", "chosen"])
        st = tu.get("stats")
        if st is not None and not st.empty:
            L += ["Chosen variants on the test period (paired, NSE):", ""]
            L += md(st[st["metric"] == "NSE"], ["resolution", "test", "model", "against", "median_diff", "ci_low",
                                                "ci_high", "p_holm", "p_equiv", "share_better", "n_basins"], 4)
    se = res.get("seasonal", {}).get("by_season")
    if se is not None and not se.empty:
        L += ["## 13. By season (NSE within each season; Holm over regimes and seasons per pair)", ""]
        L += md(se, ["resolution", "test", "regime", "season", "model", "against", "median_diff", "ci_low",
                     "ci_high", "p_holm", "share_better", "median_pbias_model", "median_pbias_against",
                     "n_basins"], 3)
    L += ["## Figures", ""] + [f"![{f.stem}](figures/{f.name})" for f in figures if f.suffix == ".png"] + [""]
    if ctx.notes:
        L += ["## Notes", ""] + [f"- {n}" for n in ctx.notes] + [""]
    (ctx.res_dir / "RESULTS.md").write_text("\n".join(L) + "\n")

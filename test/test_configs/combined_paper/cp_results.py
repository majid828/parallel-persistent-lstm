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
    (smaller is better).
Writes <out-dir>/results/: RESULTS.md, tables/*.csv, figures/*.png|pdf, cache/ (per-basin metrics, reused).
"""
import json
import pickle
import re
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import cp_setup as S

HIGHER_BETTER = {"NSE", "KGE", "Pearson-r"}
DISTANCE = {"NSE": lambda v: -v, "KGE": lambda v: -v, "Pearson-r": lambda v: -v, "Alpha-NSE": lambda v: np.abs(v - 1),
            "Beta-KGE": lambda v: np.abs(v - 1), "FHV": np.abs, "FLV": np.abs, "Peak-Timing": np.abs}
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
                details = {"kind": "trainperiod"} if tag == "trainperiod" else {"kind": "x"}
                f = self.CP.eval_result_file(d, details)
                meta = d / "eval.json"
                if not meta.is_file() or json.loads(meta.read_text()).get("trained_run") != str(run):
                    continue
            if f.is_file():
                out[seed] = f
        return out

    # -- scoring window --------------------------------------------------------------------------------------------------
    def _common_window(self, res: str):
        p = self.cfg["periods"]["test"]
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
    return {"n_basins": len(m), "median_diff": float(np.median(diff)), "ci_low": lo, "ci_high": hi, "p": p,
            "share_better": float(np.mean(improvement > 0))}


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
    rows, per_basin, stats, curves = [], [], [], []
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
        for spec in specs:
            if spec.strategy != "mts" or res == "daily":
                c = validation_curve(ctx, spec)
                if not c.empty:
                    curves.append(c.assign(resolution=res))
    out = {"summary": pd.DataFrame(rows), "per_basin": pd.concat(per_basin) if per_basin else pd.DataFrame(),
           "stats": pd.DataFrame(stats), "curves": pd.concat(curves) if curves else pd.DataFrame()}
    if not out["stats"].empty:
        out["stats"]["p_holm"] = np.nan
        for _, idx in out["stats"].groupby(["resolution", "test", "metric"]).groups.items():
            out["stats"].loc[idx, "p_holm"] = holm(out["stats"].loc[idx, "p"])
    return out


def depth_test(ctx: Context):
    rows, gains = [], []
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
                    twin = S.Spec(spec.strategy, spec.resolution, spec.length, spec.batch, spec.n_basins, True)
                    if spec.id in tables and twin.id in tables:
                        ta, tb = paired_tables(ctx, tag, spec, twin, res, seeds)
                        if ta is None or tb is None or ta.empty or tb.empty:
                            continue
                        out = paired(ctx, ta, tb)
                        m = ta[["basin", "NSE"]].merge(tb[["basin", "NSE"]], on="basin", suffixes=("", "_nocarry"))
                        gains.append({"resolution": res, "test": tag, "model": spec.id, "strategy": spec.strategy,
                                      "depth_days": spec.depth_days(), **out,
                                      "per_basin": json.dumps(dict(zip(m["basin"], m["NSE"] - m["NSE_nocarry"])))})
    g = pd.DataFrame(gains)
    if not g.empty:
        g["p_holm"] = np.nan
        for _, idx in g.groupby(["resolution", "test"]).groups.items():
            g.loc[idx, "p_holm"] = holm(g.loc[idx, "p"])
    return {"summary": pd.DataFrame(rows), "gains": g}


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
    rows = []
    for f in sorted((ctx.out / "cost" / "scaling").glob("*/done.json")):
        rows.append(json.loads(f.read_text()))
    if rows:
        out["scaling"] = pd.DataFrame(rows)
    return out


def where_test(ctx: Context, main: dict, depth: dict):
    t = ctx.cfg["tests"].get("where_it_helps")
    if not t:
        return {}
    data_dir = Path(ctx.cfg["data"]["data_dir"]).expanduser()
    attrs, _ = S.attribute_table(data_dir, list(dict.fromkeys(list(t["attributes"]) + ["baseflow_index"])))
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
                    corr.append({"resolution": res, "comparison": label, "attribute": k, "spearman_rho": rho,
                                 "p": p, "n": len(ok)})
        for spec in specs_of(ctx, "main", res):
            df = model_metrics(ctx, tag, spec, res, seeds=test_seeds(ctx, "main"))
            if df is None or df.empty:
                continue
            for metric in t["signatures"]:
                if metric in df:
                    sig.append({"resolution": res, "model": spec.id, "metric": metric,
                                "median_abs_error": float(np.nanmedian(DISTANCE[metric](df[metric].to_numpy())))})
    return {"per_basin": pd.DataFrame(rows), "correlations": pd.DataFrame(corr), "signatures": pd.DataFrame(sig)}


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
    return {"per_basin": df, "summary": df.groupby(["test", "model", "eval_mode"])["NSE"].median().reset_index()}


def basin_groups(ctx: Context, main: dict):
    rows = []
    pb = main.get("per_basin")
    if pb is None or pb.empty:
        return pd.DataFrame()
    for group, basins in (ctx.cfg.get("basin_groups") or {}).items():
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
             ("missing", lambda: missing_test(ctx))]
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
    figures = F.make_figures(ctx, res)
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
    L += ["## 1. Main comparison (comments 2, 3)", ""]
    L += md(m.get("summary"), ["resolution", "test", "model", "NSE_median", "NSE_ci_low", "NSE_ci_high",
                               "median_KGE", "NSE_seed_min", "NSE_seed_max", "NSE_n_basins", "train_minutes",
                               "peak_gpu_mb"])
    st = m.get("stats")
    if st is not None and not st.empty:
        L += ["Paired tests of the reference model against each other model (NSE):", ""]
        L += md(st[st["metric"] == "NSE"], ["resolution", "test", "model", "against", "median_diff", "ci_low",
                                            "ci_high", "p_holm", "share_better", "n_basins"], 4)
    L += ["## 2. Carrying the state at every gradient depth (comments 2, 4)", ""]
    d = res.get("depth", {})
    L += md(d.get("summary"), ["resolution", "test", "model", "depth_days", "median", "ci_low", "ci_high",
                               "seed_min", "seed_max", "train_minutes"])
    L += ["Effect of carrying the state (model minus its +nocarry twin, NSE):", ""]
    L += md(d.get("gains"), ["resolution", "test", "model", "depth_days", "median_diff", "ci_low", "ci_high",
                             "p_holm", "share_better", "n_basins"], 4)
    L += ["## 3. State age: staleness of reused states (comment 5)", ""]
    sa = res.get("state_age", {})
    L += ["State age of the samplers (updates between producing and using a cached state; 12-day segments), for "
          "this study's training basins and for the basin counts in tests.state_age.sampler_basins:", ""]
    L += md(res.get("sampler"), ["n_train", "strategy", "basins_per_batch", "mean", "median", "p95", "max"], 1)
    L += md(sa.get("summary"), ["resolution", "model", "state_age_median", "state_age_p90", "h_gap_median",
                                "c_gap_median", "loss_gap_median", "grad_cos_median", "n_probes"], 4)
    L += md(sa.get("performance"), ["resolution", "model", "basins_per_batch", "burn_in", "median", "ci_low",
                                    "ci_high", "train_minutes"])
    L += ["## 4. Memory horizon (comment 4)", ""]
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
    L += ["## 5. Train–deploy consistency (comment 3)", ""]
    L += md(res.get("train_deploy", {}).get("summary"), ["resolution", "model", "mode", "native", "median",
                                                         "ci_low", "ci_high"])
    L += ["## 6. Cost (comment 3)", ""]
    c = res.get("cost", {})
    L += md(c.get("microbenchmark"), ["name", "status", "seconds_per_update", "updates_per_epoch",
                                      "minutes_per_epoch", "peak_gpu_mb"], 4)
    L += md(c.get("scaling"), ["model", "n_basins", "seconds_per_update", "updates_per_epoch", "minutes_per_epoch",
                               "peak_gpu_mb"], 4)
    L += ["## 7. Where carrying the state helps", ""]
    wh = res.get("where", {})
    L += md(wh.get("correlations"), ["resolution", "comparison", "attribute", "spearman_rho", "p", "n"])
    L += md(wh.get("signatures"), ["resolution", "model", "metric", "median_abs_error"])
    L += ["EAAI basin groups:", ""] + md(res.get("groups"))
    L += ["## 8. Ordering within an epoch", ""] + md(res.get("ordering", {}).get("trend"), digits=4)
    L += ["## 9. Synthetic basins with known memory", ""] + md(res.get("synthetic", {}).get("summary"))
    L += ["## 10. Missing forcing", ""] + md(res.get("missing", {}).get("summary"))
    L += ["## Figures", ""] + [f"![{f.stem}](figures/{f.name})" for f in figures if f.suffix == ".png"] + [""]
    if ctx.notes:
        L += ["## Notes", ""] + [f"- {n}" for n in ctx.notes] + [""]
    (ctx.res_dir / "RESULTS.md").write_text("\n".join(L) + "\n")

#!/usr/bin/env python
"""Length sweep for the HESS technical note, ungauged test: does the carried state stand in for a long input window?

Three model families are trained at several lengths, at daily or hourly resolution, and scored on the held-out
(ungauged) basins of an earlier HESS-note output folder:

  fssts      FSSTS-LSTM (cudalstm), input window of L time steps, zero state at the start of every window,
             random batches of 256 (as in hess_note_run_experiments.py)
  parallel   parallel persistent-state LSTM, segments of L time steps, ALL training basins in every batch (one
             segment of each basin), states carried from segment to segment within each basin
  ablated    the same as parallel, but with ablate_state_carry: true -- every segment starts from a zero state, in
             training and in evaluation. Same batches, same number of updates, same gradient span: the only
             difference to 'parallel' is that the state is not carried.

Default lengths (time steps):
                 daily (days)                 hourly (hours)
  fssts          30, 90, 180, 365*, 730       168, 720, 2160, 4320*
  parallel       12, 30, 90, 365              12, 48, 288, 2160
  ablated        12, 30, 90, 365              12, 48, 288, 2160
  * not trained again: the FSSTS-LSTM run of the earlier folder (365 d or 4320 h) is used, and so is its MTS-LSTM
    run, as a reference.

Nothing in the repository is changed. This file imports hess_note_run_experiments.py and hess_note_make_results.py,
changes their settings in memory for one length at a time, and trains each length in its own folder:
  <out-dir>/<resolution>/<family>_<length>/   (basin lists copied from the earlier folder; sweep_point.json holds the
                                                settings of that length, which the results step reads back)
Everything else is as in the earlier runs: same basins, periods, inputs, hidden size (256), 30 epochs, learning rates,
3 seeds. Only the ungauged test is run (held-out basins, never used in training). The evaluation warm-up of the
persistent models is rounded up to a whole number of segments.

Number of updates: with all basins in one batch, an epoch of the parallel model has one update per segment of the
training period (daily: 5475 days / L; hourly: 131,400 h / L), so long segments get few updates in 30 epochs (daily
365 d: 15 per epoch). Every persistent length processes each time step once per epoch, so 30 epochs is the same
amount of data for all of them. --min-updates N raises the number of epochs of a persistent length until it gets at
least N updates (learning-rate schedule scaled as in the run script); the results report the updates of every run.

Run from the repository folder, in tmux or screen on a remote machine (one resolution per command):
  PYTHONPATH=$PWD python test/test_configs/hess_note_length_sweep.py run --resolution daily \\
      --old-out-dir ~/hess_daily_ungauged --out-dir ~/hess_length_sweep --gpus 0 --check-only   # check only
  ... (the same without --check-only)                                                          # train and test
  PYTHONPATH=$PWD python test/test_configs/hess_note_length_sweep.py results --resolution daily \\
      --old-out-dir ~/hess_daily_ungauged --out-dir ~/hess_length_sweep                         # afterwards
  The same with --resolution hourly and --old-out-dir ~/hess_hourly_snow. Use --families and --lengths for a part
  of the sweep (e.g. --families parallel ablated first: those runs take minutes). Running the same command again
  continues where it stopped; finished lengths are kept.

Results (<out-dir>/results_<resolution>/): SWEEP.md, sweep_summary.csv, sweep_tests.csv, sweep_per_basin.csv and
fig_length_sweep_<resolution>.png/.pdf:
  (a) median NSE of the held-out basins against length (days), one line per family, MTS-LSTM as a reference line;
      bars: range of the single-seed medians
  (b) median NSE against median training time per run
  (c), (d) per-basin NSE of the parallel model minus the ablated model at the shortest segment (the effect of
      carrying the state) against CAMELS frac_snow and baseflow_index
Every model is scored on the same test window, the predictions of the 3 seeds averaged step by step (as in
hess_note_make_results.py). If a segment length does not divide the test period, the persistent model has no
prediction for its last time steps; then every model is scored on the shorter common window and SWEEP.md says so.
Paired Wilcoxon signed-rank tests (Holm-corrected) compare the parallel model with the ablated model at the same
length, and with FSSTS-LSTM at the earlier default length.
"""
import argparse
import contextlib
import copy
import io
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

SWEEP = {"daily": {"fssts": [30, 90, 180, 365, 730], "parallel": [12, 30, 90, 365], "ablated": [12, 30, 90, 365]},
         "hourly": {"fssts": [168, 720, 2160, 4320], "parallel": [12, 48, 288, 2160],
                    "ablated": [12, 48, 288, 2160]}}
# --smoke-test: the repository's 4-basin test data; lengths that do and do not divide the test period
SMOKE_SWEEP = {"daily": {"fssts": [5, 10, 20], "parallel": [7, 10, 30], "ablated": [7, 10, 30]},
               "hourly": {"fssts": [48, 96], "parallel": [7, 24, 48], "ablated": [7, 24, 48]}}
FAMILIES = ["parallel", "ablated", "fssts"]          # cheap ones first
STEPS_PER_DAY = {"daily": 1, "hourly": 24}
FREQ = {"daily": "1D", "hourly": "1h"}
UNIT = {"daily": "d", "hourly": "h"}
NAMES = {"fssts": "FSSTS-LSTM (input window)", "parallel": "Parallel persistent LSTM (segment)",
         "ablated": "Parallel, state reset each segment (ablation)", "mts": "MTS-LSTM (365 d + 336 h)"}
STYLE = {"fssts": ("#E69F00", "-", "o"), "parallel": ("#D55E00", "-", "s"), "ablated": ("#0072B2", ":", "^"),
         "mts": ("#56B4E9", "--", "D")}


def load_scripts():
    configs = Path(__file__).resolve().parent
    sys.path.insert(0, str(configs))
    import hess_note_run_experiments as rx
    import hess_note_make_results as mr
    return rx, mr


def read_data_dir(old: Path):
    for cfg in sorted((old / "configs").glob("*.yml")):
        for line in cfg.read_text().splitlines():
            if line.startswith("data_dir:"):
                return Path(line.split(":", 1)[1].strip().strip("'\""))
    return None


def base_model(family: str, resolution: str) -> str:
    return f"fssts_{resolution}" if family == "fssts" else f"parallel_{resolution}"


def default_fssts_length(base: dict, resolution: str) -> int:
    return base[f"fssts_{resolution}_seq"]


def point_setup(base: dict, resolution: str, family: str, length: int, epochs: int = None) -> dict:
    """The run script's settings for one length (a copy; the base settings are not changed)."""
    s = copy.deepcopy(base)
    if family == "fssts":
        s[f"fssts_{resolution}_seq"] = length
    else:
        s[f"window_{resolution}"] = length
        s[f"warmup_{resolution}"] = math.ceil(base[f"warmup_{resolution}"] / length) * length
    if epochs:
        s["epochs"] = int(epochs)
    return s


class Configured:
    """Set the run script's module settings for one family and restore them afterwards: basins per batch of the
    persistent models, the state-carry ablation, and the settings dict that its main() reads."""

    def __init__(self, rx, family: str, n_basins: int, setup: dict = None, smoke: bool = False):
        self.rx, self.family, self.n, self.setup, self.smoke = rx, family, n_basins, setup, smoke

    def __enter__(self):
        rx = self.rx
        self.saved = (rx.PERSISTENT_BATCH, rx.model_settings, rx.SETUP, rx.SMOKE)
        rx.PERSISTENT_BATCH = self.n
        original = self.saved[1]
        if self.family == "ablated":
            def ablated_settings(model, setup=None):
                cfg = original(model, setup)
                if cfg.get("model") == "persistentlstm":
                    cfg["ablate_state_carry"] = True
                return cfg
            rx.model_settings = ablated_settings
        if self.setup is not None:
            if self.smoke:
                rx.SMOKE = self.setup
            else:
                rx.SETUP = self.setup
        return self

    def __exit__(self, *exc):
        self.rx.PERSISTENT_BATCH, self.rx.model_settings, self.rx.SETUP, self.rx.SMOKE = self.saved
        return False


class _WithoutNext(io.TextIOBase):
    """stdout without the run script's own 'Next: python ...' hints, which do not apply to the sweep."""

    def __init__(self, stream):
        self.stream, self.buffer_ = stream, ""

    def write(self, text):
        self.buffer_ += text
        while "\n" in self.buffer_:
            line, self.buffer_ = self.buffer_.split("\n", 1)
            if " Next: " in line or line.startswith("Next: "):
                line = line.split("Next: ")[0].rstrip()
                if not line:
                    continue
            self.stream.write(line + "\n")
        return len(text)

    def flush(self):
        if self.buffer_:
            self.stream.write(self.buffer_)
            self.buffer_ = ""
        self.stream.flush()


def updates_per_epoch(rx, family: str, resolution: str, n_basins: int, setup: dict) -> int:
    with Configured(rx, family, n_basins):
        return rx.cost(base_model(family, resolution), n_basins, setup)[0]


def choose_epochs(rx, base: dict, family: str, resolution: str, length: int, n_basins: int, min_updates: int) -> int:
    epochs = base["epochs"]
    if family == "fssts" or not min_updates:
        return epochs
    per_epoch = updates_per_epoch(rx, family, resolution, n_basins, point_setup(base, resolution, family, length))
    return max(epochs, math.ceil(min_updates / max(per_epoch, 1)))


def selected_points(args, sweep: dict, base: dict):
    """(family, length) of the lengths to train, the earlier default FSSTS length excluded (it is reused)."""
    points = []
    for family in FAMILIES:
        if family not in args.families:
            continue
        lengths = args.lengths if args.lengths else sweep[args.resolution][family]
        for length in lengths:
            if family == "fssts" and length == default_fssts_length(base, args.resolution):
                continue
            points.append((family, int(length)))
    return points


def point_key(family: str, length) -> str:
    return family if length is None else f"{family}_{int(length)}"


def point_dir(root: Path, resolution: str, family: str, length: int) -> Path:
    return root / resolution / f"{family}_{length}"


def check_old(old: Path):
    for f in ("train_basins.txt", "ungauged_basins.txt"):
        if not (old / "basin_lists" / f).is_file():
            sys.exit(f"{old / 'basin_lists' / f} is missing: is {old} the earlier HESS-note output folder?")
    if not (old / "runs").is_dir():
        sys.exit(f"{old / 'runs'} is missing: is {old} the earlier HESS-note output folder?")


def copy_basin_lists(old: Path, pdir: Path):
    lists = pdir / "basin_lists"
    if lists.is_dir():
        for f in ("train_basins.txt", "ungauged_basins.txt"):
            if (lists / f).read_text() != (old / "basin_lists" / f).read_text():
                sys.exit(f"{lists / f} differs from {old / 'basin_lists' / f}. Use another --out-dir.")
    else:
        pdir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(old / "basin_lists", lists)


# =====================================================================================================================
# run
# =====================================================================================================================

def step_run(args, rx, base, sweep):
    old = args.old_out_dir.expanduser().resolve()
    root = args.out_dir.expanduser().resolve()
    if root == old or old in root.parents:
        sys.exit("--out-dir must be a NEW folder outside the earlier one.")
    check_old(old)
    data_dir = args.data_dir.expanduser().resolve() if args.data_dir else read_data_dir(old)
    if data_dir is None:
        sys.exit(f"No data_dir found in {old / 'configs'}; give --data-dir.")
    n = len(rx.read_basin_file(old / "basin_lists" / "train_basins.txt"))
    n_ungauged = len(rx.read_basin_file(old / "basin_lists" / "ungauged_basins.txt"))
    res, unit = args.resolution, UNIT[args.resolution]
    points = selected_points(args, sweep, base)
    if not points:
        sys.exit("No length selected (the earlier default FSSTS length is reused, not trained).")

    print("=" * 100)
    print(f"Length sweep, {res}, ungauged test: {n} training basins, {n_ungauged} held-out basins (from {old})")
    print(f"Reused from {old}: fssts_{res} at {default_fssts_length(base, res)} {unit} and mts (not trained again)")
    print(f"{'length':>14s}  {'updates/epoch':>13s}  {'epochs':>6s}  {'updates/run':>11s}  {'warm-up':>8s}  folder")
    plan = []
    for family, length in points:
        epochs = choose_epochs(rx, base, family, res, length, n, args.min_updates)
        s = point_setup(base, res, family, length, epochs)
        per_epoch = updates_per_epoch(rx, family, res, n, s)
        warm = "" if family == "fssts" else f"{s[f'warmup_{res}']} {unit}"
        pdir = point_dir(root, res, family, length)
        print(f"{family:>8s} {length:>5d}  {per_epoch:>13d}  {epochs:>6d}  {per_epoch * epochs:>11d}  {warm:>8s}  "
              f"{pdir}")
        plan.append((family, length, epochs, s, pdir))
    print("=" * 100)

    failed = []
    for family, length, epochs, s, pdir in plan:
        copy_basin_lists(old, pdir)
        info = {"resolution": res, "family": family, "length": length, "epochs": epochs,
                "warmup": None if family == "fssts" else s[f"warmup_{res}"],
                "basins_per_batch": None if family == "fssts" else n, "ablate_state_carry": family == "ablated",
                "old_out_dir": str(old), "smoke_test": bool(args.smoke_test)}
        info_file = pdir / "sweep_point.json"
        if info_file.is_file():
            stored = json.loads(info_file.read_text())
            if stored != info:
                differing = sorted(k for k in info if stored.get(k) != info[k])
                sys.exit(f"{info_file} was written with other settings ({', '.join(differing)}). Use another "
                         f"--out-dir, or the same options as before.")
        else:
            info_file.write_text(json.dumps(info, indent=2) + "\n")
        print(f"\n### {res} {family} {length} {unit}  ->  {pdir}")
        argv = ["--data-dir", str(data_dir), "--out-dir", str(pdir), "--models", base_model(family, res),
                "--gpus", *map(str, args.gpus), "--runs-per-gpu", str(args.runs_per_gpu), "--skip-gauged-test"]
        if args.seeds:
            argv += ["--seeds", *map(str, args.seeds)]
        if args.check_only:
            argv.append("--check-only")
        if args.smoke_test:
            argv.append("--smoke-test")
        with Configured(rx, family, n, s, args.smoke_test):
            out = _WithoutNext(sys.stdout)
            try:
                with contextlib.redirect_stdout(out):
                    rx.main(argv)
            except SystemExit as err:
                if err.code not in (0, None):
                    failed.append(f"{family} {length} {unit}: {err.code}")
            finally:
                out.flush()
    results = (f"PYTHONPATH=$PWD python {Path(__file__).resolve()} results --resolution {res} --old-out-dir {old} "
               f"--out-dir {root}" + (" --smoke-test" if args.smoke_test else ""))
    if failed:
        print(f"\n{len(failed)} length(s) did not finish:\n  " + "\n  ".join(failed))
        print("Fix the cause (see the logs in each folder), then run the same command again.")
        sys.exit(1)
    print(f"\n{'Checked' if args.check_only else 'Finished'}: {len(plan)} length(s). Next (results): {results}")


# =====================================================================================================================
# results
# =====================================================================================================================

def common_window(base: dict, resolution: str, persistent_points, mr):
    """(start, end, notes): the test window on which every model has predictions."""
    import pandas as pd
    freq = FREQ[resolution]
    start, end = mr.test_window(base, freq)
    step = pd.Timedelta(freq)
    n_test = int((end - start) / step) + 1
    covered, notes = n_test, []
    for family, length, setup in persistent_points:
        warm = setup[f"warmup_{resolution}"]
        c = ((warm + n_test) // length) * length - warm
        if c < n_test:
            notes.append(f"{family} {length} {UNIT[resolution]}: last {n_test - c} time steps without prediction")
        covered = min(covered, c)
    return start, start + (covered - 1) * step, n_test - covered, notes


def attributes(data_dir: Path):
    import pandas as pd
    frames = []
    for path in sorted((data_dir / "camels_attributes_v2.0").glob("camels_*.txt")):
        df = pd.read_csv(path, sep=";", header=0, dtype={"gauge_id": str})
        frames.append(df.set_index(df.pop("gauge_id").str.zfill(8)))
    table = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    return table.loc[:, ~table.columns.duplicated()]


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order, adjusted, running = np.argsort(p), np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def paired(wide, a: str, b: str, metric: str = "NSE"):
    """Paired two-sided Wilcoxon signed-rank test of column a against column b (larger is better)."""
    from scipy.stats import wilcoxon
    pair = wide[[a, b]].dropna()
    diff = pair[a].to_numpy() - pair[b].to_numpy()
    if len(pair) == 0:
        p = np.nan
    elif not np.any(diff != 0):
        p = 1.0
    else:
        p = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
    return {"metric": metric, "a": a, "b": b, "n_basins": len(pair),
            "median_a": float(np.median(pair[a])) if len(pair) else np.nan,
            "median_b": float(np.median(pair[b])) if len(pair) else np.nan,
            "median_difference": float(np.median(diff)) if len(pair) else np.nan,
            "share_a_better": float(np.mean(diff > 0)) if len(pair) else np.nan, "p_value": p}


def plot(summary, per_basin, attrs, resolution: str, n_basins: int, path_png: Path, plt):
    unit = UNIT[resolution]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # (a) median NSE against length
    for family in ["fssts", "parallel", "ablated"]:
        rows = summary[summary["family"] == family].sort_values("length_days")
        if rows.empty:
            continue
        color, ls, marker = STYLE[family]
        yerr = np.vstack([rows["median_NSE"] - rows["seed_median_NSE_min"],
                          rows["seed_median_NSE_max"] - rows["median_NSE"]]).clip(min=0)
        ax_a.errorbar(rows["length"].astype(float), rows["median_NSE"], yerr=yerr, color=color, ls=ls, marker=marker, ms=4,
                      lw=1.2, capsize=2, label=NAMES[family])
    mts = summary[summary["family"] == "mts"]
    if not mts.empty:
        ax_a.axhline(float(mts["median_NSE"].iloc[0]), color=STYLE["mts"][0], ls=STYLE["mts"][1], lw=1,
                     label=NAMES["mts"])
    ax_a.set_xscale("log")
    ticks = sorted(set(summary.loc[summary["family"] != "mts", "length"].dropna().astype(int)))
    ax_a.set_xticks(ticks)
    ax_a.set_xticklabels([str(t) for t in ticks], rotation=45)
    ax_a.minorticks_off()
    ax_a.set_xlabel(f"Input window or segment length ({'days' if resolution == 'daily' else 'hours'})")
    ax_a.set_ylabel("Median NSE, held-out basins")
    ax_a.set_title(f"(a) Accuracy against length ({resolution}, n = {n_basins} basins)", loc="left")

    # (b) median NSE against training time
    for family in ["fssts", "parallel", "ablated", "mts"]:
        rows = summary[(summary["family"] == family) & summary["median_train_hours"].notna()].sort_values(
            "length_days").copy()
        rows["minutes"] = 60 * rows["median_train_hours"]
        if rows.empty:
            continue
        color, ls, marker = STYLE[family]
        ax_b.plot(rows["minutes"], rows["median_NSE"], color=color, ls=ls if family != "mts" else "none",
                  marker=marker, ms=4, lw=1.0)
        for _, r in rows.iterrows():
            if family != "mts":
                ax_b.annotate(f"{int(r['length'])} {unit}", (r["minutes"], r["median_NSE"]),
                              textcoords="offset points", xytext=(3, 3), fontsize=6, color=color)
    ax_b.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.set_xlabel("Median training time per run (min)")
    ax_b.set_ylabel("Median NSE, held-out basins")
    ax_b.set_title("(b) Accuracy against training cost", loc="left")

    # (c), (d) effect of carrying the state per basin at the shortest segment
    par = summary[summary["family"] == "parallel"]
    shortest = int(par["length"].min()) if not par.empty else None
    other = None
    if shortest is not None:
        if ((summary["family"] == "ablated") & (summary["length"] == shortest)).any():
            other = ("ablated", shortest, f"ablated {shortest} {unit}")
        else:
            fs = summary[summary["family"] == "fssts"]
            if not fs.empty:
                ref = int(fs.loc[fs["is_default"], "length"].iloc[0]) if fs["is_default"].any() \
                    else int(fs["length"].max())
                other = ("fssts", ref, f"FSSTS {ref} {unit}")
    for ax, attr, name, letter in [(ax_c, "frac_snow", "Fraction of precipitation as snow (frac_snow)", "c"),
                                   (ax_d, "baseflow_index", "Baseflow index", "d")]:
        if other is None or attr not in attrs.columns:
            ax.set_visible(False)
            continue
        a = per_basin[(per_basin["family"] == "parallel") & (per_basin["length"] == shortest)].set_index("basin")
        b = per_basin[(per_basin["family"] == other[0]) & (per_basin["length"] == other[1])].set_index("basin")
        d = (a["NSE"] - b["NSE"]).dropna()
        x = attrs.reindex(d.index)[attr]
        ok = x.notna() & d.notna()
        x, d = x[ok], d[ok]
        lo, hi = np.percentile(d, [2, 98]) if len(d) > 4 else (d.min(), d.max())
        pad = 0.1 * (hi - lo if hi > lo else 1.0)
        lo, hi = min(lo, 0) - pad, max(hi, 0) + pad
        outside = int(((d < lo) | (d > hi)).sum())
        ax.scatter(x, d.clip(lo, hi), s=8, color=STYLE["parallel"][0], alpha=0.7, lw=0)
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(name)
        ax.set_ylabel(f"NSE parallel {shortest} {unit} minus {other[2]}")
        text = f"n = {len(d)}"
        if len(d) > 2:
            from scipy.stats import spearmanr
            rho, p = spearmanr(x, d)
            text += f", Spearman rho = {rho:.2f} (p = {p:.2g})"
        if outside:
            text += f"; {outside} beyond the axis, drawn at its edge"
        ax.text(0.02, 0.02, text, transform=ax.transAxes, va="bottom", fontsize=6)
        ax.set_title(f"({letter}) Effect of carrying the state, per basin", loc="left")

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path_png, bbox_inches="tight")
    fig.savefig(path_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def step_results(args, rx, mr, base, sweep):
    import pandas as pd
    old = args.old_out_dir.expanduser().resolve()
    root = args.out_dir.expanduser().resolve()
    res, freq, unit = args.resolution, FREQ[args.resolution], UNIT[args.resolution]
    check_old(old)
    n = len(rx.read_basin_file(old / "basin_lists" / "train_basins.txt"))
    data_dir = args.data_dir.expanduser().resolve() if args.data_dir else read_data_dir(old)

    # the trained lengths, read back from their folders
    points = []
    for info_file in sorted((root / res).glob("*_*/sweep_point.json")):
        info = json.loads(info_file.read_text())
        if info.get("old_out_dir") != str(old):
            sys.exit(f"{info_file} belongs to another earlier folder ({info.get('old_out_dir')}).")
        s = point_setup(base, res, info["family"], info["length"], info["epochs"])
        points.append((info["family"], info["length"], s, info_file.parent))
    if not points:
        sys.exit(f"No trained lengths in {root / res}: run the 'run' step first.")

    start, end, trimmed, notes = common_window(base, res, [(f, l, s) for f, l, s, _ in points if f != "fssts"], mr)
    original_window = mr.test_window
    mr.test_window = lambda s, f: (start, end) if f == freq else original_window(s, f)

    # every model of the comparison: (family, length, model, setup, folder, is_default)
    entries = [("fssts", default_fssts_length(base, res), f"fssts_{res}", base, old, True),
               ("mts", None, "mts", base, old, False)]
    entries += [(f, l, base_model(f, res), s, d, False) for f, l, s, d in sorted(points, key=lambda p: (p[0], p[1]))]

    per_basin, per_seed, rows, skipped, obs_ref, check = [], [], [], [], {}, {}
    for family, length, model, s, folder, is_default in entries:
        with Configured(rx, family, n):
            runs, missing = {}, []
            for seed in (args.seeds or rx.SEEDS):
                run_dir, reason = rx.find_complete_run(folder / "runs", "ungauged", model, seed, folder, s)
                if run_dir is None:
                    missing.append(f"seed {seed}: {reason}")
                else:
                    runs[seed] = run_dir
            trained = {seed: rx.find_training_run(folder / "runs", model, seed, folder, s) for seed in runs}
        name = f"{family} {length} {unit}" if length else family
        if not runs or (missing and not args.allow_missing_seeds):
            skipped.append(f"{name}: " + "; ".join(missing))
            continue
        ens, seeds, _ = mr.process_model("ungauged", model, freq, runs, s, obs_ref, check)
        if ens.empty:
            skipped.append(f"{name}: no results in the test window")
            continue
        for df in (ens, seeds):
            df["family"], df["length"], df["key"] = family, length, point_key(family, length)
        per_basin.append(ens)
        per_seed.append(seeds)
        hours = [mr.seconds_per_epoch_and_hours(t)[1] for t in trained.values() if t is not None]
        with Configured(rx, family, n):
            per_epoch = rx.cost(model, n, s)[0]
        rows.append({"key": point_key(family, length), "family": family, "length": length,
                     "unit": unit if length else "",
                     "length_days": (length / STEPS_PER_DAY[res]) if length else np.nan, "is_default": is_default,
                     "n_seeds": len(runs), "epochs": s["epochs"], "updates_per_epoch": per_epoch,
                     "updates_per_run": per_epoch * s["epochs"],
                     "median_train_hours": float(np.nanmedian(hours)) if hours else np.nan})
    if not rows or not any(r["family"] == "parallel" for r in rows):
        sys.exit("No complete parallel runs to compare:\n  " + "\n  ".join(skipped))

    per_basin = pd.concat(per_basin, ignore_index=True)
    per_seed = pd.concat(per_seed, ignore_index=True)
    keys = per_basin["key"].unique()
    common = set.intersection(*[set(per_basin.loc[per_basin["key"] == k, "basin"]) for k in keys])
    per_basin = per_basin[per_basin["basin"].isin(common)]
    per_seed = per_seed[per_seed["basin"].isin(common)]

    summary = pd.DataFrame(rows)
    med = per_basin.groupby("key")[["NSE", "KGE", "FHV", "FLV", "Peak-Timing"]].median()
    seed_med = per_seed.groupby(["key", "seed"])["NSE"].median().groupby(level=0)
    summary = summary.join(med.add_prefix("median_"), on="key")
    summary["seed_median_NSE_min"] = summary["key"].map(seed_med.min())
    summary["seed_median_NSE_max"] = summary["key"].map(seed_med.max())
    order = {"fssts": 0, "mts": 1, "parallel": 2, "ablated": 3}
    summary = summary.sort_values(by=["family", "length_days"], key=lambda c: c.map(order) if c.name == "family"
                                  else c).reset_index(drop=True)

    # paired tests on the per-basin NSE
    wide = per_basin.pivot(index="basin", columns="key", values="NSE")
    tests = []
    par_keys = summary.loc[summary["family"] == "parallel", "key"].tolist()
    block = [dict(paired(wide, k, k.replace("parallel_", "ablated_")), comparison="parallel vs ablated, same length")
             for k in par_keys if k.replace("parallel_", "ablated_") in wide]
    default_key = point_key("fssts", default_fssts_length(base, res))
    block2 = [dict(paired(wide, k, default_key), comparison=f"parallel vs FSSTS {default_fssts_length(base, res)} "
                                                             f"{unit}") for k in par_keys if default_key in wide]
    for b in (block, block2):
        if b:
            for t, a in zip(b, holm([t["p_value"] if np.isfinite(t["p_value"]) else 1.0 for t in b])):
                t["p_holm"] = float(a)
        tests += b
    tests = pd.DataFrame(tests)

    attrs = attributes(data_dir) if data_dir else pd.DataFrame()
    out = root / f"results_{res}"
    out.mkdir(parents=True, exist_ok=True)
    keep = ["family", "length", "basin", "n_seeds", "n_steps", "NSE", "KGE", "Pearson-r", "Alpha-NSE", "Beta-KGE",
            "FHV", "FLV", "Peak-Timing"]
    per_basin[[c for c in keep if c in per_basin.columns]].to_csv(out / "sweep_per_basin.csv", index=False)
    summary.drop(columns="key").to_csv(out / "sweep_summary.csv", index=False)
    tests.to_csv(out / "sweep_tests.csv", index=False)
    fig_path = out / f"fig_length_sweep_{res}.png"
    plot(summary, per_basin, attrs, res, len(common), fig_path, mr._pyplot())

    # SWEEP.md
    lines = [f"# Length sweep, {res}, ungauged test", "",
             f"Held-out basins scored: {len(common)} (common to every model). Training basins: {n}, all of them in "
             f"every batch of the persistent models. Predictions of the seeds averaged step by step.",
             f"Test window: {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}"
             + (f" (the last {trimmed} time steps of the test period are left out for EVERY model, because "
                f"{'; '.join(notes)})." if trimmed else " (the whole test period)."), "",
             "| Model | Length | Seeds | Epochs | Updates per run | Median NSE | Seed range of median NSE | Median KGE "
             "| Median FHV | Median FLV | Training min per run |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        length = f"{int(r['length'])} {unit}" if pd.notna(r["length"]) else "365 d + 336 h"
        name = {"fssts": "FSSTS-LSTM", "mts": "MTS-LSTM", "parallel": "Parallel persistent",
                "ablated": "Parallel, state reset (ablation)"}[r["family"]] + (" (earlier run)" if r["is_default"]
                                                                                 or r["family"] == "mts" else "")
        lines.append(f"| {name} | {length} | {r['n_seeds']} | {r['epochs']} | {r['updates_per_run']} | "
                     f"{r['median_NSE']:.3f} | {r['seed_median_NSE_min']:.3f} to {r['seed_median_NSE_max']:.3f} | "
                     f"{r['median_KGE']:.3f} | {r['median_FHV']:.1f} | {r['median_FLV']:.1f} | "
                     f"{60 * r['median_train_hours']:.1f} |")
    lines += ["", "Paired two-sided Wilcoxon signed-rank tests on the per-basin NSE (Holm-corrected within each "
              "comparison):", "", "| Comparison | A | B | Basins | Median A | Median B | Median A - B | Share A better "
              "| p | p (Holm) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, t in tests.iterrows():
        lines.append(f"| {t['comparison']} | {t['a']} | {t['b']} | {t['n_basins']} | {t['median_a']:.3f} | "
                     f"{t['median_b']:.3f} | {t['median_difference']:.3f} | {t['share_a_better']:.2f} | "
                     f"{t['p_value']:.3g} | {t['p_holm']:.3g} |")
    if check:
        lines += ["", f"Check: largest difference between the observations read by different models "
                      f"{check.get('max_abs_obs_difference', 0):.2e} mm/h; time steps observed in one model's results "
                      f"but missing in another's: {check.get('obs_missing_in_a_model', 0)}."]
    if skipped:
        lines += ["", "Not included (incomplete):", ""] + [f"- {x}" for x in skipped]
    lines += ["", f"Figure: {fig_path.name}"]
    (out / "SWEEP.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nResults: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["run", "results"])
    p.add_argument("--resolution", choices=["daily", "hourly"], required=True)
    p.add_argument("--old-out-dir", type=Path, required=True,
                   help="earlier HESS-note output folder: basin lists, FSSTS-LSTM and MTS-LSTM runs")
    p.add_argument("--out-dir", type=Path, required=True, help="NEW folder for the sweep (both resolutions)")
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES, help="default: all three")
    p.add_argument("--lengths", type=int, nargs="+", default=None,
                   help="lengths for the chosen families (default: the sweep's lengths, see the top of this file)")
    p.add_argument("--min-updates", type=int, default=0,
                   help="raise the epochs of a persistent length until each run has at least this many updates "
                        "(default 0: 30 epochs for every length)")
    p.add_argument("--data-dir", type=Path, default=None, help="default: the data_dir of the earlier runs")
    p.add_argument("--gpus", type=int, nargs="+", default=[0], help="GPU ids; -1 = CPU (default 0)")
    p.add_argument("--runs-per-gpu", type=int, default=1)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: 111 222 333")
    p.add_argument("--check-only", action="store_true", help="run step: write and check the configs, train nothing")
    p.add_argument("--allow-missing-seeds", action="store_true", help="results step: use lengths with missing seeds")
    p.add_argument("--smoke-test", action="store_true", help="tiny settings of the repository's 4-basin test data")
    args = p.parse_args()
    if args.lengths and min(args.lengths) < 1:
        sys.exit("--lengths must be at least 1.")
    rx, mr = load_scripts()
    base = copy.deepcopy(rx.SMOKE if args.smoke_test else rx.SETUP)
    sweep = SMOKE_SWEEP if args.smoke_test else SWEEP
    if args.step == "run":
        step_run(args, rx, base, sweep)
    else:
        step_results(args, rx, mr, base, sweep)


if __name__ == "__main__":
    main()

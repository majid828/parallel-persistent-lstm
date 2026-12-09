#!/usr/bin/env python
"""Parallel persistent-state LSTM with ALL training basins in every batch and short segments (default 12 time steps),
compared with the FSSTS-LSTM and MTS-LSTM runs that already exist in an earlier HESS-note output folder.

Nothing in the repository is changed. This file imports the repository's two HESS-note scripts
(test/test_configs/hess_note_run_experiments.py and hess_note_make_results.py), changes three of their settings in
memory, and works in a NEW output folder:
  * segment length of the parallel model (default 12 days at daily, 12 hours at hourly resolution);
  * basins per batch = number of training basins (every batch holds one segment of every basin);
  * evaluation warm-up rounded up to a whole number of segments (daily 365 -> 372 days; hourly 8760 h unchanged).
The basin lists are copied from the earlier folder, so training and held-out basins are identical, and the earlier
FSSTS-LSTM and MTS-LSTM run folders are linked into the new folder (not copied, not changed), so the results step
compares the new parallel runs with exactly those runs. Only the parallel model is trained.

Run from the repository folder (the folder of the earlier runs' code), in tmux or screen on a remote machine:
  PYTHONPATH=$PWD python test/test_configs/hess_note_seg12_all_basins.py run --old-out-dir ~/hess_daily_ungauged \
      --out-dir ~/hess_daily_ungauged_seg12 --resolution daily --gpus 0 --check-only      # check, train nothing
  ... (the same without --check-only)                                                   # train and test
  PYTHONPATH=$PWD python test/test_configs/hess_note_seg12_all_basins.py results \
      --out-dir ~/hess_daily_ungauged_seg12 --resolution daily                          # afterwards
Use these results commands, not the "Next:" line of hess_note_run_experiments.py: that one uses the default settings
and does not recognise these runs. Running the same run command again continues where it stopped.

With all basins in one batch, the updates per epoch equal the number of segments per basin, and each update runs only
`segment` LSTM steps; `segment` is also the gradient depth (README, parallel strategy).

Test period: the persistent model predicts on a fixed grid of whole segments that starts at the evaluation warm-up.
If the test period is not a whole number of segments (daily: 730 days = 60 x 12 + 10), its last time steps get no
prediction. The results step then scores EVERY model, old and new, on the same shorter test window and says so.
"""
import argparse
import math
import shutil
import sys
from pathlib import Path

KEEP_MODELS = {"fssts_daily", "fssts_hourly", "mts"}   # earlier runs that are linked, not retrained


def load_scripts():
    configs = Path(__file__).resolve().parent
    sys.path.insert(0, str(configs))
    import hess_note_run_experiments as rx
    import hess_note_make_results as mr
    return rx, mr


def patch(rx, setup: dict, resolution: str, segment: int, n_basins: int) -> dict:
    """Change the parallel model's settings in memory; return what was set."""
    wkey, ukey = f"window_{resolution}", f"warmup_{resolution}"
    old_window, old_warmup = setup[wkey], setup[ukey]
    setup[wkey] = segment
    setup[ukey] = math.ceil(old_warmup / segment) * segment
    rx.PERSISTENT_BATCH = n_basins          # batch_size and parallel_persistent_n_basins of the persistent models
    return {"segment": (old_window, segment), "warmup": (old_warmup, setup[ukey]), "basins_per_batch": n_basins}


def model_of(run_name: str) -> str:
    parts = run_name.split("__")
    return parts[1] if len(parts) >= 3 else ""


def read_data_dir(old: Path):
    for cfg in sorted((old / "configs").glob("*.yml")):
        for line in cfg.read_text().splitlines():
            if line.startswith("data_dir:"):
                return Path(line.split(":", 1)[1].strip().strip("'\""))
    return None


def step_run(args, rx, setup):
    old = args.old_out_dir.expanduser().resolve()
    new = args.out_dir.expanduser().resolve()
    if new == old:
        sys.exit("--out-dir must be a NEW folder, not the earlier one (its parallel runs would be mixed up).")
    for f in ("train_basins.txt", "ungauged_basins.txt"):
        if not (old / "basin_lists" / f).is_file():
            sys.exit(f"{old / 'basin_lists' / f} is missing: is {old} the earlier output folder?")
    if not (old / "runs").is_dir():
        sys.exit(f"{old / 'runs'} is missing: is {old} the earlier output folder?")
    new.mkdir(parents=True, exist_ok=True)

    lists = new / "basin_lists"
    if lists.is_dir():
        for f in ("train_basins.txt", "ungauged_basins.txt"):
            if (lists / f).read_text() != (old / "basin_lists" / f).read_text():
                sys.exit(f"{lists / f} differs from the earlier folder's list. Use another --out-dir.")
    else:
        shutil.copytree(old / "basin_lists", lists)

    runs = new / "runs"
    runs.mkdir(exist_ok=True)
    linked, kept = 0, sorted({model_of(d.name) for d in (old / "runs").iterdir() if model_of(d.name) in KEEP_MODELS})
    for d in sorted((old / "runs").iterdir()):
        if d.is_dir() and d.name.startswith(("gauged__", "ungauged__")) and model_of(d.name) in KEEP_MODELS:
            target = runs / d.name
            if not target.exists() and not target.is_symlink():
                target.symlink_to(d, target_is_directory=True)
                linked += 1

    data_dir = args.data_dir.expanduser().resolve() if args.data_dir else read_data_dir(old)
    if data_dir is None:
        sys.exit(f"No data_dir found in {old / 'configs'}; give --data-dir.")

    n = len(rx.read_basin_file(lists / "train_basins.txt"))
    changed = patch(rx, setup, args.resolution, args.segment_length, n)
    unit = "days" if args.resolution == "daily" else "hours"
    print("=" * 100)
    print(f"Parallel persistent LSTM, {args.resolution}: segment {changed['segment'][0]} -> {changed['segment'][1]} "
          f"{unit}, evaluation warm-up {changed['warmup'][0]} -> {changed['warmup'][1]} {unit}, "
          f"basins per batch {n} (all training basins)")
    print(f"Basin lists copied from {old}; earlier runs linked: {linked} new links "
          f"(models: {', '.join(kept) if kept else 'none found'})")
    print("=" * 100)

    argv = ["--data-dir", str(data_dir), "--out-dir", str(new), "--models", f"parallel_{args.resolution}",
            "--gpus", *map(str, args.gpus), "--runs-per-gpu", str(args.runs_per_gpu)]
    if args.seeds:
        argv += ["--seeds", *map(str, args.seeds)]
    if not args.with_gauged_test:
        argv.append("--skip-gauged-test")
    if args.check_only:
        argv.append("--check-only")
    if args.smoke_test:
        argv.append("--smoke-test")
    rx.main(argv)
    print(f"\nNext (results): PYTHONPATH=$PWD python {Path(__file__).resolve()} results --out-dir {new} "
          f"--resolution {args.resolution}" + (f" --segment-length {args.segment_length}"
                                               if args.segment_length != 12 else "")
          + (" --smoke-test" if args.smoke_test else ""))


def step_results(args, rx, mr, setup):
    import pandas as pd
    new = args.out_dir.expanduser().resolve()
    lists = new / "basin_lists" / "train_basins.txt"
    if not lists.is_file():
        sys.exit(f"{lists} is missing: run the 'run' step for {new} first.")
    n = len(rx.read_basin_file(lists))
    changed = patch(rx, setup, args.resolution, args.segment_length, n)

    freq = "1D" if args.resolution == "daily" else "1h"
    original = mr.test_window
    note = {}

    def same_days_window(s, f):
        start, end = original(s, f)
        if f != freq:
            return start, end
        step = pd.Timedelta(f)
        n_test = int((end - start) / step) + 1
        warm, seg = s[f"warmup_{args.resolution}"], s[f"window_{args.resolution}"]
        covered = ((warm + n_test) // seg) * seg - warm
        if covered >= n_test:
            return start, end
        new_end = start + (covered - 1) * step
        note["trimmed"] = (end, new_end, n_test - covered)
        return start, new_end

    mr.test_window = same_days_window
    names = [d.name for d in (new / "runs").iterdir()] if (new / "runs").is_dir() else []
    present = {model_of(x) for x in names if x.startswith("ungauged__")}
    models = [m for m in rx.MODEL_ORDER if m in present]
    if f"parallel_{args.resolution}" not in models:
        sys.exit(f"No ungauged parallel_{args.resolution} runs in {new / 'runs'}: run the 'run' step first.")
    print(f"Results for {', '.join(models)}; parallel: segment {changed['segment'][1]}, "
          f"basins per batch {n}, warm-up {changed['warmup'][1]}")
    argv = ["--out-dir", str(new), "--experiments", "ungauged", "--models", *models]
    if args.allow_missing_seeds:
        argv.append("--allow-missing-seeds")
    if args.smoke_test:
        argv.append("--smoke-test")
    mr.main(argv)
    if "trimmed" in note:
        end, new_end, k = note["trimmed"]
        print(f"\nNOTE: the test period is not a whole number of {changed['segment'][1]}-step segments: its last {k} "
              f"time steps ({new_end + pd.Timedelta(freq):%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}) have no parallel "
              f"prediction, so EVERY model was scored on the same window ending {new_end:%Y-%m-%d %H:%M}. Earlier "
              f"results of the same models (full test period) can differ slightly for that reason.")
    print(f"\nResults: {new / 'results'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["run", "results"])
    p.add_argument("--out-dir", type=Path, required=True, help="NEW output folder for these runs")
    p.add_argument("--old-out-dir", type=Path, help="earlier output folder (run step): basin lists and FSSTS/MTS runs")
    p.add_argument("--resolution", choices=["daily", "hourly"], required=True)
    p.add_argument("--segment-length", type=int, default=12, help="time steps per segment (default 12)")
    p.add_argument("--data-dir", type=Path, default=None, help="default: the data_dir of the earlier runs")
    p.add_argument("--gpus", type=int, nargs="+", default=[0], help="GPU ids; -1 = CPU (default 0)")
    p.add_argument("--runs-per-gpu", type=int, default=1)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: 111 222 333")
    p.add_argument("--with-gauged-test", action="store_true", help="also score on the training basins")
    p.add_argument("--check-only", action="store_true", help="write and check the configs, train nothing")
    p.add_argument("--allow-missing-seeds", action="store_true", help="results step: tolerate missing seeds")
    p.add_argument("--smoke-test", action="store_true", help="tiny settings of the repository's test data")
    args = p.parse_args()
    if args.segment_length < 1:
        sys.exit("--segment-length must be at least 1.")
    rx, mr = load_scripts()
    setup = rx.SMOKE if args.smoke_test else rx.SETUP
    if args.step == "run":
        if args.old_out_dir is None:
            sys.exit("The run step needs --old-out-dir (the earlier output folder).")
        step_run(args, rx, setup)
    else:
        step_results(args, rx, mr, setup)


if __name__ == "__main__":
    main()

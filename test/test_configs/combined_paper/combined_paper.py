#!/usr/bin/env python
"""
Every experiment of the combined paper on persistent-state LSTM training (homogeneous and parallel strategy), driven by
ONE configuration file, combined_paper.yml (same folder).

    plan      list every training run, evaluation and special job of the selected tests, with a rough cost
    run       train and evaluate on one or more GPUs (continues where it stopped; finished work is kept)
    results   tables, statistics and figures of everything that is finished (results/ in the output folder)
    figures   redraw the figures only, from results/figure_data.pkl (written by 'results'; needs no data or runs)

    cd <repository> && export PYTHONPATH=$PWD
    python test/test_configs/combined_paper/combined_paper.py plan --out-dir ~/combined_paper
    python test/test_configs/combined_paper/combined_paper.py run --out-dir ~/combined_paper --gpus 0 1 --check-only
    python test/test_configs/combined_paper/combined_paper.py run --out-dir ~/combined_paper --gpus 0 1
    python test/test_configs/combined_paper/combined_paper.py results --out-dir ~/combined_paper
    python test/test_configs/combined_paper/combined_paper.py figures --out-dir ~/combined_paper

Selecting: --priority 1 (tests of priority 1 only), --tests main state_age, --resolutions daily.
Smoke test (checks the code on the repository's 4-basin test data on the CPU in a few minutes; numbers mean nothing):
    python test/test_configs/combined_paper/combined_paper.py run --out-dir /tmp/cp_smoke --smoke-test --gpus -1
    python test/test_configs/combined_paper/combined_paper.py results --out-dir /tmp/cp_smoke --smoke-test

Output folder:
    basin_lists/            training and held-out (ungauged) basins, drawn once and reused
    configs/                the NeuralHydrology config of every training run
    runs/<model>__seed<s>_<stamp>/          training run + gauged test (training basins, test period),
                                            updates.csv / epochs.csv (time, loss, gradient norm, GPU memory),
                                            state_diagnostics.csv (models with +diag)
    evals/<tag>/<model>__seed<s>/           further evaluations of a trained run: ungauged (held-out basins),
                                            context<K>, warmup<W>, continuous<W>, impulse, trainperiod
    cost/, synthetic/, missing_forcing/     special jobs
    logs/                   console output of every job
    results/                RESULTS.md, tables/, figures/ (with CAPTIONS.md), figure_data.pkl (made by 'results')

Running the same command again continues: complete work is kept, trained runs are evaluated, runs whose settings in the
config file changed are trained again in a new folder. Use tmux or screen on a remote machine.
"""
import argparse
import datetime as dt
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cp_setup as S  # noqa: E402

COMPARE_IGNORE = {"run_dir", "device", "data_dir", "train_basin_file", "validation_basin_file", "test_basin_file",
                  "num_workers", "experiment_name", "train_dir", "img_log_dir", "number_of_basins"}
STAMP = re.compile(r"_\d{4}_\d{6}$")


def now() -> str:
    return f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"


# ======================================================================================================================
# Run folders
# ======================================================================================================================
def experiment_name(spec: S.Spec, seed: int) -> str:
    return f"{spec.safe}__seed{seed}"


def run_dirs_of(runs_dir: Path, name: str):
    pattern = re.compile(rf"^{re.escape(name)}_\d{{4}}_\d{{6}}$")
    found = [p for p in runs_dir.glob(f"{name}_*") if p.is_dir() and pattern.match(p.name)]
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def expected_config(spec: S.Spec, seed: int, cfg: dict, out_dir: Path, n_train: int, diag=None) -> dict:
    train_file, _ = S.basin_files(out_dir)
    nh = S.nh_config(spec, seed, cfg, n_train, diag)
    nh.update({"experiment_name": experiment_name(spec, seed), "run_dir": str(out_dir / "runs"),
               "data_dir": str(Path(cfg["data"]["data_dir"]).expanduser()),
               "train_basin_file": str(train_file), "validation_basin_file": str(train_file),
               "test_basin_file": str(train_file)})
    return nh


def training_state(run_dir: Path, spec: S.Spec, seed: int, cfg: dict, out_dir: Path, n_train: int, diag=None):
    """('complete' | 'trained' | 'incomplete', why) of one training run folder (complete = trained + gauged test)."""
    from neuralhydrology.utils.config import Config
    if not (run_dir / "config.yml").is_file():
        return "incomplete", "no config.yml"
    expected = Config(expected_config(spec, seed, cfg, out_dir, n_train, diag)).as_dict()
    actual = Config(run_dir / "config.yml").as_dict()
    differing = [k for k in expected if k not in COMPARE_IGNORE and actual.get(k) != expected[k]]
    if differing:
        return "incomplete", f"different settings: {', '.join(differing)}"
    train_file, _ = S.basin_files(out_dir)
    run_train = actual.get("train_basin_file")
    if run_train is None or not Path(run_train).is_file() or \
            set(S.read_basins(run_train)) != set(S.read_basins(train_file)):
        return "incomplete", "trained on other basins"
    epochs = expected["epochs"]
    if not (run_dir / f"model_epoch{epochs:03d}.pt").is_file():
        return "incomplete", f"not trained to epoch {epochs}"
    if not (run_dir / "test" / f"model_epoch{epochs:03d}" / "test_results.p").is_file():
        return "trained", "gauged test missing"
    return "complete", ""


def find_training(out_dir: Path, spec: S.Spec, seed: int, cfg: dict, n_train: int, diag=None, need="complete"):
    """Newest run folder of a model and seed in state `need` ('complete', or 'trained' = trained, test or not)."""
    ok = ("complete",) if need == "complete" else ("complete", "trained")
    reason = "never started"
    for run_dir in run_dirs_of(out_dir / "runs", experiment_name(spec, seed)):
        state, why = training_state(run_dir, spec, seed, cfg, out_dir, n_train, diag)
        if state in ok:
            return run_dir, state
        if reason == "never started":
            reason = f"{run_dir.name}: {why}"
    return None, reason


def eval_dir(out_dir: Path, tag: str, spec: S.Spec, seed: int) -> Path:
    return out_dir / "evals" / tag / experiment_name(spec, seed)


def eval_period(details: dict) -> str:
    return {"trainperiod": "train", "validation": "validation"}.get(details["kind"], "test")


def eval_result_file(d: Path, details: dict) -> Path:
    period = eval_period(details)
    meta = d / "eval.json"
    if not meta.is_file():
        return d / "missing"
    epochs = json.loads(meta.read_text())["epochs"]
    return d / period / f"model_epoch{epochs:03d}" / f"{period}_results.p"


def eval_complete(d: Path, details: dict, trained: Path) -> bool:
    meta = d / "eval.json"
    if not meta.is_file():
        return False
    info = json.loads(meta.read_text())
    same = info.get("trained_run") == str(trained) and info.get("details") == json.loads(json.dumps(
        {k: v for k, v in details.items() if k not in ("spec", "tests")}, default=str))
    return same and eval_result_file(d, details).is_file()


# ======================================================================================================================
# Writing configs and checking
# ======================================================================================================================
def write_training_configs(plan: S.Plan, cfg: dict, out_dir: Path, n_train: int) -> dict:
    from ruamel.yaml import YAML
    yaml = YAML()
    yaml.width = 4096
    paths = {}
    for (model_id, seed), entry in plan.trainings.items():
        path = out_dir / "configs" / f"{experiment_name(entry['spec'], seed)}.yml"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fp:
            yaml.dump(expected_config(entry["spec"], seed, cfg, out_dir, n_train, entry["diag"]), fp)
        paths[(model_id, seed)] = path
    return paths


def check_configs(paths: dict) -> list:
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.persistentutils import validate_persistent_config
    problems = []
    for path in paths.values():
        try:
            c = Config(path)
            validate_persistent_config(c)
            c.as_dict()
        except Exception as err:  # noqa: BLE001 - report every config
            problems.append(f"{path.name}: {type(err).__name__}: {err}")
    return problems


def code_info() -> dict:
    import neuralhydrology
    pkg = Path(neuralhydrology.__file__).resolve().parent
    info = {"package": str(pkg), "commit": None, "changed": []}
    try:
        info["commit"] = subprocess.check_output(["git", "-C", str(pkg.parent), "rev-parse", "HEAD"], text=True,
                                                 stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "-C", str(pkg.parent), "status", "--porcelain", "--",
                                          "neuralhydrology"], text=True, stderr=subprocess.DEVNULL)
        info["changed"] = [line[3:] for line in status.splitlines() if line.strip()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return info


def write_environment(out_dir: Path):
    lines = [f"date: {now()}", f"host: {platform.node()}", f"python: {sys.version.split()[0]}"]
    code = code_info()
    lines += [f"neuralhydrology: {code['package']}", f"commit: {code['commit']}",
              f"changed code files: {code['changed'] or 'none'}"]
    for name in ["torch", "numpy", "pandas", "xarray", "scipy", "matplotlib"]:
        try:
            lines.append(f"{name}: {__import__(name).__version__}")
        except ImportError:
            lines.append(f"{name}: not installed")
    try:
        import torch
        lines += [f"gpu {i}: {torch.cuda.get_device_name(i)}" for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001 - information only
        pass
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "environment.txt").write_text("\n".join(lines) + "\n")


# ======================================================================================================================
# Jobs
# ======================================================================================================================
def build_jobs(plan: S.Plan, cfg: dict, out_dir: Path, n_train: int, config_paths: dict):
    """Every job that still has work to do, each a dict with kind, name, gpu (needs a GPU) and what it needs."""
    jobs = []
    for (model_id, seed), entry in plan.trainings.items():
        spec = entry["spec"]
        run_dir, state = find_training(out_dir, spec, seed, cfg, n_train, entry["diag"], need="trained")
        if run_dir is not None and state == "complete":
            continue
        tasks = ["test"] if run_dir is not None else ["train", "test"]
        jobs.append({"kind": "train", "name": f"train__{experiment_name(spec, seed)}", "gpu": True,
                     "spec": spec, "seed": seed, "diag": entry["diag"], "config": str(config_paths[(model_id, seed)]),
                     "tasks": tasks, "run_dir": str(run_dir) if run_dir else None,
                     "cost": S.run_cost_minutes(spec, cfg, n_train) if "train" in tasks else 1.0})
    for (tag, model_id, seed), details in plan.evals.items():
        spec = details["spec"]
        diag = plan.trainings.get((model_id, seed), {}).get("diag")
        trained, _ = find_training(out_dir, spec, seed, cfg, n_train, diag, need="trained")
        d = eval_dir(out_dir, tag, spec, seed)
        if trained is not None and eval_complete(d, details, trained):
            continue
        jobs.append({"kind": "eval", "name": f"eval__{tag}__{experiment_name(spec, seed)}", "gpu": True,
                     "spec": spec, "seed": seed, "diag": diag, "tag": tag,
                     "details": {k: v for k, v in details.items() if k not in ("spec", "tests")},
                     "after": f"train__{experiment_name(spec, seed)}", "cost": 2.0})
    import cp_special
    for job in plan.special:
        if not cp_special.special_done(job, cfg, out_dir):
            extra = {}
            if job["kind"] == "swe_probe":           # a probe of a trained model waits for its training run
                extra["after"] = f"train__{experiment_name(job['spec'], job['seed'])}"
            jobs.append(dict(job, cost=5.0, **extra))
    return jobs


def job_ready(job: dict, cfg: dict, out_dir: Path, n_train: int, unfinished: set) -> bool:
    after = job.get("after")
    if after and after in unfinished:
        return False
    if job["kind"] == "eval" and not job.get("_trained"):
        trained, _ = find_training(out_dir, job["spec"], job["seed"], cfg, n_train, job.get("diag"), need="trained")
        job["_trained"] = trained is not None
        return job["_trained"]
    return True


def run_jobs(jobs, gpus, runs_per_gpu, cpu_slots, out_dir: Path, cfg_args: list, cfg: dict, n_train: int,
             smoke: bool):
    """Runs the jobs, most expensive first; an evaluation starts once its training run is trained."""
    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    jobdir = out_dir / "jobs"
    jobdir.mkdir(parents=True, exist_ok=True)
    queue = sorted(jobs, key=lambda j: -j.get("cost", 1.0))
    gpu_free = [g for g in gpus for _ in range(runs_per_gpu)]
    cpu_free = list(range(cpu_slots))
    running, failed, done = {}, [], 0
    total = len(queue)
    names_pending = {j["name"] for j in queue}
    try:
        while queue or running:
            started = True
            while started:
                started = False
                for job in list(queue):
                    if not job_ready(job, cfg, out_dir, n_train, names_pending - {job["name"]}):
                        continue
                    pool = gpu_free if job["gpu"] else (cpu_free or gpu_free)
                    if not pool:
                        continue
                    slot = pool.pop(0)
                    device = slot if (job["gpu"] or pool is gpu_free) else -1
                    queue.remove(job)
                    path = jobdir / f"{job['name']}.json"
                    S.dump_json(path, {k: v for k, v in job.items()})
                    log = (logs / f"{job['name']}.log").open("a")
                    cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", str(path), str(device)] + cfg_args
                    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                    running[proc] = (job, slot, pool, log, time.time())
                    where = "cpu" if device < 0 else f"GPU {device}"
                    print(f"[{now()}] start    {job['name']} on {where}", flush=True)
                    started = True
                    break
            if not running and queue:
                for job in queue:
                    failed.append((job["name"], "never became ready (its training failed?)"))
                break
            time.sleep(1 if smoke else 10)
            for proc in [p for p in running if p.poll() is not None]:
                job, slot, pool, log, t0 = running.pop(proc)
                log.close()
                pool.append(slot)
                done += 1
                names_pending.discard(job["name"])
                minutes = (time.time() - t0) / 60
                if proc.returncode == 0:
                    print(f"[{now()}] done     {job['name']} ({minutes:.1f} min) [{done}/{total}]", flush=True)
                else:
                    failed.append((job["name"], f"exit code {proc.returncode}"))
                    print(f"[{now()}] FAILED   {job['name']} ({minutes:.1f} min) [{done}/{total}]; see "
                          f"{logs / (job['name'] + '.log')}", flush=True)
    except KeyboardInterrupt:
        print(f"\n[{now()}] stopping {len(running)} running job(s) ...", flush=True)
        for proc in running:
            proc.terminate()
        for proc in running:
            proc.wait()
        raise
    return failed


# ======================================================================================================================
# Worker
# ======================================================================================================================
def _open_hourly_netcdf_without_text(data_dir, forcings):
    """NeuralHydrology's hourly NetCDF loader without the unused text variable 'qualifiers' (which newer xarray
    versions turn into one ~184 GB array for the 516-basin file). Forcing and discharge are unchanged."""
    import xarray
    path = Path(data_dir) / "hourly" / f"usgs-streamflow-{forcings}.nc"
    if not path.is_file():
        raise FileNotFoundError(f"No NetCDF file for hourly streamflow and {forcings} at {path}.")
    return xarray.open_dataset(path, drop_variables=["qualifiers"])


def instrument():
    """Record, without changing training: time, loss and gradient norm of every update (updates.csv) and time, peak GPU
    memory and updates of every epoch (epochs.csv), in the run folder."""
    import csv
    import torch
    from neuralhydrology.training import logger as nh_logger
    from neuralhydrology.training.basetrainer import BaseTrainer
    from neuralhydrology.training.parallelpersistenttrainer import ParallelPersistentTrainer

    state = {"grad_norm": float("nan"), "t": None, "rows": [], "trainer": None, "epoch": 0}
    clip = torch.nn.utils.clip_grad_norm_

    def clip_and_record(parameters, max_norm, *args, **kwargs):
        norm = clip(parameters, max_norm, *args, **kwargs)
        state["grad_norm"] = float(norm)
        return norm

    torch.nn.utils.clip_grad_norm_ = clip_and_record
    log_step = nh_logger.Logger.log_step

    def log_step_and_record(self, **kwargs):
        if getattr(self, "_train", False) and state["trainer"] is not None:
            t = time.perf_counter()
            state["rows"].append({"epoch": state["epoch"], "seconds": t - state["t"],
                                  "loss": kwargs.get("total_loss", float("nan")), "grad_norm": state["grad_norm"]})
            state["t"] = t
        return log_step(self, **kwargs)

    nh_logger.Logger.log_step = log_step_and_record

    def wrap(cls):
        original = cls._train_epoch

        def train_epoch(self, epoch):
            state.update({"trainer": self, "epoch": int(epoch), "t": time.perf_counter(), "rows": []})
            cuda = torch.cuda.is_available() and str(self.device).startswith("cuda")
            if cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            t0 = time.perf_counter()
            result = original(self, epoch)
            if cuda:
                torch.cuda.synchronize(self.device)
            seconds = time.perf_counter() - t0
            probe = getattr(self, "_state_probe", None)
            burn = getattr(self, "_burn_in", None)
            row = {"epoch": int(epoch), "seconds": seconds, "updates": len(state["rows"]),
                   "batches_per_epoch": len(self.loader),
                   "peak_gpu_mb": torch.cuda.max_memory_allocated(self.device) / 2 ** 20 if cuda else float("nan"),
                   "diagnostics_seconds": probe.seconds if probe is not None else 0.0,
                   "burn_in_seconds": burn.seconds if burn is not None else 0.0,
                   "lr": self.optimizer.param_groups[0]["lr"], "wall_time": now()}
            run_dir = Path(self.cfg.run_dir)
            for name, rows in (("epochs.csv", [row]), ("updates.csv", state["rows"])):
                if not rows:
                    continue
                path = run_dir / name
                new = not path.is_file()
                with path.open("a", newline="") as fp:
                    writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                    if new:
                        writer.writeheader()
                    writer.writerows(rows)
            state["rows"] = []
            return result

        cls._train_epoch = train_epoch

    wrap(BaseTrainer)
    wrap(ParallelPersistentTrainer)


def worker(job_path: Path, device: int, cfg: dict, out_dir: Path):
    from neuralhydrology.datasetzoo import hourlycamelsus
    hourlycamelsus.load_hourly_us_netcdf = _open_hourly_netcdf_without_text
    job = json.loads(Path(job_path).read_text())
    if "spec" in job and isinstance(job["spec"], str):
        job["spec"] = S.parse_model(job["spec"])
    train_file, held_file = S.basin_files(out_dir)
    n_train = len(S.read_basins(train_file))
    print(f"[{now()}] {job['name']} on {'cpu' if device < 0 else f'cuda:{device}'}", flush=True)
    if job["kind"] == "train":
        worker_train(job, device, cfg, out_dir, n_train)
    elif job["kind"] == "eval":
        worker_eval(job, device, cfg, out_dir, n_train)
    else:
        import cp_special
        cp_special.run_special(job, device, cfg, out_dir, n_train)
    print(f"[{now()}] finished {job['name']}", flush=True)


def worker_train(job, device, cfg, out_dir, n_train):
    from neuralhydrology.nh_run import eval_run, start_run
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.logging_utils import setup_logging
    if "train" in job["tasks"]:
        instrument()
        c = Config(Path(job["config"]))
        t0 = time.time() - 1
        start_run(config_file=Path(job["config"]), gpu=device)
        new = [p for p in run_dirs_of(Path(c.run_dir), c.experiment_name) if p.stat().st_mtime >= t0]
        if not new:
            raise RuntimeError("training finished but its run folder was not found")
        run_dir = new[0]
        (run_dir / "train_seconds.txt").write_text(f"{time.time() - t0:.1f}\n")
    else:
        run_dir = Path(job["run_dir"])
        setup_logging(str(run_dir / "output.log"))
    print(f"[{now()}] gauged test of {run_dir}", flush=True)
    eval_run(run_dir=run_dir, period="test", epoch=None, gpu=device)


def derived_updates(trained: Path, details: dict, cfg: dict, out_dir: Path, target: Path) -> dict:
    """Changes to a trained run's config for one evaluation of it:

    ungauged     the held-out basins, test period (persistent models: one continuous state per basin, warmed up)
    context<K>   a persistent model run as a window model: every prediction sees only the last K steps, from zero
    warmup<W>    a persistent model with W time steps of warm-up before the test start (0: cold start)
    continuous<W> an FSSTS model run forward as one continuous state (as NextGen runs an LSTM), W steps of warm-up
    impulse      as ungauged, with the precipitation of one water year multiplied by a factor
    trainperiod  the training basins in the training period (per-year errors)
    validation   the training basins in the validation period (choosing the tuning variants; never the test period)
    """
    from neuralhydrology.utils.config import Config
    c = Config(trained / "config.yml")
    train_file, held_file = S.basin_files(out_dir)
    res = details["resolution"]
    freq = S.FREQ[res]
    kind = details["kind"]
    up = {"experiment_name": f"{target.parent.name}__{target.name}", "run_dir": str(target),
          "train_dir": str(target / "train_data"), "img_log_dir": str(target / "img_log"),
          "test_basin_file": str(held_file), "train_basin_file": str(train_file)}
    persistent = bool(getattr(c, "persistent_state", False))
    seq = c.seq_length
    L = int(list(seq.values())[0]) if isinstance(seq, dict) else int(seq)
    if kind == "context":
        k = int(details["steps"])
        up.update({"model": "cudalstm", "persistent_state": False, "training_strategy": "homogeneous",
                   "ablate_state_carry": False, "persistent_burn_in_windows": 0,
                   "state_diagnostics_probes_per_epoch": 0, "non_overlapping_sequences": False,
                   "eval_warmup_steps": 0, "eval_warmup_from_preceding_period": False, "seq_length": {freq: k},
                   "batch_size": 256})
        up.update({"predict_last_n": {freq: 1}, "seq_stride": 1} if res == "daily" else
                  {"predict_last_n": {freq: 24}, "seq_stride": 24})
    elif kind == "warmup":
        if not persistent:
            raise ValueError("warm-up evaluations apply to persistent models only")
        w = int(details["steps"])
        if bool(getattr(c, "ablate_state_carry", False)) or not details.get("segment"):
            # no carried state: the chunking is what the model resets on, so the training segments are kept
            up.update({"eval_warmup_steps": S.ceil_to(w, L), "eval_warmup_from_preceding_period": w > 0})
        else:
            # exactly w steps of warm-up: the stream is cut into shorter segments (a divisor of w); with a carried
            # state this changes no prediction, only where scoring can start
            seg = int(details["segment"])
            if w % seg:
                raise ValueError(f"warm-up segment {seg} does not divide the warm-up {w}")
            per_year = 365 * S.STEPS_PER_DAY[res]
            up.update({"seq_length": {freq: seg}, "predict_last_n": {freq: seg}, "seq_stride": seg,
                       "batch_size": max(1, round(per_year / seg)), "eval_warmup_steps": w,
                       "eval_warmup_from_preceding_period": w > 0})
    elif kind == "continuous":
        w = int(details["steps"])
        le = 4 if res == "daily" else 24
        up.update({"model": "persistentlstm", "persistent_state": True, "training_strategy": "homogeneous",
                   "seq_length": {freq: le}, "predict_last_n": {freq: le}, "seq_stride": le,
                   "non_overlapping_sequences": True, "eval_warmup_steps": S.ceil_to(w, le),
                   "eval_warmup_from_preceding_period": w > 0, "batch_size": 64,
                   "persistent_gap_handling": cfg["model"].get("persistent_gap_handling", "carry")})
    elif kind == "validation":
        # the training basins in the validation period, every basin (training validates a random subset only)
        up.update({"validate_n_random_basins": len(S.read_basins(train_file)) + 1})
    elif kind not in ("ungauged", "impulse", "trainperiod"):
        raise ValueError(f"unknown evaluation kind {kind}")
    if kind == "impulse" and details.get("basins", "ungauged") == "gauged":
        up["test_basin_file"] = str(train_file)          # the impulse test on the training basins
    return up


def worker_eval(job, device, cfg, out_dir, n_train):
    from neuralhydrology.nh_run import eval_run
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.logging_utils import setup_logging
    spec, seed, details = job["spec"], job["seed"], job["details"]
    trained, _ = find_training(out_dir, spec, seed, cfg, n_train, job.get("diag"), need="trained")
    if trained is None:
        raise RuntimeError("the training run is not trained")
    target = eval_dir(out_dir, job["tag"], spec, seed)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    epochs = Config(trained / "config.yml").epochs
    weights = trained / f"model_epoch{epochs:03d}.pt"
    shutil.copy2(weights, target / weights.name)
    shutil.copytree(trained / "train_data", target / "train_data")
    c = Config(trained / "config.yml")
    c.update_config(derived_updates(trained, details, cfg, out_dir, target))
    c.dump_config(target)
    setup_logging(str(target / "output.log"))
    if details["kind"] == "impulse":
        perturb_precipitation(cfg, details)
    eval_run(run_dir=target, period=eval_period(details), epoch=None, gpu=device)
    S.dump_json(target / "eval.json", {"trained_run": str(trained), "epochs": epochs, "details": details,
                                       "finished": now()})


def perturb_precipitation(cfg: dict, details: dict):
    """Multiply the precipitation input of one water year by `factor` (raw hourly data, before daily averaging)."""
    import pandas as pd
    from neuralhydrology.datasetzoo.hourlycamelsus import HourlyCamelsUS
    col = next(c for c in cfg["model"]["dynamic_inputs"] if "precip" in c.lower())
    wy = int(details["water_year"])
    start, end = pd.Timestamp(f"{wy - 1}-10-01"), pd.Timestamp(f"{wy}-10-01")
    factor = float(details["factor"])
    original = HourlyCamelsUS._load_basin_data

    def load(self, basin):
        df = original(self, basin)
        mask = (df.index >= start) & (df.index < end)
        df.loc[mask, col] = df.loc[mask, col] * factor
        return df

    HourlyCamelsUS._load_basin_data = load


# ======================================================================================================================
# Commands
# ======================================================================================================================
def common_args(parser):
    parser.add_argument("--config", type=Path, default=S.DEFAULT_CONFIG, help="the experiment file (default: "
                        "combined_paper.yml next to this script)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="overrides data.data_dir of the config file")
    parser.add_argument("--priority", type=int, help="only tests of this priority or lower (1 = essential)")
    parser.add_argument("--tests", nargs="+", choices=S.ALL_KINDS)
    parser.add_argument("--resolutions", nargs="+", choices=["daily", "hourly"])
    parser.add_argument("--smoke-test", action="store_true", help="tiny settings on the repository's test data")


def load(args):
    cfg = S.load_config(args.config, smoke=args.smoke_test)
    if args.data_dir and not args.smoke_test:
        cfg["data"]["data_dir"] = str(args.data_dir)
    out_dir = args.out_dir.expanduser().resolve()
    return cfg, out_dir


def cfg_args(args) -> list:
    out = ["--config", str(Path(args.config).resolve()), "--out-dir", str(args.out_dir.expanduser().resolve())]
    if args.data_dir:
        out += ["--data-dir", str(args.data_dir)]
    if args.smoke_test:
        out.append("--smoke-test")
    return out


def print_plan(plan: S.Plan, cfg: dict, n_train: int, n_held: int):
    print(f"Tests: {', '.join(plan.tests)}")
    print(f"Basins: {n_train} training, {n_held} held out (ungauged); periods {cfg['periods']}")
    by_test = {}
    for (model_id, seed), entry in plan.trainings.items():
        for t in entry["tests"]:
            by_test.setdefault(t, set()).add((model_id, seed))
    total = 0.0
    print(f"\n{'model':28s} {'seeds':>5s} {'epochs':>6s} {'updates/ep':>10s} {'depth':>8s} {'~min/run':>9s}  tests")
    seen = {}
    for (model_id, seed), entry in plan.trainings.items():
        seen.setdefault(model_id, []).append(seed)
    for model_id, seeds in seen.items():
        entry = plan.trainings[(model_id, seeds[0])]
        spec = entry["spec"]
        minutes = S.run_cost_minutes(spec, cfg, n_train)
        total += minutes * len(seeds)
        depth = f"{spec.depth_days():g} d" if spec.strategy != "mts" else "-"
        diag = " +diag" if entry["diag"] else ""
        print(f"{model_id + diag:28s} {len(seeds):5d} {S.epochs_of(spec, cfg, n_train):6d} "
              f"{S.updates_per_epoch(spec, cfg, n_train):10d} {depth:>8s} {minutes:9.0f}  "
              f"{', '.join(sorted(entry['tests']))}")
    print(f"\n{len(plan.trainings)} training runs, about {total / 60:.0f} GPU hours by the rough cost model "
          f"(cost_model in the config file); {len(plan.evals)} further evaluations; {len(plan.special)} special jobs.")
    for t in sorted(by_test):
        print(f"  {t:18s} {len(by_test[t]):4d} training runs")


def cmd_plan(args):
    cfg, out_dir = load(args)
    if (S.basin_files(out_dir)[0]).is_file() or args.draw_basins:
        train, held = S.set_basins(cfg, out_dir)
    else:
        n_train, n_held = S.planned_basin_counts(cfg)
        train, held = ["?"] * n_train, ["?"] * n_held
        print(f"(basins not drawn yet: assuming {n_train} training and {n_held} held-out basins; 'run' draws them, or "
              f"add --draw-basins)")
    plan = S.build_plan(cfg, args.priority, args.tests, args.resolutions)
    print_plan(plan, cfg, len(train), len(held))


def cmd_run(args):
    cfg, out_dir = load(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_environment(out_dir)
    shutil.copy2(cfg["_path"], out_dir / "combined_paper.yml.used")
    train, held = S.set_basins(cfg, out_dir)
    plan = S.build_plan(cfg, args.priority, args.tests, args.resolutions)
    print_plan(plan, cfg, len(train), len(held))
    paths = write_training_configs(plan, cfg, out_dir, len(train))
    problems = check_configs(paths)
    if problems:
        print("\nConfig problems:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"\nWrote {len(paths)} training configs to {out_dir / 'configs'}; every config passes the checks.")
    jobs = build_jobs(plan, cfg, out_dir, len(train), paths)
    print(f"{len(jobs)} job(s) with work left.")
    if args.check_only or not jobs:
        if args.check_only:
            print("--check-only: nothing trained.")
        return
    failed = run_jobs(jobs, args.gpus, args.runs_per_gpu, args.cpu_jobs, out_dir, cfg_args(args), cfg, len(train),
                      args.smoke_test)
    if failed:
        print(f"\n{len(failed)} job(s) failed:")
        for name, why in failed:
            print(f"  {name}: {why}")
        sys.exit(1)
    print(f"\n[{now()}] all jobs finished. Next: ... combined_paper.py results --out-dir {out_dir}"
          + (" --smoke-test" if args.smoke_test else ""))


def cmd_results(args):
    cfg, out_dir = load(args)
    import cp_results
    cp_results.make_all(cfg, out_dir, args)


def cmd_figures(args):
    """Redraw the figures from the figure data that 'results' saved (no data directory or runs needed)."""
    import cp_figures as F
    src = (args.figure_data or args.out_dir / "results" / "figure_data.pkl").expanduser().resolve()
    if not src.is_file():
        raise SystemExit(f"{src} does not exist: run 'results' first (it writes the file), or pass --figure-data.")
    res_dir = args.out_dir.expanduser().resolve() / "results"
    ctx, res = F.FigureContext.load(src, res_dir=res_dir)
    figures = F.make_figures(ctx, res)
    for note in ctx.notes:
        print("  " + note)
    print(f"Wrote {len([f for f in figures if f.suffix == '.pdf']) or len(figures)} figure(s) and CAPTIONS.md in "
          f"{res_dir / 'figures'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="list what would run")
    common_args(p)
    p.add_argument("--draw-basins", action="store_true", help="draw (or read) the basins to get exact counts")
    p = sub.add_parser("run", help="train and evaluate")
    common_args(p)
    p.add_argument("--gpus", type=int, nargs="+", default=[0], help="GPU ids; -1 = CPU")
    p.add_argument("--runs-per-gpu", type=int, default=1)
    p.add_argument("--cpu-jobs", type=int, default=2, help="jobs that need no GPU (synthetic, missing forcing)")
    p.add_argument("--check-only", action="store_true")
    p = sub.add_parser("results", help="tables and figures")
    common_args(p)
    p.add_argument("--allow-missing-seeds", action="store_true", default=True)
    p = sub.add_parser("figures", help="redraw the figures from results/figure_data.pkl")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--figure-data", type=Path, help="another figure_data.pkl (default: <out-dir>/results/)")
    p = sub.add_parser("_worker")
    p.add_argument("job", type=Path)
    p.add_argument("device", type=int)
    common_args(p)
    args = parser.parse_args(argv)
    if args.command == "plan":
        cmd_plan(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "results":
        cmd_results(args)
    elif args.command == "figures":
        cmd_figures(args)
    else:
        cfg, out_dir = load(args)
        worker(args.job, args.device, cfg, out_dir)


if __name__ == "__main__":
    main()

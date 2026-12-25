"""Reading combined_paper.yml: model names, NeuralHydrology configs, basins, runs and the job list.

Used by combined_paper.py (plan / run / results). Nothing here trains or evaluates anything.
"""
import copy
import itertools
import json
import math
import random
import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_CONFIG = HERE / "combined_paper.yml"
HOLDOUT_SEED = 20261207      # same draw as the HESS-note runner, so the same pool gives the same held-out basins
FREQ = {"daily": "1D", "hourly": "1h"}
RES_LETTER = {"d": "daily", "h": "hourly"}
STEPS_PER_DAY = {"daily": 1, "hourly": 24}
TEST_KINDS = ("main", "depth_and_carry", "state_age", "memory_horizon", "train_deploy", "cost", "where_it_helps",
              "ordering_bias", "synthetic_memory", "missing_forcing")

# The tiny version (--smoke-test) for the repository's 4-basin test data: it checks that every code path works, its
# numbers mean nothing.
SMOKE = {
    "data_dir": str(REPO / "test" / "test_data" / "camels_us"),
    "periods": {"train": ["11/01/2000", "05/11/2000"], "validation": ["06/11/2000", "04/04/2001"],
                "test": ["05/04/2001", "29/01/2002"]},
    "static_attributes": ["p_mean", "pet_mean", "aridity", "elev_mean", "slope_mean", "area_gages2"],
    "hidden_size": 8, "epochs": 1, "min_updates": 0, "seeds": [111], "n_ungauged_basins": 2, "num_workers": 0,
    "validate_every": 1, "validate_n_random_basins": 2,
    "cap": {"daily": {"persistent": 10, "fssts": 20}, "hourly": {"persistent": 24, "fssts": 48}},
    "warmup": {"daily": 30, "hourly": 48},
    "context": {"daily": [10, 20], "hourly": [24, 48]},
    "warmups": {"daily": [0, 10, 30], "hourly": [0, 24, 48]},
    "impulse_water_year": 2001,
    "scaling": {"basins": [2], "updates": 5},
    "synthetic": {"residence_times": [30, 365], "basins_per_group": 4, "epochs": 1, "seeds": 1, "hidden_size": 8},
}


# ======================================================================================================================
# Configuration file
# ======================================================================================================================
def load_config(path: Path = None, smoke: bool = False) -> dict:
    from ruamel.yaml import YAML
    path = Path(path or DEFAULT_CONFIG)
    with path.open() as fp:
        cfg = YAML(typ="safe").load(fp)
    cfg["_path"] = str(path)
    cfg["_smoke"] = bool(smoke)
    if smoke:
        cfg = apply_smoke(cfg)
    return cfg


def apply_smoke(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    s = SMOKE
    cfg["data"].update({"data_dir": s["data_dir"], "basin_file": None, "n_ungauged_basins": s["n_ungauged_basins"],
                        "basin_lists_from": None})
    if cfg["data"].get("n_basins"):
        cfg["data"]["n_basins"] = 4              # the test data: 4 basins (exercises the stratified selection)
    cfg["periods"] = copy.deepcopy(s["periods"])
    cfg["seeds"] = list(s["seeds"])
    m = cfg["model"]
    m.update({"static_attributes": s["static_attributes"], "hidden_size": s["hidden_size"], "epochs": s["epochs"],
              "min_updates": s["min_updates"], "num_workers": s["num_workers"],
              "validate_every": s["validate_every"], "validate_n_random_basins": s["validate_n_random_basins"],
              "learning_rate": {0: 1.0e-3}})
    for res in ("daily", "hourly"):
        cfg["resolutions"][res]["warmup"] = s["warmup"][res]
    t = cfg["tests"]
    t["memory_horizon"]["context"] = copy.deepcopy(s["context"])
    t["memory_horizon"]["warmup"] = copy.deepcopy(s["warmups"])
    t["memory_horizon"]["impulse"]["water_year"] = s["impulse_water_year"]
    t["cost"]["scaling"].update(s["scaling"])
    for case in t["cost"]["microbenchmark"]["cases"]:
        case["steps"] = min(int(case["steps"]), 48)
        if case["batch"] != "all":
            case["batch"] = min(int(case["batch"]), 8)
    t["cost"]["microbenchmark"]["repeats"] = 2
    t["synthetic_memory"].update(s["synthetic"])
    t["synthetic_memory"]["device"] = "cpu"
    cfg["statistics"]["n_bootstrap"] = 200
    cfg["_cap"] = s["cap"]
    return cfg


def date(s: str) -> datetime:
    return datetime.strptime(s, "%d/%m/%Y")


def n_days(period) -> int:
    return (date(period[1]) - date(period[0])).days + 1


# ======================================================================================================================
# Model names
# ======================================================================================================================
_NAME = re.compile(r"^(?:(?P<mts>mts)|(?P<strategy>fssts|homog|par)-(?P<res>[dh])(?P<L>\d+)"
                   r"(?:x(?P<B>\d+))?(?:-(?P<n>all|\d+))?)(?P<opts>(?:\+[a-z]+\d*)*)$")


@dataclass(frozen=True)
class Spec:
    """One trained model (seed excluded). 'diag' is not part of the identity: it only adds diagnostics."""
    strategy: str                 # fssts | mts | homogeneous | parallel
    resolution: str               # daily | hourly | both (mts)
    length: int = 0               # FSSTS window or persistent segment, in time steps
    batch: int = 0                # homogeneous: segments per batch
    n_basins: Optional[int] = None  # parallel: basins per batch (None = every training basin)
    nocarry: bool = False
    burn_in: int = 0
    diag: bool = field(default=False, compare=False)

    @property
    def id(self) -> str:
        if self.strategy == "mts":
            name = "mts"
        else:
            r = self.resolution[0]
            if self.strategy == "fssts":
                name = f"fssts-{r}{self.length}"
            elif self.strategy == "homogeneous":
                name = f"homog-{r}{self.length}x{self.batch}"
            else:
                name = f"par-{r}{self.length}-{'all' if self.n_basins is None else self.n_basins}"
        if self.nocarry:
            name += "+nocarry"
        if self.burn_in:
            name += f"+burn{self.burn_in}"
        return name

    @property
    def safe(self) -> str:
        return self.id.replace("+", ".")

    @property
    def persistent(self) -> bool:
        return self.strategy in ("homogeneous", "parallel")

    @property
    def family(self) -> str:
        if self.strategy == "parallel":
            return "parallel-nocarry" if self.nocarry else ("parallel-burnin" if self.burn_in else "parallel")
        if self.strategy == "homogeneous":
            return "homogeneous-nocarry" if self.nocarry else "homogeneous"
        return self.strategy

    def depth(self) -> int:
        """Gradient depth in time steps: how far back one update backpropagates."""
        if self.strategy == "homogeneous":
            return self.length * self.batch
        if self.strategy == "mts":
            return 365
        return self.length

    def depth_days(self) -> float:
        return self.depth() / STEPS_PER_DAY.get(self.resolution, 1)

    def resolutions(self) -> List[str]:
        return ["daily", "hourly"] if self.resolution == "both" else [self.resolution]


def expand_braces(text: str) -> List[str]:
    m = re.search(r"\{([^{}]*)\}", text)
    if not m:
        return [text]
    out = []
    for part in m.group(1).split(","):
        out += expand_braces(text[:m.start()] + part.strip() + text[m.end():])
    return out


def parse_model(name: str) -> Spec:
    m = _NAME.match(name.strip())
    if not m:
        raise ValueError(f"Model name '{name}' is not of the form fssts-d365, mts, homog-d365x8 or par-d12-all "
                         f"(+nocarry, +burnN, +diag).")
    opts = [o for o in m.group("opts").split("+") if o]
    nocarry, burn, diag = False, 0, False
    for o in opts:
        if o == "nocarry":
            nocarry = True
        elif o == "diag":
            diag = True
        elif re.fullmatch(r"burn\d+", o):
            burn = int(o[4:])
        else:
            raise ValueError(f"Unknown option '+{o}' in model name '{name}'.")
    if m.group("mts"):
        if nocarry or burn:
            raise ValueError(f"'{name}': +nocarry and +burn apply to persistent models only.")
        return Spec("mts", "both", diag=False)
    strategy = {"fssts": "fssts", "homog": "homogeneous", "par": "parallel"}[m.group("strategy")]
    res = RES_LETTER[m.group("res")]
    length = int(m.group("L"))
    batch = int(m.group("B")) if m.group("B") else 0
    n = m.group("n")
    if strategy == "homogeneous" and (not batch or n):
        raise ValueError(f"'{name}': a homogeneous model is homog-<d|h><segment>x<segments per batch>.")
    if strategy == "parallel" and (batch or not n):
        raise ValueError(f"'{name}': a parallel model is par-<d|h><segment>-<basins per batch|all>.")
    if strategy == "fssts" and (batch or n or nocarry or burn or diag):
        raise ValueError(f"'{name}': an FSSTS model is fssts-<d|h><window>, without options.")
    if strategy == "fssts" and res == "hourly" and length % 24:
        raise ValueError(f"'{name}': the hourly FSSTS window must be a whole number of days (multiple of 24).")
    if burn and strategy != "parallel":
        raise ValueError(f"'{name}': burn-in is implemented for the parallel strategy only.")
    if burn and nocarry:
        raise ValueError(f"'{name}': burn-in and +nocarry exclude each other.")
    return Spec(strategy, res, length, batch, None if n in (None, "all") else int(n), nocarry, burn, diag)


def model_names(entry, resolution: Optional[str] = None) -> List[str]:
    """Model names of a test entry: a list, or {daily: [...], hourly: [...]} (one resolution or both)."""
    if entry is None:
        return []
    if isinstance(entry, dict):
        res = [resolution] if resolution else list(entry)
        items = [x for r in res for x in (entry.get(r) or [])]
    else:
        items = list(entry)
    return [n for item in items for n in expand_braces(str(item))]


# ======================================================================================================================
# Lengths in smoke mode
# ======================================================================================================================
def effective(spec: Spec, cfg: dict) -> Spec:
    """The spec actually trained: in smoke mode, windows and segments are capped to fit the 300-day test data."""
    cap = cfg.get("_cap")
    if not cap or spec.strategy == "mts":
        return spec
    limit = cap[spec.resolution]["persistent" if spec.persistent else "fssts"]
    length = min(spec.length, limit)
    if spec.strategy == "fssts" and spec.resolution == "hourly":
        length = max(24, (length // 24) * 24)
    batch = min(spec.batch, 2) if spec.strategy == "homogeneous" else spec.batch
    return replace(spec, length=length, batch=batch)


# ======================================================================================================================
# NeuralHydrology configs
# ======================================================================================================================
def ceil_to(value: int, step: int) -> int:
    return int(math.ceil(value / step) * step) if step > 0 else int(value)


def lr_schedule(lr: dict, epochs: int, base_epochs: int) -> dict:
    lr = {int(k): float(v) for k, v in lr.items()}
    if epochs == base_epochs:
        return lr
    return {max(0, round(k * epochs / base_epochs)) if k else 0: v for k, v in sorted(lr.items())}


def train_steps(cfg: dict, resolution: str) -> int:
    return n_days(cfg["periods"]["train"]) * STEPS_PER_DAY[resolution]


def updates_per_epoch(spec: Spec, cfg: dict, n_train: int) -> int:
    """Optimizer updates per epoch (exact for the persistent samplers on complete data, else approximate)."""
    m = cfg["model"]
    days = n_days(cfg["periods"]["train"])
    if spec.strategy in ("fssts", "mts"):
        return math.ceil(n_train * days / int(m["fssts_batch_size"]))
    e = effective(spec, cfg)
    windows = train_steps(cfg, e.resolution) // e.length
    if spec.strategy == "homogeneous":
        return n_train * math.ceil(windows / e.batch)
    n = n_train if e.n_basins is None else min(e.n_basins, n_train)
    return windows * math.ceil(n_train / n)


def epochs_of(spec: Spec, cfg: dict, n_train: int) -> int:
    m = cfg["model"]
    epochs = int(m["epochs"])
    if spec.persistent and int(m.get("min_updates") or 0) > 0:
        per = max(1, updates_per_epoch(spec, cfg, n_train))
        epochs = max(epochs, math.ceil(int(m["min_updates"]) / per))
    return epochs


def nh_config(spec: Spec, seed: int, cfg: dict, n_train: int, diag: Optional[dict] = None) -> dict:
    """Every NeuralHydrology setting of one training run, except the paths (run_dir, data_dir, basin files) and the
    experiment name, which the runner adds."""
    m = cfg["model"]
    p = cfg["periods"]
    e = effective(spec, cfg)
    epochs = epochs_of(spec, cfg, n_train)
    out = {
        "train_start_date": p["train"][0], "train_end_date": p["train"][1],
        "validation_start_date": p["validation"][0], "validation_end_date": p["validation"][1],
        "test_start_date": p["test"][0], "test_end_date": p["test"][1],
        "dataset": m["dataset"], "forcings": list(m["forcings"]), "dynamic_inputs": list(m["dynamic_inputs"]),
        "target_variables": list(m["target_variables"]), "static_attributes": list(m["static_attributes"]),
        "head": m["head"], "output_activation": m["output_activation"], "initial_forget_bias": m["initial_forget_bias"],
        "output_dropout": m["output_dropout"], "nan_handling_method": m["nan_handling_method"],
        "optimizer": m["optimizer"], "loss": m["loss"], "clip_gradient_norm": m["clip_gradient_norm"],
        "cache_validation_data": True, "save_validation_results": False, "metrics": list(m["metrics"]),
        "log_interval": 50, "log_tensorboard": False, "log_n_figures": 0,
        "hidden_size": m["hidden_size"], "epochs": epochs,
        "learning_rate": lr_schedule(m["learning_rate"], epochs, int(m["epochs"])),
        # about the same number of validations whatever the epochs (min_updates can raise them)
        "save_weights_every": epochs,
        "validate_every": min(epochs, max(1, round(int(m["validate_every"]) * epochs / int(m["epochs"])))),
        "validate_n_random_basins": int(m["validate_n_random_basins"]), "num_workers": int(m["num_workers"]),
        "seed": int(seed),
    }
    bs = int(m["fssts_batch_size"])
    if spec.strategy == "fssts":
        f = FREQ[e.resolution]
        out.update({"model": "cudalstm", "use_frequencies": [f], "seq_length": {f: e.length}, "batch_size": bs})
        out.update({"predict_last_n": {f: 1}} if e.resolution == "daily" else
                   {"predict_last_n": {f: 24}, "seq_stride": 24})
        return out
    if spec.strategy == "mts":
        mts_seq = {"1D": 365, "1h": 336} if not cfg.get("_cap") else {"1D": 10, "1h": 48}
        out.update({"model": "mtslstm", "use_frequencies": ["1D", "1h"], "seq_length": mts_seq,
                    "predict_last_n": {"1D": 1, "1h": 24}, "batch_size": bs,
                    "hidden_size": {"1D": m["hidden_size"], "1h": m["hidden_size"]},
                    "regularization": ["tie_frequencies"], "transfer_mtslstm_states": {"h": "linear", "c": "linear"},
                    "shared_mtslstm": False})
        return out
    f = FREQ[e.resolution]
    L = e.length
    warm = ceil_to(int(cfg["resolutions"][e.resolution]["warmup"]), L)
    out.update({"model": "persistentlstm", "persistent_state": True, "training_strategy": spec.strategy,
                "use_frequencies": [f], "seq_length": {f: L}, "predict_last_n": {f: L},
                "non_overlapping_sequences": True, "seq_stride": L, "eval_warmup_steps": warm,
                "eval_warmup_from_preceding_period": True,
                "persistent_gap_handling": m.get("persistent_gap_handling", "carry")})
    if spec.strategy == "homogeneous":
        out["batch_size"] = e.batch
    else:
        n = n_train if e.n_basins is None else min(e.n_basins, n_train)
        out.update({"batch_size": n, "parallel_persistent_n_basins": n, "parallel_fill_partial_batches": True})
    if spec.nocarry:
        out["ablate_state_carry"] = True
    if spec.burn_in:
        out["persistent_burn_in_windows"] = int(spec.burn_in)
    if diag:
        out["state_diagnostics_probes_per_epoch"] = int(diag["probes_per_epoch"])
        out["state_diagnostics_n_basins"] = int(diag["n_basins"])
    return out


# ======================================================================================================================
# Basins
# ======================================================================================================================
def read_basins(path: Path) -> List[str]:
    out = []
    for token in Path(path).read_text().split():
        b = token.strip().zfill(8)
        if b and b not in out:
            out.append(b)
    return out


def basin_files(out_dir: Path) -> Tuple[Path, Path]:
    d = out_dir / "basin_lists"
    return d / "train_basins.txt", d / "ungauged_basins.txt"


def attribute_table(data_dir: Path, attributes: List[str]):
    import pandas as pd
    frames = []
    for path in sorted((Path(data_dir) / "camels_attributes_v2.0").glob("camels_*.txt")):
        df = pd.read_csv(path, sep=";", header=0, dtype={"gauge_id": str})
        frames.append(df.set_index(df.pop("gauge_id").str.zfill(8)))
    table = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    table = table.loc[:, ~table.columns.duplicated()]
    return table.reindex(columns=[a for a in attributes if a in table.columns]), \
        [a for a in attributes if a not in table.columns]


def set_basins(cfg: dict, out_dir: Path) -> Tuple[List[str], List[str]]:
    """Training and held-out basins, drawn once per output folder (or copied from basin_lists_from) and reused."""
    import shutil
    train_file, held_file = basin_files(out_dir)
    if train_file.is_file() and held_file.is_file():
        train, held = read_basins(train_file), read_basins(held_file)
    else:
        train_file.parent.mkdir(parents=True, exist_ok=True)
        src = cfg["data"].get("basin_lists_from")
        if src:
            src = Path(src).expanduser() / "basin_lists"
            for name in ("train_basins.txt", "ungauged_basins.txt"):
                shutil.copy2(src / name, train_file.parent / name)
            (train_file.parent / "source.txt").write_text(f"copied from {src}\n")
            train, held = read_basins(train_file), read_basins(held_file)
        else:
            train, held = draw_basins(cfg, train_file, held_file)
    if set(train) & set(held):
        raise SystemExit(f"{train_file} and {held_file} share basins.")
    return train, held


def draw_basins(cfg: dict, train_file: Path, held_file: Path):
    data_dir = Path(cfg["data"]["data_dir"]).expanduser()
    attributes = cfg["model"]["static_attributes"]
    if cfg["data"].get("basin_file"):
        candidates = read_basins(Path(cfg["data"]["basin_file"]).expanduser())
    else:
        import xarray
        nc = data_dir / "hourly" / "usgs-streamflow-nldas_hourly.nc"
        with xarray.open_dataset(nc, drop_variables=["qualifiers"]) as ds:
            candidates = sorted(str(b).zfill(8) for b in ds["basin"].values)
    table, missing = attribute_table(data_dir, attributes)
    if missing:
        raise SystemExit(f"The CAMELS attribute files lack {missing}.")
    complete = table.dropna()
    eligible = sorted(b for b in candidates if b in complete.index)
    left_out = sorted(set(candidates) - set(eligible))
    n_held = int(cfg["data"]["n_ungauged_basins"])
    n_total = cfg["data"].get("n_basins")
    if n_total:
        # a small study: n_basins of the eligible basins, spread evenly over the range of one attribute (one random
        # basin from each of n_basins equal-sized strata of the sorted basins), the held-out ones spread the same way
        n_total = int(n_total)
        key = cfg["data"].get("stratify_by")
        if n_total < 2 or n_total > len(eligible) or not 1 <= n_held < n_total:
            raise SystemExit(f"data.n_basins must be between 2 and {len(eligible)}, n_ungauged_basins between 1 and "
                             f"n_basins - 1.")
        rng = random.Random(HOLDOUT_SEED)
        if key:
            values, miss = attribute_table(data_dir, [key])
            if miss:
                raise SystemExit(f"stratify_by: the CAMELS attribute files have no column {key!r}.")
            values = values[key].dropna()
            pool = sorted((b for b in eligible if b in values.index), key=lambda b: (values[b], b))
            edges = [round(i * len(pool) / n_total) for i in range(n_total + 1)]
            chosen = [rng.choice(pool[edges[i]:edges[i + 1]]) for i in range(n_total)]      # sorted by the attribute
            picks = [min(n_total - 1, int((i + 0.5) * n_total / n_held)) for i in range(n_held)]
            held = sorted(chosen[i] for i in picks)
            how = (f"{n_total} basins, one random basin from each of {n_total} equal-sized strata of the "
                   f"{len(pool)} eligible basins sorted by {key}; held out: {n_held} of them spread over the same "
                   f"range")
        else:
            chosen = sorted(rng.sample(eligible, n_total))
            held = sorted(rng.sample(chosen, n_held))
            how = f"{n_total} random basins of the {len(eligible)} eligible; held out: random {n_held} of them"
        train = sorted(b for b in chosen if b not in set(held))
        how += f" (seed {HOLDOUT_SEED}); training basins: the other {len(train)}"
    else:
        if n_held < 1 or n_held >= len(eligible):
            raise SystemExit(f"n_ungauged_basins must be between 1 and {len(eligible) - 1} ({len(eligible)} basins "
                             f"have complete data).")
        held = sorted(random.Random(HOLDOUT_SEED).sample(eligible, n_held))
        train = [b for b in eligible if b not in set(held)]
        how = (f"held-out basins: random {n_held} of the {len(eligible)} basins with complete data (seed "
               f"{HOLDOUT_SEED}); training basins: the other {len(train)}")
    train_file.write_text("\n".join(train) + "\n")
    held_file.write_text("\n".join(held) + "\n")
    (train_file.parent / "subset.txt").write_text(how + "\n")
    (train_file.parent / "basins_left_out.txt").write_text("".join(f"{b}: incomplete static attributes\n"
                                                                   for b in left_out))
    return train, held


# ======================================================================================================================
# What the configuration asks for
# ======================================================================================================================
@dataclass
class Plan:
    trainings: Dict[Tuple[str, int], dict]       # (model id, seed) -> {"spec", "tests", "diag"}
    evals: Dict[Tuple[str, str, int], dict]      # (eval tag, model id, seed) -> {"spec", "kind", ...}
    special: List[dict]                          # microbenchmark, scaling, synthetic, missing forcing
    tests: List[str]


def selected_tests(cfg: dict, priority: Optional[int] = None, names: Optional[List[str]] = None) -> List[str]:
    tests = []
    for name, t in cfg["tests"].items():
        if names and name not in names:
            continue
        if priority is not None and int(t.get("priority", 1)) > priority:
            continue
        tests.append(name)
    return tests


def seeds_of(cfg: dict, test: dict) -> List[int]:
    seeds = list(cfg["seeds"])
    n = test.get("seeds")
    if isinstance(n, int) and not cfg.get("_smoke"):
        return seeds[:n]
    if isinstance(n, int):
        return seeds[:1]
    return seeds


def test_models(cfg: dict, name: str, resolutions: List[str]) -> List[Spec]:
    t = cfg["tests"][name]
    entry = t.get("models")
    if entry == "main_models":
        entry = cfg["main_models"]
    specs = []
    for res in resolutions:
        names = model_names(entry, res) if isinstance(entry, dict) else model_names(entry)
        for n in names:
            s = parse_model(n)
            if s.resolution in (res, "both") and s not in specs:
                specs.append(s)
    return specs


def eval_tags(cfg: dict, name: str, spec: Spec, res: str) -> List[Tuple[str, dict]]:
    """(tag, details) of the evaluations a test asks for one trained model (besides the gauged test)."""
    t = cfg["tests"][name]
    tags = []
    if name in ("main", "depth_and_carry", "state_age"):
        if "ungauged" in t.get("evaluate", []):
            tags.append(("ungauged", {"kind": "ungauged", "resolution": res}))
    elif name == "memory_horizon":
        tags.append(("ungauged", {"kind": "ungauged", "resolution": res}))
        if spec.persistent:
            for k in t["context"].get(res, []):
                tags.append((f"context{k}", {"kind": "context", "steps": int(k), "resolution": res}))
            for w in t["warmup"].get(res, []):
                tags.append((f"warmup{w}", {"kind": "warmup", "steps": int(w), "resolution": res,
                                            "segment": warmup_segment(int(w), res, cfg)}))
        if spec.strategy != "mts":
            tags.append(("impulse", {"kind": "impulse", "resolution": res, **t["impulse"]}))
    elif name == "train_deploy":
        tags.append(("ungauged", {"kind": "ungauged", "resolution": res}))
        window = windowed_steps(cfg, res)
        warm = int(cfg["resolutions"][res]["warmup"])
        for mode in t["modes"]:
            if spec.persistent and mode == "windowed":
                tags.append((f"context{window}", {"kind": "context", "steps": window, "resolution": res}))
            elif spec.persistent and mode == "continuous_cold":
                tags.append(("warmup0", {"kind": "warmup", "steps": 0, "resolution": res,
                                         "segment": warmup_segment(0, res, cfg)}))
            elif spec.strategy == "fssts" and mode.startswith("continuous"):
                w = warm if mode == "continuous_warm" else 0
                tags.append((f"continuous{w}", {"kind": "continuous", "steps": w, "resolution": res}))
    elif name == "ordering_bias":
        tags.append(("trainperiod", {"kind": "trainperiod", "resolution": res}))
    return tags


WARMUP_SEGMENT = {"daily": 30, "hourly": 720}


def warmup_segment(steps: int, res: str, cfg: dict) -> int:
    """Segment length of a warm-up evaluation: a divisor of the warm-up, so that the warm-up is exactly `steps` long
    and scoring starts exactly at the period start. (Rounding the warm-up up to whole training segments would turn a
    30-day warm-up of a model with 365-day segments into 365 days.) With a carried state the predictions do not depend
    on how the stream is cut into segments, so a shorter segment changes nothing else."""
    base = int(cfg["_cap"][res]["persistent"]) if cfg.get("_cap") else WARMUP_SEGMENT[res]
    return math.gcd(int(steps), base) or base


def windowed_steps(cfg: dict, res: str) -> int:
    """Window of the 'windowed' deployment mode: the default FSSTS window (365 days; 4320 h)."""
    if cfg.get("_cap"):
        return cfg["_cap"][res]["fssts"]
    return 365 if res == "daily" else 4320


def build_plan(cfg: dict, priority: Optional[int] = None, names: Optional[List[str]] = None,
               resolutions: Optional[List[str]] = None) -> Plan:
    resolutions = resolutions or ["daily", "hourly"]
    tests = selected_tests(cfg, priority, names)
    trainings: Dict[Tuple[str, int], dict] = {}
    evals: Dict[Tuple[str, str, int], dict] = {}
    special: List[dict] = []

    # diagnostics settings per model, from EVERY test of the file (not only the selected ones), so that a model's
    # config -- and therefore its run folder -- does not depend on which tests are selected
    diag_of = {}
    for name, t in cfg["tests"].items():
        if name in ("main", "depth_and_carry", "state_age", "memory_horizon", "train_deploy", "ordering_bias") \
                and t.get("diagnostics"):
            for spec in test_models(cfg, name, ["daily", "hourly"]):
                if spec.diag:
                    diag_of[spec.id] = t["diagnostics"]

    def add_training(spec: Spec, seed: int, test: str, diag=None):
        key = (spec.id, seed)
        entry = trainings.setdefault(key, {"spec": replace(spec, diag=False), "tests": [],
                                           "diag": diag_of.get(spec.id)})
        if test not in entry["tests"]:
            entry["tests"].append(test)
        return entry

    for name in tests:
        t = cfg["tests"][name]
        if name in ("main", "depth_and_carry", "state_age", "memory_horizon", "train_deploy", "ordering_bias"):
            seeds = seeds_of(cfg, t)
            for spec in test_models(cfg, name, resolutions):
                for seed in seeds:
                    add_training(spec, seed, name, t.get("diagnostics"))
                    for res in spec.resolutions():
                        if res not in resolutions:
                            continue
                        for tag, details in eval_tags(cfg, name, spec, res):
                            if spec.strategy == "mts" and tag != "ungauged":
                                continue
                            key = (tag, spec.id, seed)
                            if key not in evals:
                                evals[key] = {"spec": replace(spec, diag=False), "tests": [name], **details}
                            elif name not in evals[key]["tests"]:
                                evals[key]["tests"].append(name)
        elif name == "where_it_helps":
            # analysis only; make sure its comparisons exist
            for res in resolutions:
                for pair in t["comparisons"].get(res, []):
                    for model in pair:
                        spec = parse_model(model)
                        for seed in seeds_of(cfg, cfg["tests"]["depth_and_carry"]) if spec.nocarry else cfg["seeds"]:
                            if (spec.id, seed) not in trainings:
                                add_training(spec, seed, name)
                                key = ("ungauged", spec.id, seed)
                                evals.setdefault(key, {"spec": spec, "tests": [name], "kind": "ungauged",
                                                       "resolution": res})
        elif name == "cost":
            special.append({"kind": "microbenchmark", "name": "microbenchmark", "gpu": True})
            sc = t["scaling"]
            for model in sc["models"]:
                spec = parse_model(model)
                if spec.resolution not in resolutions:
                    continue
                for n in sc["basins"]:
                    special.append({"kind": "scaling", "name": f"scaling__{spec.safe}__n{n}", "gpu": True,
                                    "spec": spec, "n_basins": n, "updates": int(sc["updates"])})
        elif name == "synthetic_memory":
            special.append({"kind": "synthetic_data", "name": "synthetic_data", "gpu": False})
            for tau in t["residence_times"]:
                for model in t["models"]:
                    spec = parse_model(model)
                    for seed in seeds_of(cfg, t):
                        special.append({"kind": "synthetic_run", "name": f"synthetic__tau{tau}__{spec.safe}__seed{seed}",
                                        "gpu": t.get("device", "cpu") == "gpu", "spec": spec, "tau": int(tau),
                                        "seed": int(seed), "after": "synthetic_data"})
        elif name == "missing_forcing":
            if not cfg.get("_smoke"):
                special.append({"kind": "missing_forcing", "name": "missing_forcing", "gpu": False,
                                "seeds": list(t["seeds"])})
    return Plan(trainings, evals, special, tests)


def run_cost_minutes(spec: Spec, cfg: dict, n_train: int) -> float:
    """Rough training minutes of one run (see cost_model in the config file)."""
    c = cfg["cost_model"]
    days = n_days(cfg["periods"]["train"])
    upd = updates_per_epoch(spec, cfg, n_train)
    e = effective(spec, cfg)
    if spec.strategy in ("fssts", "mts"):
        samples = n_train * days
        steps = e.length if spec.strategy == "fssts" else 365 + 336
    else:
        samples = n_train * (train_steps(cfg, e.resolution) // e.length)
        steps = e.depth()
        if spec.burn_in:
            steps *= (1 + spec.burn_in)
    # sample steps: time steps of all rows the LSTM processes (batch x sequence); update steps: sequential steps
    sample_steps = samples * (steps if spec.strategy in ("fssts", "mts") else e.length * (1 + (spec.burn_in or 0)))
    per_epoch = (samples / 1e6 * c["per_million_samples"] + upd / 1e3 * c["per_thousand_updates"]
                 + upd * steps / 1e6 * c["per_million_update_steps"]
                 + sample_steps / 1e6 * float(c.get("per_million_sample_steps", 0.0)))
    return c["fixed_minutes"] + epochs_of(spec, cfg, n_train) * per_epoch


def describe(spec: Spec) -> str:
    """Plain-language description of a model, for tables and legends."""
    if spec.strategy == "fssts":
        unit = "d" if spec.resolution == "daily" else "h"
        return f"FSSTS-LSTM, {spec.length} {unit} window"
    if spec.strategy == "mts":
        return "MTS-LSTM"
    unit = "d" if spec.resolution == "daily" else "h"
    if spec.strategy == "homogeneous":
        text = f"Homogeneous, {spec.length} {unit} x {spec.batch}"
    else:
        text = f"Parallel, {spec.length} {unit}, {'all' if spec.n_basins is None else spec.n_basins} basins/batch"
    if spec.nocarry:
        text += ", no carry"
    if spec.burn_in:
        text += f", burn-in {spec.burn_in}"
    return text


def json_default(o):
    if isinstance(o, Spec):
        return o.id
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def dump_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=json_default) + "\n")


def product(*lists):
    return list(itertools.product(*lists))

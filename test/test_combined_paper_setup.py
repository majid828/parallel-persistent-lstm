"""Checks of the combined-paper experiment file and its runner (no training, no data):

    pytest -q test/test_combined_paper_setup.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "test_configs" / "combined_paper"))
import cp_setup as S  # noqa: E402


def test_brace_expansion():
    assert S.expand_braces("par-d{12,30}-all+nocarry") == ["par-d12-all+nocarry", "par-d30-all+nocarry"]
    assert S.expand_braces("par-d12-8+burn{1,4}+diag") == ["par-d12-8+burn1+diag", "par-d12-8+burn4+diag"]
    assert S.expand_braces("mts") == ["mts"]


@pytest.mark.parametrize("name, strategy, depth", [
    ("fssts-d365", "fssts", 365), ("fssts-h4320", "fssts", 4320), ("homog-d365x8", "homogeneous", 2920),
    ("par-d12-all", "parallel", 12), ("par-h288-32+nocarry", "parallel", 288), ("mts", "mts", 365),
])
def test_model_names(name, strategy, depth):
    spec = S.parse_model(name)
    assert spec.strategy == strategy and spec.depth() == depth
    assert S.parse_model(spec.id) == spec


@pytest.mark.parametrize("bad", ["fssts-d365+nocarry", "homog-d12-all", "par-d12x8", "par-d12-8+burn2+nocarry",
                                 "homog-d12x8+burn1", "fssts-h100", "lstm-d365", "fssts-d365+upd10", "mts+lrx3",
                                 "par-d12-all+lrx1", "par-d12-all+lrx3+lrd3", "par-d12-all+upd0"])
def test_bad_model_names(bad):
    with pytest.raises(ValueError):
        S.parse_model(bad)


def test_diag_is_not_part_of_the_model():
    assert S.parse_model("par-d12-all+diag") == S.parse_model("par-d12-all")
    assert S.parse_model("par-d12-all+diag").id == "par-d12-all"


ONE_DAY = S.DEFAULT_CONFIG.parent / "combined_paper_one_day.yml"
REGIMES = S.DEFAULT_CONFIG.parent / "combined_paper_regimes.yml"
JHYDROL = S.DEFAULT_CONFIG.parent / "combined_paper_jhydrol.yml"


@pytest.mark.parametrize("path, n_train, kinds", [(S.DEFAULT_CONFIG, 413, S.TEST_KINDS), (ONE_DAY, 30, S.TEST_KINDS),
                                                  (REGIMES, 205, S.TEST_KINDS + ("tuning",)),
                                                  (JHYDROL, 413, tuple(k for k in S.ALL_KINDS if k != "ordering_bias"))])
def test_the_paper_config_expands_and_every_model_config_is_valid(path, n_train, kinds):
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.persistentutils import validate_persistent_config
    cfg = S.load_config(path)
    plan = S.build_plan(cfg)
    assert set(plan.tests) == set(cfg["tests"]) == set(kinds)             # every test of the file
    for (model_id, seed), entry in plan.trainings.items():
        c = Config(S.nh_config(entry["spec"], seed, cfg, n_train, entry["diag"]))
        validate_persistent_config(c)
    # every comparison of where_it_helps refers to a trained model
    ids = {m for m, _ in plan.trainings}
    for pairs in cfg["tests"]["where_it_helps"]["comparisons"].values():
        for a, b in pairs:
            assert a in ids and b in ids


def test_diagnostics_do_not_depend_on_the_selected_tests():
    cfg = S.load_config()
    all_tests = S.build_plan(cfg)
    only_main = S.build_plan(cfg, names=["main"])
    for key, entry in only_main.trainings.items():
        assert entry["diag"] == all_tests.trainings[key]["diag"]


def test_parallel_with_every_basin_has_one_update_per_time_level():
    cfg = S.load_config()
    spec = S.parse_model("par-d12-all")
    n_windows = S.n_days(cfg["periods"]["train"]) // 12
    assert S.updates_per_epoch(spec, cfg, 413) == n_windows
    nh = S.nh_config(spec, 111, cfg, 413)
    assert nh["parallel_persistent_n_basins"] == 413
    assert nh["eval_warmup_steps"] % 12 == 0 and nh["eval_warmup_steps"] >= 365


def test_min_updates_raises_epochs_and_scales_the_schedule():
    cfg = S.load_config()
    spec = S.parse_model("par-d365-all")
    epochs = S.epochs_of(spec, cfg, 413)
    assert epochs * S.updates_per_epoch(spec, cfg, 413) >= cfg["model"]["min_updates"] > 30 * \
        S.updates_per_epoch(spec, cfg, 413)
    lr = S.nh_config(spec, 111, cfg, 413)["learning_rate"]
    assert sorted(lr)[1] == round(12 * epochs / 30)


def test_smoke_settings_fit_the_test_data():
    cfg = S.load_config(smoke=True)
    for (model_id, seed), entry in S.build_plan(cfg).trainings.items():
        e = S.effective(entry["spec"], cfg)
        if e.strategy != "mts":
            assert e.length <= 48


def test_warm_up_evaluations_have_exactly_the_stated_warm_up(tmp_path):
    """A 30-day warm-up of a model trained on 365-day segments must be 30 days, not 365 (rounded to whole segments):
    the evaluation is cut into segments that divide the warm-up, and scoring starts at the test start date."""
    from ruamel.yaml import YAML
    import combined_paper as R
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.persistentutils import validate_persistent_config
    cfg = S.load_config()
    plan = S.build_plan(cfg)
    warmups = [(tag, d) for (tag, model, seed), d in plan.evals.items() if d["kind"] == "warmup"]
    assert warmups
    for tag, d in warmups:
        assert d["steps"] % d["segment"] == 0 and d["segment"] <= 30 * S.STEPS_PER_DAY[d["resolution"]]
    lists = tmp_path / "basin_lists"
    lists.mkdir()
    (lists / "train_basins.txt").write_text("".join(f"{i:08d}\n" for i in range(1, 414)))
    (lists / "ungauged_basins.txt").write_text("".join(f"{i:08d}\n" for i in range(500, 603)))
    for name, res, steps in (("homog-d365x8", "daily", 30), ("homog-d365x8", "daily", 90),
                             ("par-d12-all", "daily", 1095), ("par-h288-all", "hourly", 168),
                             ("par-h288-all", "hourly", 0)):
        spec = S.parse_model(name)
        run = tmp_path / f"run_{spec.safe}_{steps}"
        run.mkdir()
        with (run / "config.yml").open("w") as fp:
            YAML().dump(R.expected_config(spec, 111, cfg, tmp_path, 413), fp)
        details = {"kind": "warmup", "steps": steps, "resolution": res,
                   "segment": S.warmup_segment(steps, res, cfg)}
        c = Config(run / "config.yml")
        c.update_config(R.derived_updates(run, details, cfg, tmp_path, tmp_path / "evals" / "x" / spec.safe))
        validate_persistent_config(c)
        assert c.eval_warmup_steps == steps
        assert c.eval_warmup_from_preceding_period == (steps > 0)



def test_the_one_day_config_differs_from_the_full_one_only_in_size():
    """Same data, split, model settings, statistics and synthetic test as the full study; smaller basin set, seeds and
    lists."""
    full, small = S.load_config(), S.load_config(ONE_DAY)
    for key in ("periods", "resolutions", "basin_groups", "figures"):
        assert small[key] == full[key], key
    for key in set(full["model"]) - {"validate_n_random_basins"}:
        assert small["model"][key] == full["model"][key], key
    assert {k: v for k, v in small["statistics"].items() if k != "reference"} == \
        {k: v for k, v in full["statistics"].items() if k != "reference"}
    assert small["tests"]["synthetic_memory"] == {**full["tests"]["synthetic_memory"], "priority": 1}
    assert small["seeds"] == full["seeds"][:3]
    assert small["data"]["n_basins"] == 40 and small["data"]["n_ungauged_basins"] == 10


def test_stratified_basin_selection(tmp_path):
    """n_basins spread over the range of stratify_by; the held-out basins spread the same way; reproducible."""
    import copy
    cfg = S.load_config(ONE_DAY, smoke=True)               # the repository's 4-basin test data
    assert cfg["data"]["n_basins"] == 4 and cfg["data"]["stratify_by"] == "baseflow_index"
    train, held = S.set_basins(cfg, tmp_path / "a")
    assert len(train) == 2 and len(held) == 2 and not set(train) & set(held)
    assert (tmp_path / "a" / "basin_lists" / "subset.txt").read_text().startswith("4 basins, one random basin")
    assert S.set_basins(copy.deepcopy(cfg), tmp_path / "b") == (train, held)


def test_sampler_state_age_for_several_basin_counts():
    import cp_results as R
    cfg = S.load_config(ONE_DAY)

    class Ctx:
        pass
    ctx = Ctx()
    ctx.cfg, ctx.n_train = cfg, 30
    df = R.sampler_state_age(ctx)
    assert sorted(df["n_train"].unique()) == [30, 413]
    hom = df[df["strategy"] == "homogeneous"].set_index("n_train")["mean"]
    assert hom[413] > 5 * hom[30]                          # the homogeneous state age grows with the basins
    par_all = df[(df["strategy"] == "parallel") & (df["basins_per_batch"] == df["n_train"])]
    assert (par_all["mean"] == 1).all()                    # every basin in every batch: age 1 at any scale



def test_one_day_main_comparison_uses_matched_lengths():
    """Every persistent model of the main comparison has the FSSTS-LSTM input window as its segment and one segment
    per batch, so all main models backpropagate over the same gradient depth."""
    cfg = S.load_config(ONE_DAY)
    for res, models in cfg["main_models"].items():
        specs = [S.parse_model(m) for m in models]
        window = {s.length for s in specs if s.strategy == "fssts"}
        assert len(window) == 1
        persistent = [s for s in specs if s.persistent]
        assert {s.strategy for s in persistent} == {"homogeneous", "parallel"}
        for s in persistent:
            assert s.length in window and s.depth_days() == specs[0].depth_days(), s.id
        assert cfg["statistics"]["reference"][res] in models



@pytest.mark.parametrize("name, factor, upd", [("fssts-d365+lrx3", 3.0, 0), ("homog-d365x1+lrd3", 1 / 3, 0),
                                               ("par-d365-all+upd10", 1.0, 10), ("par-d365-32+lrx3+upd5", 3.0, 5)])
def test_learning_rate_and_update_options(name, factor, upd):
    spec = S.parse_model(name)
    assert spec.lr_factor == pytest.approx(factor) and spec.upd == upd
    assert S.parse_model(spec.id) == spec and spec.base == S.parse_model(name.split("+")[0])
    cfg = S.load_config(REGIMES)
    nh = S.nh_config(spec, 111, cfg, 205)
    base = S.nh_config(spec.base, 111, cfg, 205)
    if upd:
        assert nh["epochs"] * S.updates_per_epoch(spec, cfg, 205) >= upd * 1000 > \
            (nh["epochs"] - 1) * S.updates_per_epoch(spec, cfg, 205)
    else:
        assert nh["epochs"] == base["epochs"]
        assert all(nh["learning_rate"][k] == pytest.approx(v * factor) for k, v in base["learning_rate"].items())


def test_tuning_gives_every_strategy_the_same_budget_and_a_validation_evaluation():
    cfg = S.load_config(REGIMES)
    plan = S.build_plan(cfg, names=["tuning"])
    specs = S.test_models(cfg, "tuning", ["daily"])
    counts = {}
    for s in specs:
        counts[s.strategy] = counts.get(s.strategy, 0) + 1
    assert len(set(counts.values())) == 1 and set(counts) == {"fssts", "homogeneous", "parallel"}
    for s in specs:
        for seed in S.seeds_of(cfg, cfg["tests"]["tuning"]):
            assert plan.evals[("validation", s.id, seed)]["kind"] == "validation"
    # each strategy's default is among its variants, so the tuned choice can only match or beat it on validation
    main = {S.parse_model(m).strategy: S.parse_model(m) for m in cfg["main_models"]["daily"]}
    for strategy in counts:
        assert main[strategy] in specs


def test_memory_index_recovers_a_linear_reservoir():
    """memory_days of a linear reservoir driven by random rain is its residence time. From 13 years one basin's
    estimate scatters (about +-20 % at 40 days: few independent memory spells), so the mean of 6 basins is checked;
    a seasonal cycle alone must not count as memory."""
    import numpy as np
    import pandas as pd
    days = pd.date_range("1990-10-01", "2003-09-30", freq="D")
    for tau, tol in ((5.0, 0.15), (40.0, 0.2)):
        estimates = []
        for seed in range(6):
            rng = np.random.default_rng(seed)
            x = np.zeros(len(days))
            for i in range(1, len(days)):
                x[i] = np.exp(-1 / tau) * x[i - 1] + rng.normal()
            q = 40 + x + 4 * np.sin(2 * np.pi * days.day_of_year / 365.25)
            hourly = pd.Series(np.repeat(q, 24), index=pd.date_range(days[0], periods=24 * len(days), freq="h"))
            estimates.append(S.memory_of(hourly)["memory_days"])
        assert np.mean(estimates) == pytest.approx(tau, rel=tol), (tau, estimates)
        if tau == 5.0:
            assert max(estimates) < 1.2 * tau


def test_percentile_bounds():
    import numpy as np
    v = np.arange(101, dtype=float)
    assert S._threshold("p80", v) == pytest.approx(80) and S._threshold(0.3, v) == 0.3 and S._threshold(None, v) is None
    with pytest.raises(SystemExit):
        S._threshold("80%", v)


def test_regime_selection_on_the_test_data(tmp_path):
    cfg = S.load_config(REGIMES, smoke=True)
    train, held = S.set_basins(cfg, tmp_path)
    assert len(train) == 2 and len(held) == 2 and not set(train) & set(held)
    regimes = S.regimes_of(tmp_path)
    assert set(regimes) == set(train) | set(held)
    assert sorted(regimes.values()) == ["longer_memory", "longer_memory", "shorter_memory", "shorter_memory"]
    import pandas as pd
    df = pd.read_csv(tmp_path / "basin_lists" / "regimes.csv", dtype={"basin": str}).set_index("basin")
    longer = df[df["regime"] == "longer_memory"]["memory_days"]
    shorter = df[df["regime"] == "shorter_memory"]["memory_days"]
    assert longer.min() >= shorter.max()
    # the memory index uses the training period only, and is cached
    assert S.memory_index_file(tmp_path, cfg).is_file()
    assert S.planned_basin_counts(S.load_config(REGIMES)) == (205, 48)
    # lists drawn under other selection rules are refused, not silently reused
    S.set_basins(cfg, tmp_path)                                               # same rules: reused
    changed = S.load_config(REGIMES, smoke=True)
    changed["data"]["regimes"]["groups"][0]["basins"] = 1
    with pytest.raises(SystemExit, match="differs"):
        S.set_basins(changed, tmp_path)


def test_listed_members_form_their_own_group(tmp_path):
    cfg = S.load_config(REGIMES, smoke=True)
    cfg["data"]["regimes"]["groups"] = [
        {"name": "listed", "members": ["01022500"], "basins": 1, "ungauged": 0},
        {"name": "rest", "basins": 3, "ungauged": 2}]
    train, held = S.set_basins(cfg, tmp_path)
    regimes = S.regimes_of(tmp_path)
    assert regimes["01022500"] == "listed" and "01022500" in train
    assert len(held) == 2 and sum(r == "rest" for r in regimes.values()) == 3


def test_figures_redraw_from_the_saved_figure_data(tmp_path):
    """The figure data round-trips through its file, and a figure is drawn from it with no text on the data."""
    import numpy as np
    import pandas as pd
    import cp_figures as F
    rng = np.random.default_rng(0)
    rows = [{"resolution": "daily", "tag": t, "model": m, "basin": f"{b:08d}", "NSE": 1 - (1 - med) * rng.lognormal(0, .5)}
            for t in ("gauged", "ungauged") for m, med in (("par-d365-all", .7), ("homog-d365x1", .75), ("fssts-d365", .73))
            for b in range(60)]
    res = {"main": {"per_basin": pd.DataFrame(rows)}}
    cfg = S.load_config(S.DEFAULT_CONFIG)
    cfg["figures"]["formats"] = ["png"]
    ctx = F.FigureContext(cfg, tmp_path, n_train=60, n_held=60)
    path = ctx.dump(res)
    ctx2, res2 = F.FigureContext.load(path)
    assert ctx2.n_train == 60 and res2["main"]["per_basin"].shape == res["main"]["per_basin"].shape
    out = F.make_figures(ctx2, res2)
    assert any(p.name == "fig02_main_comparison_cdf.png" for p in out)
    assert not [n for n in ctx2.notes if n.startswith("figure ")], ctx2.notes
    assert "fig02_main_comparison_cdf" in (tmp_path / "figures" / "CAPTIONS.md").read_text()


# ----------------------------------------------------------------------------------------------------------------------
# Journal of Hydrology revision (combined_paper_jhydrol.yml)
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, ep, frac", [("fssts-h4320+ep3", 3, 100), ("fssts-d365+frac10", 0, 10),
                                            ("fssts-d365+lrx3+ep5", 5, 100)])
def test_epoch_and_sample_fraction_options(name, ep, frac):
    spec = S.parse_model(name)
    assert (spec.ep, spec.frac) == (ep, frac) and S.parse_model(spec.id) == spec
    assert spec.base == S.parse_model(name.split("+")[0])
    cfg = S.load_config(JHYDROL)
    nh = S.nh_config(spec, 111, cfg, 413)
    assert nh["epochs"] == (ep or 30)
    lr = nh["learning_rate"]
    assert sorted(lr) == sorted(set(lr)) and max(lr) < nh["epochs"] and lr[0] > min(lr.values())
    assert nh.get("train_sample_fraction", 1.0) == pytest.approx(frac / 100)
    with pytest.raises(ValueError):
        S.parse_model("homog-d365x1+frac10")        # persistent models use every segment once
    with pytest.raises(ValueError):
        S.parse_model("fssts-d365+ep3+upd5")


def test_short_schedules_keep_every_stage_of_the_learning_rate():
    lr = {0: 1.0e-3, 12: 1.0e-4, 15: 7.0e-5}
    assert S.lr_schedule(lr, 30, 30) == lr
    assert S.lr_schedule(lr, 60, 30) == {0: 1.0e-3, 24: 1.0e-4, 30: 7.0e-5}        # as before (min_updates)
    for e in (3, 5, 10):
        out = S.lr_schedule(lr, e, 30)
        assert list(out.values()) == [1.0e-3, 1.0e-4, 7.0e-5] and max(out) < e
    assert S.lr_schedule(lr, 1, 30) == {0: 1.0e-3}


def test_matched_updates_of_the_snow_diagnosis():
    """+upd496 gives every variant of the 2 x 2 snow test at least the updates of the main homogeneous model."""
    cfg = S.load_config(JHYDROL)
    base = S.parse_model("homog-h4320x1")
    target = S.epochs_of(base, cfg, 413) * S.updates_per_epoch(base, cfg, 413)
    assert target <= 496_000
    for name in ("homog-h4320x2+upd496", "par-h4320-8+upd496", "par-h8640-8+upd496"):
        spec = S.parse_model(name)
        total = S.epochs_of(spec, cfg, 413) * S.updates_per_epoch(spec, cfg, 413)
        assert target <= total < target * 1.02, (name, total, target)
        assert spec.depth_days() in (180.0, 360.0)
    assert S.parse_model("homog-h4320x2").depth_days() == S.parse_model("par-h8640-8").depth_days() == 360.0


def test_held_out_basins_are_shared_by_group_size():
    shares = S.share_held_out({"a": 10, "b": 30, "c": 60, "d": 1}, 20)
    assert sum(shares.values()) == 20 and shares["d"] == 0 and shares["c"] == 12 and shares["b"] == 6
    assert S.planned_basin_counts(S.load_config(JHYDROL)) == (413, 103)


def test_every_basin_drawn_with_a_group_for_basins_without_signatures(tmp_path):
    cfg = S.load_config(REGIMES, smoke=True)
    cfg["data"]["regimes"] = {"stratify_by": "memory_days", "held_out_total": 1, "incomplete_group": "unclassified",
                              "groups": [{"name": "longer", "where": {"memory_days": ["p50", None]}, "basins": "all"},
                                         {"name": "rest", "basins": "all"}]}
    train, held = S.set_basins(cfg, tmp_path)
    assert len(train) + len(held) == 4 and len(held) == 1
    assert set(S.regimes_of(tmp_path).values()) <= {"longer", "rest", "unclassified"}


def test_per_model_seeds_and_gauged_impulse():
    cfg = S.load_config(JHYDROL)
    plan = S.build_plan(cfg, names=["memory_horizon", "depth_and_carry"])
    seeds = sorted(seed for (m, seed) in plan.trainings if m == "fssts-h8760")
    assert seeds == list(cfg["seeds"][:3])
    tags = {tag for (tag, m, seed) in plan.evals if m == "homog-h4320x1"}
    assert {"impulse", "impulse_gauged"} <= tags
    assert plan.evals[("impulse_gauged", "homog-h4320x1", 555)]["basins"] == "gauged"


def test_synthetic_snow_and_probe_jobs():
    cfg = S.load_config(JHYDROL)
    plan = S.build_plan(cfg, names=["synthetic_snow", "swe_probe"])
    kinds = [j["kind"] for j in plan.special]
    assert kinds.count("synthetic_data") == 1 and "swe_probe" in kinds
    runs = [j for j in plan.special if j["kind"] == "synthetic_run"]
    t = cfg["tests"]["synthetic_snow"]
    assert len(runs) == len(t["cold_offsets"]) * len(t["models"]) * t["seeds"]
    assert all(j["after"] == "synthetic_snow_data" and j["test"] == "synthetic_snow" for j in runs)
    probes = [j for j in plan.special if j["kind"] == "swe_probe"]
    assert all((j["spec"].id, j["seed"]) in plan.trainings for j in probes)


def test_synthetic_snow_basins_have_the_intended_snow_seasons():
    import numpy as np
    import pandas as pd
    import cp_special as C
    rng = np.random.default_rng(0)
    dates = pd.date_range("1980-01-01", "1999-12-31", freq="D")
    days = {}
    for cold in (0, 8):
        days[cold] = np.median([C.simulate_snow_basin(rng, dates, cold)[4]["snow_days_per_year"] for _ in range(6)])
        f, q, attrs, stores, p = C.simulate_snow_basin(rng, dates, cold)
        assert (stores["swe"][stores.index.month == 9] < 1e-6).mean() > 0.9        # no perennial snow
        assert np.isfinite(q).all() and (q >= 0).all()
    assert days[8] > 150 > days[0]


def test_swe_probe_recovers_a_linear_store():
    import numpy as np
    import pandas as pd
    import cp_special as C
    rng = np.random.default_rng(0)
    days = pd.date_range("2012-10-01", "2018-09-30", freq="D")
    states, truths = [], []
    for _ in range(3):
        swe = np.maximum(0, 100 * np.sin(2 * np.pi * (days.day_of_year - 300) / 365.25)) + rng.normal(0, 2, len(days))
        st = pd.DataFrame(np.column_stack([swe * 0.01 + rng.normal(0, .05, len(days)), rng.normal(size=len(days))]),
                          index=days)
        states.append(st)
        truths.append(swe)
    pooled, per = C.swe_ridge_r2(states, truths, pd.Timestamp("2015-09-30"))
    assert pooled > 0.9 and all(r > 0.9 for r in per)

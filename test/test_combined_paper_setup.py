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
                                 "homog-d12x8+burn1", "fssts-h100", "lstm-d365"])
def test_bad_model_names(bad):
    with pytest.raises(ValueError):
        S.parse_model(bad)


def test_diag_is_not_part_of_the_model():
    assert S.parse_model("par-d12-all+diag") == S.parse_model("par-d12-all")
    assert S.parse_model("par-d12-all+diag").id == "par-d12-all"


def test_the_paper_config_expands_and_every_model_config_is_valid():
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.persistentutils import validate_persistent_config
    cfg = S.load_config()
    plan = S.build_plan(cfg)
    assert set(plan.tests) == set(cfg["tests"])
    for (model_id, seed), entry in plan.trainings.items():
        c = Config(S.nh_config(entry["spec"], seed, cfg, 413, entry["diag"]))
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

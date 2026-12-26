"""Tests of persistent_gap_handling: missing forcing does not reset a basin's (h, c).

'carry' (default): a time step with a missing dynamic input is skipped (state unchanged, no prediction, not scored) and
a basin's cached state is carried across left-out windows of the same training period. 'reset': the original rule
(windows with missing inputs left out, state restarts from zero after a gap).

The unit tests need no hydrological data. The integration tests at the end train and evaluate on a copy of
test/test_data/camels_us with missing forcing written into it. Run from the repository root:
    pytest -q test/test_persistent_gap_handling.py
"""
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neuralhydrology.evaluation import get_tester
from neuralhydrology.modelzoo import get_model
from neuralhydrology.modelzoo.persistentlstm import lstm_skipping_missing_steps
from neuralhydrology.training.basetrainer import BaseTrainer
from neuralhydrology.training.parallel_sampler import ParallelBasinBatchSampler
from neuralhydrology.training.parallelpersistenttrainer import ParallelPersistentTrainer
from neuralhydrology.utils.config import Config
from neuralhydrology.utils.persistentutils import (carry_decision, configured_periods, input_steps_valid,
                                                   mask_targets_at_missing_inputs, merged_periods, period_index,
                                                   validate_persistent_config, window_flags_skipping_missing_inputs)

CFG_FILE = Path(__file__).parent / "test_configs" / "persistent_lstm_for_long_memory_basins.test.yml"
DAY = np.timedelta64(1, "D")
NS_DAY = np.timedelta64(DAY, "ns")
T0 = np.datetime64("2000-01-01", "ns")


def _cfg(**update) -> Config:
    cfg = Config(CFG_FILE)
    cfg.update_config({"hidden_size": 16, "seq_length": 30, "predict_last_n": 30, "seq_stride": 30,
                       "eval_warmup_steps": 30, **update})
    return cfg


def _model(seed: int = 0, **update):
    cfg = _cfg(**update)
    torch.manual_seed(seed)
    return cfg, get_model(cfg).eval()


def _series(cfg, n_rows: int, n_steps: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x_d = {k: torch.randn(n_rows, n_steps, 1, generator=g) for k in cfg.dynamic_inputs}
    x_s = torch.randn(n_rows, len(cfg.static_attributes), generator=g)
    return x_d, x_s


def _knock_out(x_d, row: int, steps, features=None):
    """Missing forcing: set the given features (default: all) of `row` to NaN at `steps`."""
    out = {k: v.clone() for k, v in x_d.items()}
    for k in (features or list(out)):
        out[k][row, list(steps)] = float("nan")
    return out


def _compress(x_d, x_s, row: int, keep: np.ndarray):
    """The row's series with the missing steps removed: what an LSTM that skips them must see."""
    idx = torch.as_tensor(np.flatnonzero(keep))
    return {k: v[row:row + 1, idx] for k, v in x_d.items()}, x_s[row:row + 1]


# ======================================================================================================================
# 1. The model skips missing steps exactly
# ======================================================================================================================
GAP_PATTERNS = {
    "single step": [[57]],
    "5 days": [list(range(40, 45))],
    "10 days": [list(range(100, 110))],
    "several gaps": [[3], list(range(20, 25)), list(range(70, 80)), [150]],
    "long gap": [list(range(30, 150))],
    "gap at the start": [list(range(0, 7))],
    "gap at the end": [list(range(190, 200))],
}


@pytest.mark.parametrize("pattern", list(GAP_PATTERNS))
@pytest.mark.parametrize("only_one_feature", [False, True])
def test_model_equals_lstm_run_on_valid_steps_only(pattern, only_one_feature):
    """Each row is computed exactly like an LSTM that never sees its missing steps; the output there is NaN."""
    cfg, model = _model()
    n_steps = 200
    x_d, x_s = _series(cfg, 3, n_steps, seed=1)
    feats = [cfg.dynamic_inputs[0]] if only_one_feature else None
    steps = [s for gap in GAP_PATTERNS[pattern] for s in gap]
    x_gap = _knock_out(x_d, 1, steps, feats)  # row 1 has the gaps, rows 0 and 2 are complete
    h0 = torch.randn(1, 3, cfg.hidden_size), torch.randn(1, 3, cfg.hidden_size)
    with torch.no_grad():
        out = model({"x_d": x_gap, "x_s": x_s}, hidden_state=h0)
        keep = np.ones(n_steps, dtype=bool)
        keep[steps] = False
        assert np.array_equal(out["input_valid"][1].numpy(), keep)
        assert bool(out["input_valid"][[0, 2]].all())
        assert torch.isnan(out["y_hat"][1, ~torch.as_tensor(keep)]).all()
        xs, ss = _compress(x_gap, x_s, 1, keep)
        ref = model({"x_d": xs, "x_s": ss}, hidden_state=(h0[0][:, 1:2], h0[1][:, 1:2]))
        torch.testing.assert_close(out["y_hat"][1, torch.as_tensor(keep)], ref["y_hat"][0], rtol=0, atol=1e-6)
        torch.testing.assert_close(out["hidden_state"][0][:, 1], ref["hidden_state"][0][:, 0], rtol=0, atol=1e-6)
        torch.testing.assert_close(out["hidden_state"][1][:, 1], ref["hidden_state"][1][:, 0], rtol=0, atol=1e-6)
        # the complete rows are unaffected by row 1's gaps
        full = model({"x_d": x_d, "x_s": x_s}, hidden_state=h0)
        torch.testing.assert_close(out["y_hat"][[0, 2]], full["y_hat"][[0, 2]], rtol=0, atol=1e-6)


@pytest.mark.parametrize("gap_len", [1, 5, 10, 60])
def test_state_after_gap_is_last_valid_state(gap_len):
    """Steps 0-99 valid, 100..100+gap-1 missing, then valid again: the state that enters the first step after the gap is
    exactly the state after step 99, and that step's output is the LSTM step from that state."""
    cfg, model = _model()
    first_missing, n_steps = 100, 100 + gap_len + 50
    x_d, x_s = _series(cfg, 1, n_steps, seed=2)
    x_gap = _knock_out(x_d, 0, range(first_missing, first_missing + gap_len))
    with torch.no_grad():
        upto_gap = model({"x_d": {k: v[:, :first_missing] for k, v in x_gap.items()}, "x_s": x_s})["hidden_state"]
        through_gap = model({"x_d": {k: v[:, :first_missing + gap_len] for k, v in x_gap.items()},
                             "x_s": x_s})["hidden_state"]
        # the state is unchanged during the missing period
        assert torch.equal(through_gap[0], upto_gap[0]) and torch.equal(through_gap[1], upto_gap[1])
        whole = model({"x_d": x_gap, "x_s": x_s})
        resumed = model({"x_d": {k: v[:, first_missing + gap_len:] for k, v in x_gap.items()}, "x_s": x_s},
                        hidden_state=upto_gap)
        after = slice(first_missing + gap_len, n_steps)
        # same LSTM steps from the same state; only the head's matrix product runs on tensors of another length, which
        # can change the last bit of float32 rounding
        diff = (whole["y_hat"][:, after] - resumed["y_hat"]).abs().max().item()
        print(f"gap {gap_len}: max |difference| after the gap = {diff:.3g}")
        assert diff <= 1e-6
        torch.testing.assert_close(whole["hidden_state"][0], resumed["hidden_state"][0], rtol=0, atol=1e-6)
        torch.testing.assert_close(whole["hidden_state"][1], resumed["hidden_state"][1], rtol=0, atol=1e-6)


def test_complete_batch_takes_the_original_path():
    """Without missing inputs, 'carry' and 'reset' run the identical computation (bit for bit)."""
    cfg_c, model_c = _model(seed=3)
    cfg_r, model_r = _model(seed=3, persistent_gap_handling="reset")
    x_d, x_s = _series(cfg_c, 4, 90, seed=4)
    h0 = torch.randn(1, 4, cfg_c.hidden_size), torch.randn(1, 4, cfg_c.hidden_size)
    with torch.no_grad():
        a = model_c({"x_d": x_d, "x_s": x_s}, hidden_state=h0)
        b = model_r({"x_d": x_d, "x_s": x_s}, hidden_state=h0)
    assert "input_valid" not in a
    assert torch.equal(a["y_hat"], b["y_hat"])
    assert torch.equal(a["hidden_state"][0], b["hidden_state"][0])
    assert torch.equal(a["hidden_state"][1], b["hidden_state"][1])


def test_reset_mode_model_does_not_skip():
    """'reset' keeps the original model: a NaN input propagates (the trainers never feed one in reset mode)."""
    cfg, model = _model(persistent_gap_handling="reset")
    x_d, x_s = _series(cfg, 1, 40)
    with torch.no_grad():
        out = model({"x_d": _knock_out(x_d, 0, [10]), "x_s": x_s})
    assert "input_valid" not in out
    assert torch.isnan(out["y_hat"][0, 10:]).all()


def test_rows_with_different_gaps_are_independent():
    """Rows with different missing patterns in one batch give the same results as each row on its own."""
    cfg, model = _model()
    n_steps = 120
    x_d, x_s = _series(cfg, 4, n_steps, seed=5)
    gaps = {0: [5, 6, 7], 1: list(range(30, 70)), 2: [], 3: [0, 1, 119]}
    for row, steps in gaps.items():
        if steps:
            x_d = _knock_out(x_d, row, steps)
    with torch.no_grad():
        batch = model({"x_d": x_d, "x_s": x_s})
        for row in gaps:
            alone = model({"x_d": {k: v[row:row + 1] for k, v in x_d.items()}, "x_s": x_s[row:row + 1]})
            torch.testing.assert_close(batch["y_hat"][row:row + 1], alone["y_hat"], rtol=0, atol=1e-6,
                                       equal_nan=True)
            torch.testing.assert_close(batch["hidden_state"][0][:, row], alone["hidden_state"][0][:, 0], rtol=0,
                                       atol=1e-6)


def test_all_missing_window_leaves_state_unchanged():
    cfg, model = _model()
    x_d, x_s = _series(cfg, 2, 30)
    x_d = _knock_out(x_d, 0, range(30))
    h0 = torch.randn(1, 2, cfg.hidden_size), torch.randn(1, 2, cfg.hidden_size)
    with torch.no_grad():
        out = model({"x_d": x_d, "x_s": x_s}, hidden_state=h0)
    assert torch.equal(out["hidden_state"][0][:, 0], h0[0][:, 0])
    assert torch.equal(out["hidden_state"][1][:, 0], h0[1][:, 0])
    assert torch.isnan(out["y_hat"][0]).all() and torch.isfinite(out["y_hat"][1]).all()


def test_no_nan_reaches_state_or_gradients():
    """Missing inputs never put NaN into (h, c), and the masked loss gives finite gradients for every parameter."""
    cfg, model = _model()
    model.train()
    x_d, x_s = _series(cfg, 3, 60, seed=6)
    x_d = _knock_out(x_d, 0, range(10, 25))
    x_d = _knock_out(x_d, 2, [0, 59], features=[cfg.dynamic_inputs[1]])
    out = model({"x_d": x_d, "x_s": x_s})
    assert all(torch.isfinite(t).all() for t in out["hidden_state"])
    y = torch.randn(3, 60, 1)
    data = {"y": y}
    n_masked = mask_targets_at_missing_inputs(data, out["input_valid"])
    assert n_masked == 15 + 2
    mask = ~torch.isnan(data["y"])
    loss = ((out["y_hat"][mask] - data["y"][mask]) ** 2).mean()
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_gradient_flows_across_a_gap_within_a_window():
    """Within one window, the outputs after a gap still depend on the inputs before it (the state is kept, not cut)."""
    cfg, model = _model()
    x_d, x_s = _series(cfg, 1, 60, seed=7)
    x_d = _knock_out(x_d, 0, range(20, 30))
    leaf = {k: v.clone().requires_grad_(True) for k, v in x_d.items()}
    out = model({"x_d": leaf, "x_s": x_s})
    out["y_hat"][0, 40:].sum().backward()
    grad = leaf[cfg.dynamic_inputs[0]].grad[0, :, 0]
    assert grad[:20].abs().sum() > 0          # inputs before the gap influence outputs after it
    assert torch.all(grad[20:30] == 0)        # missing steps contribute nothing
    assert torch.all(torch.isfinite(grad))


def test_lstm_helper_with_given_state_matches_compressed_run():
    torch.manual_seed(8)
    lstm = torch.nn.LSTM(3, 5)
    x = torch.randn(50, 2, 3)
    valid = torch.ones(50, 2, dtype=torch.bool)
    valid[10:15, 0] = False
    valid[0:3, 1] = False
    h0 = torch.randn(1, 2, 5), torch.randn(1, 2, 5)
    with torch.no_grad():
        out, (h, c) = lstm_skipping_missing_steps(lstm, x, valid, h0)
        for row in range(2):
            keep = valid[:, row]
            ref, (hr, cr) = lstm(x[keep, row:row + 1], (h0[0][:, row:row + 1], h0[1][:, row:row + 1]))
            torch.testing.assert_close(out[keep, row], ref[:, 0], rtol=0, atol=1e-6)
            torch.testing.assert_close(h[:, row], hr[:, 0], rtol=0, atol=1e-6)
            torch.testing.assert_close(c[:, row], cr[:, 0], rtol=0, atol=1e-6)


# ======================================================================================================================
# 2. Window selection and the carry rule
# ======================================================================================================================
def test_window_flags_keep_partly_missing_windows():
    L = 5
    step_valid = np.ones(20, dtype=bool)
    step_valid[6] = False             # window 1 (steps 5-9) partly missing -> kept
    step_valid[10:15] = False         # window 2 (steps 10-14) fully missing -> left out
    flags = window_flags_skipping_missing_inputs(step_valid, np.zeros(20, dtype=int), L)
    assert flags[[4, 9, 14, 19]].tolist() == [True, True, False, True]
    assert not flags[:4].any()        # not enough history


def test_window_flags_never_span_two_periods():
    L = 5
    period = np.array([0] * 8 + [-1] * 3 + [1] * 9)   # two periods with a gap between them
    flags = window_flags_skipping_missing_inputs(np.ones(20, dtype=bool), period, L)
    ends = np.flatnonzero(flags)
    for end in ends:
        assert len(set(period[end - L + 1:end + 1])) == 1 and period[end] >= 0


def test_merged_periods_and_index():
    periods = merged_periods(["2000-01-01", "2000-03-01", "2000-01-20"], ["2000-01-31", "2000-04-30", "2000-02-29"],
                             NS_DAY)
    # 01-01..01-31 and 01-20..02-29 overlap, 03-01 starts one day after 02-29 -> all three merge into one period
    assert periods == [(np.datetime64("2000-01-01", "ns"), np.datetime64("2000-04-30", "ns"))]
    periods = merged_periods(["2000-01-01", "2000-06-01"], ["2000-01-31", "2000-06-30"], NS_DAY)
    assert len(periods) == 2
    idx = period_index(periods, np.array(["1999-12-31", "2000-01-15", "2000-03-01", "2000-06-30"],
                                         dtype="datetime64[ns]"))
    assert idx.tolist() == [-1, 0, -1, 1]


def test_configured_periods_cover_the_whole_last_day_of_hourly_data():
    """BaseDataset loads a period up to 23:59:59 of its end date, so the hours of the last day belong to the period:
    with complete hourly data, 'carry' keeps the same training windows as 'reset' (and v2), also the window that ends
    on the last day."""
    hour = np.timedelta64(1, "h").astype("timedelta64[ns]")
    periods = configured_periods(["2000-11-01"], ["2000-11-05"], hour)
    dates = np.arange(np.datetime64("2000-11-01T00", "ns"), np.datetime64("2000-11-06T00", "ns"), hour)
    assert period_index(periods, np.array(["2000-11-05T00", "2000-11-05T23", "2000-11-06T00"],
                                          dtype="datetime64[ns]")).tolist() == [0, 0, -1]
    flags = window_flags_skipping_missing_inputs(np.ones(len(dates), bool), period_index(periods, dates), 24)
    assert flags[-1] and np.flatnonzero(flags[23::24]).size == 5      # all five daily windows, the last one too
    # touching periods (the next starts the day after the previous ends) form one continuous period, hourly or daily
    assert len(configured_periods(["2000-01-01", "2000-02-01"], ["2000-01-31", "2000-02-29"], hour)) == 1
    assert len(configured_periods(["2000-01-01", "2000-02-01"], ["2000-01-31", "2000-02-29"], NS_DAY)) == 1
    # daily data: unchanged (the last day is one step at 00:00)
    daily = configured_periods(["2000-01-01"], ["2000-01-31"], NS_DAY)
    assert period_index(daily, np.array(["2000-01-31", "2000-02-01"], dtype="datetime64[ns]")).tolist() == [0, -1]


def _carry(mode, has, end, end_period, start, start_period):
    return carry_decision(mode, np.array(has), np.array(end, dtype="datetime64[ns]"), np.array(end_period),
                          np.array(start, dtype="datetime64[ns]"), np.array(start_period), NS_DAY)


def test_carry_decision_rules():
    nat = np.datetime64("NaT", "ns")
    ends = ["2000-01-30", "2000-01-30", "2000-01-30", nat]
    starts = ["2000-01-31", "2000-03-31", "2000-03-31", "2000-01-01"]
    # row 0 contiguous, row 1 after a gap, row 2 after a gap in another period, row 3 no state
    carry, counts = _carry("carry", [True, True, True, False], ends, [0, 0, 0, -1], starts, [0, 0, 1, 0])
    assert carry.tolist() == [True, True, False, False]
    assert counts == {"gap_resets": 0, "gaps_bridged": 1, "period_resets": 1}
    carry, counts = _carry("reset", [True, True, True, False], ends, [0, 0, 0, -1], starts, [0, 0, 1, 0])
    assert carry.tolist() == [True, False, False, False]
    assert counts["gap_resets"] == 2


@pytest.mark.parametrize("start", ["2000-01-30", "2000-01-10"])
def test_state_is_never_carried_backwards(start):
    with pytest.raises(RuntimeError, match="chronological"):
        _carry("carry", [True], ["2000-01-30"], [0], [start], [0])


def test_input_steps_valid_and_target_masking():
    x_d = {"a": torch.ones(2, 4, 1), "b": torch.ones(2, 4, 1)}
    x_d["a"][0, 1] = float("nan")
    x_d["b"][1, 3] = float("inf")
    valid = input_steps_valid({"x_d": x_d})
    assert valid.tolist() == [[True, False, True, True], [True, True, True, False]]
    data = {"y": torch.zeros(2, 4, 1), "x_s": torch.zeros(2, 3)}
    assert mask_targets_at_missing_inputs(data, valid) == 2
    assert torch.isnan(data["y"][0, 1]).all() and torch.isnan(data["y"][1, 3]).all()
    assert torch.isfinite(data["y"]).sum() == 6
    assert mask_targets_at_missing_inputs(data, None) == 0


@pytest.mark.parametrize("value, ok", [("carry", True), ("reset", True), ("CARRY", True), ("bridge", False)])
def test_config_value_is_checked(value, ok):
    cfg = _cfg(persistent_gap_handling=value)
    if ok:
        validate_persistent_config(cfg)
        assert cfg.persistent_gap_handling == value.lower()
    else:
        with pytest.raises(ValueError):
            validate_persistent_config(cfg)


def test_default_is_carry():
    assert _cfg().persistent_gap_handling == "carry"


# ======================================================================================================================
# 3. Parallel strategy: basin-indexed cache with gaps, changing batch composition
# ======================================================================================================================
def _state_trainer(n_basins: int, mode: str = "carry") -> ParallelPersistentTrainer:
    trainer = ParallelPersistentTrainer.__new__(ParallelPersistentTrainer)
    trainer._n_state_slots = n_basins
    trainer._persistent_time_step = NS_DAY
    trainer._gap_mode = mode
    trainer._basin_periods = {}
    trainer._reset_state_cache()
    return trainer


@pytest.mark.parametrize("fill", [False, True])
@pytest.mark.parametrize("seed", [0, 1])
def test_parallel_training_pass_equals_each_basins_own_run_skipping_missing_data(fill, seed):
    """Basins with different missing-data patterns (missing steps inside windows, fully missing windows, late starts,
    different lengths) trained in shuffled multi-basin batches: every basin's outputs equal one uninterrupted run of
    that basin over its valid steps only. This checks the cache mapping, the chronological order and the carry across
    left-out windows at once."""
    cfg, model = _model(seed=seed, seq_length=10, predict_last_n=10, seq_stride=10)
    L, n_basins, n_levels = 10, 5, 12
    x_d, x_s = _series(cfg, n_basins, n_levels * L, seed=10 + seed)
    rng = np.random.default_rng(seed)
    missing = {0: [], 1: [33], 2: list(range(41, 47)), 3: list(range(20, 60)), 4: list(range(5, 15)) + [99]}
    first_level = {0: 0, 1: 0, 2: 3, 3: 0, 4: 0}
    last_level = {0: n_levels, 1: 7, 2: n_levels, 3: n_levels, 4: n_levels}
    for b, steps in missing.items():
        if steps:
            x_d = _knock_out(x_d, b, steps)
    valid = torch.stack([torch.isfinite(v[..., 0]) for v in x_d.values()]).all(0).numpy()  # [basins, T]

    # the training windows of each basin: on the grid, between its first and last level, with >= 1 valid step
    items, where, idx = {}, {}, 0
    for b in range(n_basins):
        for k in range(first_level[b], last_level[b]):
            if valid[b, k * L:(k + 1) * L].any():
                start = T0 + k * L * NS_DAY
                items.setdefault(b, []).append((idx, start, start + (L - 1) * NS_DAY))
                where[idx] = (b, k)
                idx += 1
    sampler = ParallelBasinBatchSampler(items, n_basins_per_batch=3, step=NS_DAY, fill_partial_batches=fill,
                                        seed=seed)
    sampler.set_epoch(int(rng.integers(0, 5)))
    trainer = _state_trainer(n_basins)
    out = torch.full((n_basins, n_levels * L, 1), float("nan"))
    with torch.no_grad():
        for batch in sampler:
            rows = [where[i] for i in batch]
            ids = np.array([b for b, _ in rows])
            batch_x = {f: torch.stack([v[b, k * L:(k + 1) * L] for b, k in rows]) for f, v in x_d.items()}
            first = np.array([T0 + k * L * NS_DAY for _, k in rows])
            hidden, _ = trainer._gather_states(ids, first, ablate=False)
            pred = model({"x_d": batch_x, "x_s": x_s[ids]}, hidden_state=hidden)
            assert all(torch.isfinite(t).all() for t in pred["hidden_state"])
            trainer._store_states(ids, first + (L - 1) * NS_DAY, pred["hidden_state"])
            for r, (b, k) in enumerate(rows):
                out[b, k * L:(k + 1) * L] = pred["y_hat"][r]
        for b in range(n_basins):
            span = slice(first_level[b] * L, last_level[b] * L)
            keep = valid[b, span]
            xs = {f: v[b:b + 1, span][:, torch.as_tensor(keep)] for f, v in x_d.items()}
            ref = model({"x_d": xs, "x_s": x_s[b:b + 1]})["y_hat"][0]
            got = out[b, span][torch.as_tensor(keep)]
            torch.testing.assert_close(got, ref, rtol=0, atol=1e-5)
            assert torch.isnan(out[b, span][torch.as_tensor(~keep)]).all()


def test_parallel_reset_mode_restarts_after_left_out_window():
    """'reset' (original): after a fully missing window the basin starts from zero; 'carry' keeps the state."""
    for mode, expect_carry in (("reset", False), ("carry", True)):
        trainer = _state_trainer(2, mode)
        h = torch.ones(1, 2, 4)
        last = np.array([T0 + 9 * NS_DAY] * 2)
        trainer._store_states(np.array([0, 1]), last, (h, 2 * h))
        # basin 0 continues directly, basin 1 skips a 10-day window
        first = np.array([T0 + 10 * NS_DAY, T0 + 20 * NS_DAY])
        (h0, c0), counts = trainer._gather_states(np.array([0, 1]), first, ablate=False)
        assert h0[0, 0, 0] == 1.0
        assert (h0[0, 1, 0] == 1.0) == expect_carry and (c0[0, 1, 0] == 2.0) == expect_carry


def test_parallel_period_boundary_resets_only_that_basin():
    trainer = _state_trainer(2)
    trainer._store_states(np.array([0, 1]), np.array([T0 + 9 * NS_DAY] * 2), (torch.ones(1, 2, 4),) * 2,
                          periods=np.array([0, 0]))
    (h0, _), counts = trainer._gather_states(np.array([0, 1]), np.array([T0 + 40 * NS_DAY] * 2), ablate=False,
                                             periods=np.array([0, 1]))
    assert h0[0, :, 0].tolist() == [1.0, 0.0]
    assert counts == {"gap_resets": 0, "gaps_bridged": 1, "period_resets": 1}


def test_parallel_epoch_start_empties_cache():
    trainer = _state_trainer(2)
    trainer._store_states(np.array([0, 1]), np.array([T0 + 9 * NS_DAY] * 2), (torch.ones(1, 2, 4),) * 2)
    trainer._reset_state_cache()  # what _train_epoch does first
    hidden, counts = trainer._gather_states(np.array([0, 1]), np.array([T0 + 10 * NS_DAY] * 2), ablate=False)
    assert hidden is None and counts == {"gap_resets": 0, "gaps_bridged": 0, "period_resets": 0}


def test_parallel_backward_reuse_raises():
    trainer = _state_trainer(1)
    trainer._store_states(np.array([0]), np.array([T0 + 19 * NS_DAY]), (torch.ones(1, 1, 4),) * 2)
    with pytest.raises(RuntimeError, match="chronological"):
        trainer._gather_states(np.array([0]), np.array([T0 + 10 * NS_DAY]), ablate=False)


def test_homogeneous_cache_drops_non_finite_state():
    cache, end, period = {}, {}, {}
    h = torch.ones(1, 1, 4)
    h[0, 0, 2] = float("nan")
    dates = np.array([[T0, T0 + NS_DAY]])
    assert BaseTrainer._cache_persistent_state(cache, end, 3, (h, torch.ones(1, 1, 4)), dates, period, 0) == 1
    assert cache[3] is None
    assert BaseTrainer._cache_persistent_state(cache, end, 3, (torch.ones(1, 1, 4),) * 2, dates, period, 0) == 0
    assert not cache[3][0].requires_grad


# ======================================================================================================================
# 4. Integration: train and evaluate on CAMELS test data with missing forcing and missing discharge
# ======================================================================================================================
DATA_DIR = Path(__file__).parent / "test_data" / "camels_us"
BASINS = ["01022500", "01547700", "02064000", "03015500"]

# missing forcing per basin (inclusive date ranges); every listed input is set to NaN on those days
FORCING_GAPS = {
    "01022500": [("2000-03-15", "2000-03-15", ["PRCP(mm/day)"]),        # single day, one input
                 ("2000-06-10", "2000-06-14", None),                      # 5 days
                 ("2001-02-01", "2001-02-10", None)],                     # 10 days
    "01547700": [("2000-08-01", "2000-10-31", None)],                     # 92 days: whole windows left out
    "03015500": [("2001-05-05", "2001-05-07", None), ("2001-05-20", "2001-05-25", ["Tmax(C)"]),
                 ("2002-07-01", "2002-07-10", None)],                     # several gaps, one in the test period
}
# missing discharge with complete forcing: the state must keep updating normally
DISCHARGE_GAPS = {"02064000": [("2000-04-01", "2000-05-15")]}


def _copy_data(dst: Path, with_gaps: bool) -> Path:
    shutil.copytree(DATA_DIR, dst)
    if not with_gaps:
        return dst
    for basin, gaps in FORCING_GAPS.items():
        path = next((dst / "basin_mean_forcing" / "nldas").glob(f"**/{basin}_*forcing_leap.txt"))
        lines = path.read_text().splitlines()
        header = lines[3].split()
        for i in range(4, len(lines)):
            parts = lines[i].split()
            day = np.datetime64(f"{parts[0]}-{parts[1]}-{parts[2]}")
            for start, end, cols in gaps:
                if np.datetime64(start) <= day <= np.datetime64(end):
                    for col in (cols or ["PRCP(mm/day)", "Tmax(C)"]):
                        parts[header.index(col)] = "nan"
            lines[i] = " ".join(parts)
        path.write_text("\n".join(lines) + "\n")
    for basin, gaps in DISCHARGE_GAPS.items():
        path = next((dst / "usgs_streamflow").glob(f"**/{basin}_streamflow_qc.txt"))
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            parts = line.split()
            day = np.datetime64(f"{parts[1]}-{parts[2]}-{parts[3]}")
            if any(np.datetime64(s) <= day <= np.datetime64(e) for s, e in gaps):
                parts[4] = "-999.00"
            lines[i] = " ".join(parts)
        path.write_text("\n".join(lines) + "\n")
    return dst


def _missing_days(basin: str) -> set:
    days = set()
    for start, end, _ in FORCING_GAPS.get(basin, []):
        days.update(pd.date_range(start, end).to_numpy().astype("datetime64[ns]"))
    return days


def _run_cfg(tmp_path: Path, data_dir: Path, strategy: str, mode: str, name: str) -> Config:
    cfg = Config(Path(__file__).parent / "test_configs" / "daily_regression.test.yml")
    tmp_path.mkdir(parents=True, exist_ok=True)
    basin_file = tmp_path / "basins.txt"
    basin_file.write_text("\n".join(BASINS) + "\n")
    cfg.update_config({
        "experiment_name": name, "run_dir": str(tmp_path / "runs"), "data_dir": str(data_dir),
        "dataset": "camels_us", "forcings": "nldas", "dynamic_inputs": ["PRCP(mm/day)", "Tmax(C)"],
        "target_variables": ["QObs(mm/d)"],
        "train_basin_file": str(basin_file), "validation_basin_file": str(basin_file),
        "test_basin_file": str(basin_file),
        "train_start_date": "01/01/2000", "train_end_date": "31/12/2001",
        "validation_start_date": "01/01/2002", "validation_end_date": "31/12/2002",
        "test_start_date": "01/01/2002", "test_end_date": "31/12/2002",
        "model": "persistentlstm", "persistent_state": True, "persistent_gap_handling": mode,
        "training_strategy": strategy, "parallel_persistent_n_basins": 3,
        "seq_length": 30, "predict_last_n": 30, "seq_stride": 30, "non_overlapping_sequences": True,
        "eval_warmup_steps": 30, "eval_warmup_from_preceding_period": True,
        "batch_size": 3, "epochs": 2, "hidden_size": 8, "learning_rate": {0: 1e-3}, "nan_handling_method": "masked",
        "validate_every": 1, "validate_n_random_basins": 4, "metrics": ["NSE"], "log_tensorboard": False,
        "log_n_figures": 0, "num_workers": 0, "device": "cpu", "seed": 7, "save_weights_every": 1,
    })
    return cfg


def _train(cfg: Config, record: list = None):
    trainer_cls = ParallelPersistentTrainer if cfg.parallel_persistent else BaseTrainer
    trainer = trainer_cls(cfg=cfg)
    trainer.initialize_training()
    if record is not None:
        original_forward = trainer.model.forward
        state = {"epoch": 0}
        original_train_epoch = trainer._train_epoch

        def train_epoch(epoch):
            state["epoch"] = epoch
            return original_train_epoch(epoch)

        def forward(data, hidden_state=None):
            out = original_forward(data, hidden_state=hidden_state)
            if trainer.model.training:
                record.append({
                    "epoch": state["epoch"],
                    "basins": data["basin_idx"].reshape(data["basin_idx"].shape[0], -1)[:, 0].tolist(),
                    "dates": np.asarray(data["date"]),
                    "h_in": None if hidden_state is None else tuple(t.detach().clone() for t in hidden_state),
                    "h_out": tuple(t.detach().clone() for t in out["hidden_state"]),
                    "valid": input_steps_valid(data).clone(),
                    "y_hat": out["y_hat"].detach().clone(),
                })
            return out

        trainer.model.forward = forward
        trainer._train_epoch = train_epoch
    trainer.train_and_validate()
    return trainer


def _test_results(cfg: Config, basins=None):
    tester = get_tester(cfg=cfg, run_dir=cfg.run_dir, period="test", init_model=True)
    if basins is not None:
        tester.basins = list(basins)
    return tester.evaluate(epoch=cfg.epochs, save_results=False, metrics=["NSE"])


@pytest.mark.parametrize("strategy", ["homogeneous", "parallel"])
def test_complete_data_carry_equals_reset(tmp_path, strategy):
    """On data without missing forcing, the new default ('carry') reproduces the original strategy ('reset') exactly:
    the same training batches, weights and test predictions."""
    data_dir = _copy_data(tmp_path / "data", with_gaps=False)
    results, weights = {}, {}
    for mode in ("reset", "carry"):
        cfg = _run_cfg(tmp_path / mode, data_dir, strategy, mode, f"{strategy}_{mode}")
        trainer = _train(cfg)
        weights[mode] = {k: v.clone() for k, v in trainer.model.state_dict().items()}
        results[mode] = _test_results(cfg)
    for k in weights["reset"]:
        assert torch.equal(weights["reset"][k], weights["carry"][k]), k
    for basin in BASINS:
        a = results["reset"][basin]["1D"]["xr"]["QObs(mm/d)_sim"].values
        b = results["carry"][basin]["1D"]["xr"]["QObs(mm/d)_sim"].values
        assert np.array_equal(a, b, equal_nan=True), basin


def _check_trace(record, basin_of, mode):
    """Chronological order, state hand-over and no cross-basin or cross-epoch carry in a recorded training pass."""
    last = {}
    for call in record:
        dates = call["dates"]
        for r, b in enumerate(call["basins"]):
            key = (call["epoch"], b)
            row_dates = dates[r] if dates.ndim == 2 and dates.shape[0] == len(call["basins"]) else dates.reshape(-1)
            h_in = None if call["h_in"] is None else (call["h_in"][0][:, r], call["h_in"][1][:, r])
            if key not in last:
                # first window of this basin in this epoch: zero state (epoch boundary, no carry from another basin)
                assert h_in is None or (torch.all(h_in[0] == 0) and torch.all(h_in[1] == 0))
            else:
                prev_end, prev_h = last[key]
                assert row_dates[0] > prev_end                        # never backwards in time
                gap = row_dates[0] != prev_end + NS_DAY
                if mode == "carry" or not gap:
                    # the state entering this window is exactly the one the basin's previous window left
                    assert torch.equal(h_in[0], prev_h[0]) and torch.equal(h_in[1], prev_h[1])
                else:
                    assert h_in is None or (torch.all(h_in[0] == 0) and torch.all(h_in[1] == 0))
            last[key] = (row_dates[-1], (call["h_out"][0][:, r], call["h_out"][1][:, r]))
            assert torch.isfinite(call["h_out"][0][:, r]).all() and torch.isfinite(call["h_out"][1][:, r]).all()
    return last


@pytest.mark.parametrize("strategy", ["homogeneous", "parallel"])
def test_training_with_missing_forcing_carries_states(tmp_path, strategy):
    data_dir = _copy_data(tmp_path / "data", with_gaps=True)
    cfg = _run_cfg(tmp_path / "carry", data_dir, strategy, "carry", f"{strategy}_carry")
    record = []
    _train(cfg, record)
    assert record
    _check_trace(record, None, "carry")

    # missing steps are skipped (NaN prediction exactly there), all other steps predicted
    idx_to_basin = {i: b for i, b in enumerate(BASINS)}
    n_bridged_rows, n_skipped = 0, 0
    for call in record:
        dates = call["dates"].reshape(len(call["basins"]) if strategy == "parallel" else 1, -1)
        y_hat = call["y_hat"].reshape(dates.shape[0], -1)
        valid = call["valid"].reshape(dates.shape[0], -1)
        for r, b in enumerate(call["basins"] if strategy == "parallel" else call["basins"][:1]):
            missing = np.array([d in _missing_days(idx_to_basin[b]) for d in dates[r].astype("datetime64[ns]")])
            assert np.array_equal(~valid[r].numpy(), missing)
            assert torch.isnan(y_hat[r][torch.as_tensor(missing)]).all()
            assert torch.isfinite(y_hat[r][torch.as_tensor(~missing)]).all()
            n_skipped += int(missing.sum())
    assert n_skipped > 0

    # the 92-day gap of 01547700 removed whole windows, and the state was carried across them (checked by
    # _check_trace for every hand-over); here: such a hand-over across left-out windows did occur
    b = BASINS.index("01547700")
    starts = set()
    for c in record:
        if b in c["basins"]:
            own = c["dates"][[c["basins"].index(b)]] if strategy == "parallel" else c["dates"]
            starts.update((c["epoch"], np.datetime64(d, "ns")) for d in own[:, 0])
    starts = sorted(starts)
    gaps = [s2 - s1 for (e1, s1), (e2, s2) in zip(starts[:-1], starts[1:]) if e1 == e2]
    assert any(g > 30 * NS_DAY for g in gaps)


@pytest.mark.parametrize("strategy", ["homogeneous", "parallel"])
def test_training_with_missing_forcing_reset_mode_is_the_original(tmp_path, strategy):
    data_dir = _copy_data(tmp_path / "data", with_gaps=True)
    cfg = _run_cfg(tmp_path / "reset", data_dir, strategy, "reset", f"{strategy}_reset")
    record = []
    _train(cfg, record)
    _check_trace(record, None, "reset")
    for call in record:
        assert bool(call["valid"].all())       # windows with missing forcing are left out, as before


def test_missing_discharge_keeps_updating_the_state(tmp_path):
    """Forcing complete, discharge missing: no step is skipped, the state evolves, nothing is reset."""
    data_dir = _copy_data(tmp_path / "data", with_gaps=True)
    cfg = _run_cfg(tmp_path / "q", data_dir, "parallel", "carry", "discharge_gap")
    record = []
    _train(cfg, record)
    b = BASINS.index("02064000")
    for call in record:
        if b in call["basins"]:
            r = call["basins"].index(b)
            assert bool(call["valid"][r].all())
            assert torch.isfinite(call["y_hat"][r]).all()
    windows = [c for c in record if b in c["basins"] and c["epoch"] == 1]
    in_gap = [c for c in windows if any(np.datetime64("2000-04-01") <= d.astype("datetime64[D]") <=
                                        np.datetime64("2000-05-15") for d in c["dates"][c["basins"].index(b)])]
    assert in_gap, "the discharge gap should lie inside training windows"
    for c in in_gap:
        r = c["basins"].index(b)
        assert not torch.equal(c["h_out"][0][:, r], c["h_in"][0][:, r] if c["h_in"] is not None else
                               torch.zeros_like(c["h_out"][0][:, r]))


@pytest.mark.parametrize("mode", ["carry", "reset"])
def test_evaluation_with_missing_forcing(tmp_path, mode):
    """Test period: 'carry' gives NaN exactly on the missing days of 03015500 and predictions right after them;
    'reset' (original) gives NaN from the first missing day to the end of that window."""
    data_dir = _copy_data(tmp_path / "data", with_gaps=True)
    cfg = _run_cfg(tmp_path / mode, data_dir, "parallel", mode, f"eval_{mode}")
    _train(cfg)
    results = _test_results(cfg)
    xr = results["03015500"]["1D"]["xr"]
    dates = pd.to_datetime(xr["datetime"].values)
    sim = xr["QObs(mm/d)_sim"].values.reshape(-1)
    missing = (dates >= "2002-07-01") & (dates <= "2002-07-10")
    assert np.isnan(sim[missing]).all()
    if mode == "carry":
        assert np.isfinite(sim[~missing]).all()
    else:
        # the 2002 windows are 30 days long from Jan 1: July 1-10 lies in the window 2002-06-30 .. 2002-07-29. The NaN
        # input makes the rest of the evaluation stream NaN until the state is reset after it (at the end of the
        # flattened evaluation batch); predictions then resume from a zero state.
        assert np.isnan(sim[(dates > "2002-07-10") & (dates <= "2002-07-29")]).all()
        assert np.isfinite(sim[dates >= "2002-12-01"]).all()
        assert np.isfinite(sim[dates < "2002-07-01"]).all()
    # the other basins have complete forcing in the test period: fully predicted
    for basin in ("01022500", "01547700", "02064000"):
        assert np.isfinite(results[basin]["1D"]["xr"]["QObs(mm/d)_sim"].values).all()


def test_evaluation_does_not_depend_on_training_state_or_basin_order(tmp_path):
    """Train/validation/test boundaries: evaluation starts every basin from its own warm-up, so its results are the
    same for a fresh tester and in any basin order (no state from training or from another basin is used)."""
    data_dir = _copy_data(tmp_path / "data", with_gaps=True)
    cfg = _run_cfg(tmp_path / "order", data_dir, "parallel", "carry", "order")
    _train(cfg)
    first = _test_results(cfg)
    reverse = _test_results(cfg, basins=list(reversed(BASINS)))
    shuffled = list(BASINS)
    random.Random(3).shuffle(shuffled)
    again = _test_results(cfg, basins=shuffled)
    for basin in BASINS:
        a = first[basin]["1D"]["xr"]["QObs(mm/d)_sim"].values
        assert np.array_equal(a, reverse[basin]["1D"]["xr"]["QObs(mm/d)_sim"].values, equal_nan=True)
        assert np.array_equal(a, again[basin]["1D"]["xr"]["QObs(mm/d)_sim"].values, equal_nan=True)


@pytest.mark.parametrize("strategy", ["homogeneous", "parallel"])
def test_long_evaluation_batches_are_split_without_changing_predictions(tmp_path, monkeypatch, strategy):
    """With a carried state, evaluation runs at most MAX_EVAL_STEPS time steps per call (cuDNN refuses very long
    sequences, e.g. 23 hourly windows of 4320 steps), and splitting the batches changes no prediction."""
    import neuralhydrology.evaluation.tester as tester_module
    data_dir = _copy_data(tmp_path / "data", with_gaps=True)
    cfg = _run_cfg(tmp_path / "run", data_dir, strategy, "carry", f"{strategy}_split")
    cfg.update_config({"batch_size": 6})
    _train(cfg)
    whole = _test_results(cfg)
    calls = []
    original = tester_module.BaseTester._get_chrono_loader

    def loader(self, ds):
        out = original(self, ds)
        calls.extend(len(b) * 30 for b in out.batch_sampler)
        return out

    monkeypatch.setattr(tester_module, "MAX_EVAL_STEPS", 60)
    monkeypatch.setattr(tester_module.BaseTester, "_get_chrono_loader", loader)
    split = _test_results(cfg)
    assert calls and max(calls) <= 60
    for basin in BASINS:
        a = whole[basin]["1D"]["xr"]["QObs(mm/d)_sim"].values
        b = split[basin]["1D"]["xr"]["QObs(mm/d)_sim"].values
        assert np.allclose(a, b, rtol=0, atol=1e-6, equal_nan=True), basin

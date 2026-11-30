"""Tests of the parallel persistent-state strategy (several basins per batch, one (h, c) per basin, no flattening).

They need no hydrological data. Run from the repository root:  pytest -q test/test_parallel_persistent.py
"""
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from neuralhydrology.modelzoo import get_model
from neuralhydrology.training.parallel_sampler import ParallelBasinBatchSampler
from neuralhydrology.training.parallelpersistenttrainer import ParallelPersistentTrainer
from neuralhydrology.utils.config import Config
from neuralhydrology.utils.persistentutils import validate_persistent_config

CFG_FILE = Path(__file__).parent / "test_configs" / "persistent_lstm_for_long_memory_basins.test.yml"
L = 2  # seq_length of the daily persistent configs
DAY = np.timedelta64(1, "D")
T0 = np.datetime64("2000-01-01")


def _cfg(**update) -> Config:
    cfg = Config(CFG_FILE)
    cfg.update_config({"training_strategy": "parallel", "parallel_persistent_n_basins": 3, **update})
    return cfg


def _windows(first_level: int, n_levels: int, skip=()):
    """Window grid of one basin: level k covers days k*L .. k*L+L-1; levels in `skip` are missing (data gap)."""
    return [k for k in range(first_level, first_level + n_levels) if k not in skip]


def _items(basin_levels):
    """basin -> list of (dataset index, first date, last date), with unique dataset indices."""
    items, idx, where = {}, 0, {}
    for basin, levels in basin_levels.items():
        for k in levels:
            start = T0 + k * L * DAY
            items.setdefault(basin, []).append((idx, start, start + (L - 1) * DAY))
            where[idx] = (basin, k)
            idx += 1
    return items, where


# basins with different lengths, a late start and a gap
BASIN_LEVELS = {
    0: _windows(0, 12),
    1: _windows(0, 7),
    2: _windows(3, 9),
    3: _windows(0, 12, skip={4, 5}),
    4: _windows(0, 12),
}


def _check_batches(batches, where, n, same_level):
    seen, last_level = set(), {}
    for batch in batches:
        assert 0 < len(batch) <= n
        basins = [where[i][0] for i in batch]
        assert len(set(basins)) == len(basins), "two windows of one basin in a batch"
        levels = {where[i][1] for i in batch}
        if same_level:
            assert len(levels) == 1, "a batch mixes time levels"
        else:
            assert max(levels) - min(levels) <= 1
        for i in batch:
            basin, level = where[i]
            assert level > last_level.get(basin, -1), "windows of a basin out of chronological order"
            last_level[basin] = level
            seen.add(i)
    return seen


@pytest.mark.parametrize("fill", [False, True])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8])
def test_sampler_rules(fill, n):
    """One window per basin per batch, chronological per basin, every window exactly once, levels by date."""
    items, where = _items(BASIN_LEVELS)
    sampler = ParallelBasinBatchSampler(items, n_basins_per_batch=n, step=DAY, fill_partial_batches=fill, seed=1)
    for epoch in (1, 2):
        sampler.set_epoch(epoch)
        batches = list(sampler)
        assert len(batches) == len(sampler)
        seen = _check_batches(batches, where, n, same_level=not fill)
        assert seen == set(where), "a window was dropped or repeated"
        assert sum(len(b) for b in batches) == len(where)


def test_sampler_levels_follow_dates_not_positions():
    """After a gap, a basin's next window is batched with the other basins' windows of the SAME dates."""
    items, where = _items(BASIN_LEVELS)
    sampler = ParallelBasinBatchSampler(items, n_basins_per_batch=10, step=DAY, seed=0)
    for batch in sampler:
        assert len({where[i][1] for i in batch}) == 1
    # level 6 holds basin 3 (after its gap at levels 4-5) together with basins 0, 2, 4 (basin 1 ended at level 6)
    level6 = [b for b in sampler if where[b[0]][1] == 6][0]
    assert sorted(where[i][0] for i in level6) == [0, 1, 2, 3, 4]


def test_sampler_fill_reduces_partial_batches():
    items, _ = _items({b: _windows(0, 20) for b in range(7)})
    strict = ParallelBasinBatchSampler(items, n_basins_per_batch=3, step=DAY, fill_partial_batches=False)
    filled = ParallelBasinBatchSampler(items, n_basins_per_batch=3, step=DAY, fill_partial_batches=True)
    assert sum(len(b) < 3 for b in strict) == 20  # 7 basins = 3 + 3 + 1 at every level
    assert sum(len(b) < 3 for b in filled) <= 1
    assert len(filled) < len(strict)


def test_sampler_shuffles_per_epoch_reproducibly():
    items, _ = _items({b: _windows(0, 10) for b in range(9)})
    a = ParallelBasinBatchSampler(items, n_basins_per_batch=3, step=DAY, seed=5)
    b = ParallelBasinBatchSampler(items, n_basins_per_batch=3, step=DAY, seed=5)
    a.set_epoch(1), b.set_epoch(1)
    assert list(a) == list(b)
    first = list(a)
    a.set_epoch(2)
    assert list(a) != first


def test_sampler_rejects_overlapping_windows():
    items = {0: [(0, T0, T0 + DAY), (1, T0 + DAY, T0 + 2 * DAY)]}
    with pytest.raises(ValueError):
        ParallelBasinBatchSampler(items, n_basins_per_batch=2, step=DAY)


# ----------------------------------------------------------------------------------------------------------------------
# Trainer state handling (gather / scatter), without building a run folder
# ----------------------------------------------------------------------------------------------------------------------
def _state_trainer(n_basins: int, mode: str = "carry") -> ParallelPersistentTrainer:
    trainer = ParallelPersistentTrainer.__new__(ParallelPersistentTrainer)
    trainer._n_state_slots = n_basins
    trainer._persistent_time_step = np.timedelta64(DAY, "ns")
    trainer._gap_mode = mode
    trainer._reset_state_cache()
    return trainer


def _basin_series(cfg, n_basins, n_levels, seed=0):
    g = torch.Generator().manual_seed(seed)
    x_d = {k: torch.randn(n_basins, n_levels * L, 1, generator=g) for k in cfg.dynamic_inputs}
    x_s = torch.randn(n_basins, len(cfg.static_attributes), generator=g)
    return x_d, x_s


def _window_dates(level):
    start = np.datetime64(T0 + level * L * DAY, "ns")
    return np.array([start + j * np.timedelta64(DAY, "ns") for j in range(L)])


def test_parallel_chunks_equal_continuous_runs():
    """Shuffled multi-basin batches with the basin-indexed cache reproduce every basin's uninterrupted LSTM run."""
    cfg = _cfg()
    torch.manual_seed(0)
    model = get_model(cfg).eval()
    n_basins, n_levels = 5, 6
    x_d, x_s = _basin_series(cfg, n_basins, n_levels)
    with torch.no_grad():
        reference = model({"x_d": x_d, "x_s": x_s})["y_hat"]  # [basins, n_levels*L, 1]

        trainer = _state_trainer(n_basins)
        out = torch.full_like(reference, float("nan"))
        rng = random.Random(0)
        for level in range(n_levels):
            order = list(range(n_basins))
            rng.shuffle(order)
            for rows in (order[:3], order[3:]):  # two batches per level, basins in random row order
                ids = np.array(rows)
                sl = slice(level * L, (level + 1) * L)
                batch = {"x_d": {f: v[ids, sl] for f, v in x_d.items()}, "x_s": x_s[ids]}
                dates = np.stack([_window_dates(level)] * len(ids))
                hidden, counts = trainer._gather_states(ids, dates[:, 0], ablate=False)
                assert counts == {"gap_resets": 0, "gaps_bridged": 0, "period_resets": 0}
                pred = model(batch, hidden_state=hidden)
                trainer._store_states(ids, dates[:, -1], pred["hidden_state"])
                out[ids, sl] = pred["y_hat"]
    torch.testing.assert_close(out, reference)


def test_rows_are_independent():
    """A row's prediction does not depend on which other basins share the batch."""
    cfg = _cfg()
    torch.manual_seed(0)
    model = get_model(cfg).eval()
    x_d, x_s = _basin_series(cfg, 4, 1, seed=3)
    with torch.no_grad():
        alone = model({"x_d": {f: v[[2]] for f, v in x_d.items()}, "x_s": x_s[[2]]})["y_hat"]
        mixed = model({"x_d": {f: v[[0, 2, 3]] for f, v in x_d.items()}, "x_s": x_s[[0, 2, 3]]})["y_hat"]
    torch.testing.assert_close(mixed[1:2], alone)


def test_gap_resets_only_that_row():
    """persistent_gap_handling 'reset' (the original rule): a row whose cached state does not end one step before its
    window starts from zero; the others carry."""
    trainer = _state_trainer(3, mode="reset")
    ids = np.array([0, 1, 2])
    h = torch.arange(1.0, 4.0).view(1, 3, 1).repeat(1, 1, 4)
    trainer._store_states(ids, _window_dates(0)[-1].repeat(3), (h, h.clone()))
    # basin 1 continues one level later (gap of one window), basins 0 and 2 continue directly
    first = np.array([_window_dates(1)[0], _window_dates(2)[0], _window_dates(1)[0]])
    (h0, c0), counts = trainer._gather_states(ids, first, ablate=False)
    assert counts["gap_resets"] == 1
    torch.testing.assert_close(h0[0, :, 0], torch.tensor([1.0, 0.0, 3.0]))
    torch.testing.assert_close(c0[0, :, 0], torch.tensor([1.0, 0.0, 3.0]))
    # row order of the batch is respected
    (h0, _), _ = trainer._gather_states(np.array([2, 0]), first[[2, 0]], ablate=False)
    torch.testing.assert_close(h0[0, :, 0], torch.tensor([3.0, 1.0]))


def test_ablation_and_empty_cache_start_from_zero():
    trainer = _state_trainer(2)
    ids = np.array([0, 1])
    assert trainer._gather_states(ids, np.array([_window_dates(0)[0]] * 2), ablate=False)[0] is None
    h = torch.ones(1, 2, 4)
    trainer._store_states(ids, np.array([_window_dates(0)[-1]] * 2), (h, h))
    assert trainer._gather_states(ids, np.array([_window_dates(1)[0]] * 2), ablate=True)[0] is None


def test_non_finite_state_is_not_carried():
    trainer = _state_trainer(2)
    ids = np.array([0, 1])
    h = torch.ones(1, 2, 4)
    h[0, 1, 0] = float("nan")
    n_dropped = trainer._store_states(ids, np.array([_window_dates(0)[-1]] * 2), (h, torch.ones(1, 2, 4)))
    assert n_dropped == 1
    (h0, _), _ = trainer._gather_states(ids, np.array([_window_dates(1)[0]] * 2), ablate=False)
    torch.testing.assert_close(h0[0, :, 0], torch.tensor([1.0, 0.0]))


def test_cached_state_is_detached():
    cfg = _cfg()
    model = get_model(cfg).train()
    x_d, x_s = _basin_series(cfg, 2, 1)
    trainer = _state_trainer(2)
    trainer._store_states(np.array([0, 1]), np.array([_window_dates(0)[-1]] * 2),
                          model({"x_d": x_d, "x_s": x_s})["hidden_state"])
    assert not trainer._h_cache.requires_grad and not trainer._c_cache.requires_grad


@pytest.mark.parametrize("update, should_raise", [
    ({}, False),
    ({"parallel_fill_partial_batches": True}, False),
    ({"parallel_persistent_n_basins": 0}, True),
    ({"parallel_persistent_n_basins": 2.5}, True),
    ({"persistent_state": False}, True),
    ({"persistent_state": False, "model": "cudalstm"}, True),
    ({"training_strategy": "unknown"}, True),
])
def test_validate_parallel_config(update, should_raise):
    cfg = _cfg(**update)
    if should_raise:
        with pytest.raises(ValueError):
            validate_persistent_config(cfg)
            cfg.training_strategy
    else:
        validate_persistent_config(cfg)
        assert cfg.parallel_persistent


def test_v1_parallel_keys_still_load():
    cfg = _cfg(parallel_sequence_sampling=True, basin_state_cache=True)
    Config._check_cfg_keys(cfg.as_dict())

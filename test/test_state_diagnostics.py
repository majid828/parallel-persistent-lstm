"""Tests of the state diagnostics (StateProbe) and the burn-in (BurnIn) of persistent-state training.

    pytest -q test/test_state_diagnostics.py      (needs PyTorch; uses the repository's 4-basin CAMELS test data)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_persistent_gap_handling import _copy_data, _run_cfg, _train  # noqa: E402

from neuralhydrology.modelzoo import get_model  # noqa: E402
from neuralhydrology.training.statediagnostics import BurnIn, concat_inputs  # noqa: E402
from neuralhydrology.utils.config import Config  # noqa: E402
from neuralhydrology.utils.persistentutils import validate_persistent_config  # noqa: E402


def _cfg(tmp_path, strategy, **update):
    data_dir = _copy_data(tmp_path / "data", with_gaps=False)
    cfg = _run_cfg(tmp_path, data_dir, strategy, "carry", f"diag_{strategy}")
    cfg.update_config({"validate_every": None, **update})
    return cfg


def _weights(trainer):
    return {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}


@pytest.mark.parametrize("strategy", ["homogeneous", "parallel"])
def test_diagnostics_change_nothing_in_training(tmp_path, strategy):
    """Training with and without diagnostics gives identical weights (the probe draws no random numbers and never
    touches parameters, gradients or the optimizer)."""
    torch.use_deterministic_algorithms(True)
    try:
        plain = _train(_cfg(tmp_path / "a", strategy))
        probed = _train(_cfg(tmp_path / "b", strategy, state_diagnostics_probes_per_epoch=5,
                             state_diagnostics_n_basins=2))
    finally:
        torch.use_deterministic_algorithms(False)
    w1, w2 = _weights(plain), _weights(probed)
    assert all(torch.equal(w1[k], w2[k]) for k in w1)
    diag = pd.read_csv(Path(probed.cfg.run_dir) / "state_diagnostics.csv")
    assert len(diag) > 0 and set(diag["epoch"]) == {1, 2}
    assert (diag["state_age"] >= 1).all()


@pytest.mark.parametrize("max_steps", [16384, 7])
@pytest.mark.parametrize("strategy", ["homogeneous", "parallel"])
def test_fresh_state_equals_cached_state_when_weights_do_not_change(tmp_path, strategy, max_steps, monkeypatch):
    """With learning rate 0 the weights never change, so the replayed (fresh) state must equal the cached state, the
    two losses must be equal and the gradients identical: this checks that the replay applies exactly the resets and
    the history that training used, also when the replay is split into short calls (max_steps=7)."""
    import neuralhydrology.training.statediagnostics as sd
    monkeypatch.setattr(sd, "MAX_REPLAY_STEPS", max_steps)
    trainer = _train(_cfg(tmp_path, strategy, learning_rate={0: 0.0}, state_diagnostics_probes_per_epoch=6,
                          state_diagnostics_n_basins=3))
    diag = pd.read_csv(Path(trainer.cfg.run_dir) / "state_diagnostics.csv")
    assert len(diag) > 0
    assert diag["param_drift"].abs().max() == 0
    assert diag["h_gap"].max() < 1e-5 and diag["c_gap"].max() < 1e-5
    np.testing.assert_allclose(diag["loss_cached"], diag["loss_fresh"], rtol=1e-5, atol=1e-7)
    assert (diag["grad_cos"].dropna() > 1 - 1e-5).all()


def test_parallel_state_age_with_all_basins_per_batch_is_one(tmp_path):
    """Every basin in every batch: a cached state is always used by the very next update (state age 1)."""
    trainer = _train(_cfg(tmp_path, "parallel", parallel_persistent_n_basins=4, batch_size=4,
                          parallel_fill_partial_batches=False, state_diagnostics_probes_per_epoch=5,
                          state_diagnostics_n_basins=4))
    diag = pd.read_csv(Path(trainer.cfg.run_dir) / "state_diagnostics.csv")
    assert set(diag["state_age"]) == {1}


def test_burn_in_with_frozen_weights_changes_nothing(tmp_path):
    """With learning rate 0 the burn-in recomputes exactly the cached states, so every training forward pass starts
    from the same initial state (and gives the same output) as without burn-in."""
    rec_a, rec_b = [], []
    _train(_cfg(tmp_path / "a", "parallel", learning_rate={0: 0.0}), record=rec_a)
    b = _train(_cfg(tmp_path / "b", "parallel", learning_rate={0: 0.0}, persistent_burn_in_windows=2,
                    state_diagnostics_probes_per_epoch=4, state_diagnostics_n_basins=2), record=rec_b)
    assert len(rec_a) == len(rec_b) > 0
    n_carried = 0
    for ra, rb in zip(rec_a, rec_b):
        assert ra["basins"] == rb["basins"]
        assert (ra["h_in"] is None) == (rb["h_in"] is None)
        if ra["h_in"] is not None:
            n_carried += 1
            torch.testing.assert_close(ra["h_in"][0], rb["h_in"][0], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(ra["h_in"][1], rb["h_in"][1], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(ra["y_hat"], rb["y_hat"], rtol=1e-5, atol=1e-6)
    assert n_carried > 0
    diag = pd.read_csv(Path(b.cfg.run_dir) / "state_diagnostics.csv")
    assert diag["h_gap"].max() < 1e-5


def test_burn_in_changes_the_initial_state_when_weights_change(tmp_path):
    """With learning, burned-in initial states differ from the cached ones, and the diagnostics report smaller state
    gaps than without burn-in (the burn-in removes part of the staleness)."""
    kw = dict(learning_rate={0: 5e-2}, parallel_persistent_n_basins=1, batch_size=1,
              state_diagnostics_probes_per_epoch=8, state_diagnostics_n_basins=4)
    a = _train(_cfg(tmp_path / "a", "parallel", **kw))
    b = _train(_cfg(tmp_path / "b", "parallel", persistent_burn_in_windows=3, **kw))
    da = pd.read_csv(Path(a.cfg.run_dir) / "state_diagnostics.csv")
    db = pd.read_csv(Path(b.cfg.run_dir) / "state_diagnostics.csv")
    assert da["state_age"].mean() > 2
    assert db["h_gap"].median() < da["h_gap"].median()


def test_burn_in_recomputes_from_the_oldest_kept_window():
    """BurnIn.apply runs a row's last m windows again from the state the oldest of them started from, and starts from
    zero after a reset; the result must equal a direct run of the model over those windows."""
    cfg = Config({"model": "persistentlstm", "persistent_state": True, "dynamic_inputs": ["a", "b"],
                  "static_attributes": [], "target_variables": ["q"], "hidden_size": 6, "output_dropout": 0.0,
                  "initial_forget_bias": 3, "head": "regression", "output_activation": "linear", "seq_length": 4,
                  "predict_last_n": 4, "non_overlapping_sequences": True, "seq_stride": 4})
    torch.manual_seed(0)
    model = get_model(cfg)
    burn = BurnIn(2)

    def batch(n):
        return {"x_d": {"a": torch.randn(n, 4, 1), "b": torch.randn(n, 4, 1)}}

    # three windows of basins 0 and 1; basin 1 restarts from zero at its second window
    datas, starts = [batch(2) for _ in range(3)], []
    hidden = None
    for k, data in enumerate(datas):
        carried = np.array([k > 0, k > 0 and k != 1])
        if hidden is not None:
            hidden = (torch.where(torch.as_tensor(carried).view(1, -1, 1), hidden[0], 0.0),
                      torch.where(torch.as_tensor(carried).view(1, -1, 1), hidden[1], 0.0))
        starts.append(hidden)
        burn.record(np.array([0, 1]), data, hidden, carried)
        hidden = model(data, hidden_state=hidden)["hidden_state"]
        hidden = (hidden[0].detach(), hidden[1].detach())
    # now the 4th window: both carry; basin 0 burns in over windows 2..3 from the state window 2 started from,
    # basin 1 over its windows 2..3 too (its last reset is at window 2, so it starts from zero there)
    stale = (torch.randn_like(hidden[0]), torch.randn_like(hidden[1]))
    new = burn.apply(model, np.array([0, 1]), stale, np.array([True, True]))
    row = lambda d, r: {"x_d": {k: v[r:r + 1] for k, v in d["x_d"].items()}}  # noqa: E731
    with torch.no_grad():
        expect0 = model(concat_inputs([row(datas[1], 0), row(datas[2], 0)]),
                        hidden_state=(starts[1][0][:, 0:1], starts[1][1][:, 0:1]))["hidden_state"]
        expect1 = model(concat_inputs([row(datas[1], 1), row(datas[2], 1)]))["hidden_state"]
    torch.testing.assert_close(new[0][:, 0:1], expect0[0])
    torch.testing.assert_close(new[1][:, 0:1], expect0[1])
    torch.testing.assert_close(new[0][:, 1:2], expect1[0])
    torch.testing.assert_close(new[1][:, 1:2], expect1[1])


@pytest.mark.parametrize("update, ok", [
    ({"training_strategy": "parallel", "persistent_burn_in_windows": 2}, True),
    ({"training_strategy": "homogeneous", "persistent_burn_in_windows": 2}, False),
    ({"training_strategy": "parallel", "persistent_burn_in_windows": 2, "ablate_state_carry": True}, False),
    ({"training_strategy": "parallel", "persistent_burn_in_windows": -1}, False),
    ({"training_strategy": "parallel", "state_diagnostics_probes_per_epoch": 5}, True),
    ({"training_strategy": "homogeneous", "state_diagnostics_probes_per_epoch": 5}, True),
])
def test_config_checks(update, ok):
    base = {"model": "persistentlstm", "persistent_state": True, "seq_length": 10, "predict_last_n": 10,
            "seq_stride": 10, "non_overlapping_sequences": True, "batch_size": 4}
    cfg = Config({**base, **update})
    if ok:
        validate_persistent_config(cfg)
    else:
        with pytest.raises(ValueError):
            validate_persistent_config(cfg)


def test_non_persistent_run_rejects_the_keys():
    cfg = Config({"model": "cudalstm", "seq_length": 10, "predict_last_n": 1, "state_diagnostics_probes_per_epoch": 3})
    with pytest.raises(ValueError):
        validate_persistent_config(cfg)

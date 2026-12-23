"""Reused (cached) states in persistent-state training: diagnostics and burn-in.

In persistent-state training a basin's cached (h, c) is produced by the forward pass of one optimizer update and used as
the initial state of the basin's next unit (homogeneous strategy: its next flattened batch; parallel strategy: its next
window) in a later update. By then the weights have changed. The *state age* of a cached state is the number of
optimizer updates between the update that produced it and the update that uses it (homogeneous: about the number of
basins; parallel: about the number of basins divided by the basins per batch, 1 with every basin in every batch).

StateProbe (config key ``state_diagnostics_probes_per_epoch`` > 0) measures, for a few probe basins, how far a cached
initial state is from the *fresh* state that the current weights give when they are run over the same history: every
earlier unit of the basin in the current epoch, with exactly the resets that training applied. For each probed unit it
writes one row to ``<run_dir>/state_diagnostics.csv``:

    state age (updates), relative parameter drift ||theta_use - theta_produce|| / ||theta_use||,
    relative state gap ||h_cached - h_fresh|| / ||h_fresh|| (and the same for c),
    loss of the unit from the cached and from the fresh state, cosine and relative difference of the two gradients.

The probe runs the model in eval mode (no dropout, no random numbers drawn) and computes gradients with
``torch.autograd.grad`` (with cuDNN switched off for that step, because cuDNN cannot backpropagate through an LSTM in
eval mode), so it changes neither the parameters, nor the optimizer state, nor the random number stream: training
follows the same path with and without diagnostics (up to non-deterministic GPU kernels).

BurnIn (config key ``persistent_burn_in_windows`` = m > 0, parallel strategy only) replaces a row's cached initial state
by a state recomputed with the current weights: the row's last m windows are run again, without gradient, from the
initial state that the earliest of them used (a zero state after a reset). This is the burn-in of Kapturowski et al.
(2019, R2D2) for stale recurrent states; it shrinks the state age error while the gradient depth stays seq_length.
"""
import csv
import logging
import random
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)

State = Tuple[torch.Tensor, torch.Tensor]
MAX_REPLAY_STEPS = 16384     # longest sequence given to the LSTM in one call when a history is replayed

DIAGNOSTIC_COLUMNS = ["epoch", "update", "basin_idx", "unit", "units_in_epoch", "state_age", "lr", "param_drift",
                      "h_gap", "c_gap", "h_norm", "c_norm", "loss_cached", "loss_fresh", "grad_cos", "grad_rel_diff",
                      "history_steps", "seconds"]


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------------
def row_inputs(data: Dict, row: int) -> Dict:
    """The model inputs of one row of a batch, with a batch dimension of 1 ('x_d' dict and, if present, 'x_s')."""
    out = {"x_d": {k: v[row:row + 1] for k, v in data["x_d"].items()}}
    if "x_s" in data:
        x_s = data["x_s"]
        out["x_s"] = {k: v[row:row + 1] for k, v in x_s.items()} if isinstance(x_s, dict) else x_s[row:row + 1]
    return out


def concat_inputs(units: List[Dict]) -> Dict:
    """Join single-row model inputs along time (the static attributes of the first unit are kept)."""
    out = {"x_d": {k: torch.cat([u["x_d"][k] for u in units], dim=1) for k in units[0]["x_d"]}}
    if "x_s" in units[0]:
        out["x_s"] = units[0]["x_s"]
    return out


def stack_rows(units: List[Dict]) -> Dict:
    """Stack single-row model inputs of equal length along the batch dimension."""
    out = {"x_d": {k: torch.cat([u["x_d"][k] for u in units], dim=0) for k in units[0]["x_d"]}}
    if "x_s" in units[0]:
        x_s = units[0]["x_s"]
        out["x_s"] = ({k: torch.cat([u["x_s"][k] for u in units], dim=0) for k in x_s} if isinstance(x_s, dict)
                      else torch.cat([u["x_s"] for u in units], dim=0))
    return out


def to_device(inputs: Dict, device) -> Dict:
    out = {"x_d": {k: v.to(device) for k, v in inputs["x_d"].items()}}
    if "x_s" in inputs:
        x_s = inputs["x_s"]
        out["x_s"] = {k: v.to(device) for k, v in x_s.items()} if isinstance(x_s, dict) else x_s.to(device)
    return out


def detach_inputs(inputs: Dict, device="cpu") -> Dict:
    out = {"x_d": {k: v.detach().to(device) for k, v in inputs["x_d"].items()}}
    if "x_s" in inputs:
        x_s = inputs["x_s"]
        out["x_s"] = ({k: v.detach().to(device) for k, v in x_s.items()} if isinstance(x_s, dict)
                      else x_s.detach().to(device))
    return out


def n_steps(inputs: Dict) -> int:
    return int(next(iter(inputs["x_d"].values())).shape[1])


def flat_parameters(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters() if p.requires_grad]).clone()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(torch.linalg.vector_norm(b))
    return float(torch.linalg.vector_norm(a - b)) / denom if denom > 0 else float("nan")


# ----------------------------------------------------------------------------------------------------------------------
# State diagnostics
# ----------------------------------------------------------------------------------------------------------------------
class StateProbe:
    """Measures how stale the cached initial states of a few probe basins are (see module docstring).

    Parameters
    ----------
    model, loss_obj
        The trainer's model and loss.
    units_per_epoch
        basin id -> number of units (homogeneous: batches; parallel: windows) of that basin in one epoch.
    probes_per_epoch
        Units probed per probe basin and epoch (spread evenly over the basin's units 1 .. n-1).
    n_basins
        Number of probe basins (drawn once with `seed` from the basins with at least two units).
    out_file
        CSV file the diagnostics are appended to.
    """

    def __init__(self, model: torch.nn.Module, loss_obj, units_per_epoch: Dict[int, int], probes_per_epoch: int,
                 n_basins: int, seed: int, out_file: Path, device):
        self.model, self.loss_obj, self.device = model, loss_obj, device
        candidates = sorted(b for b, n in units_per_epoch.items() if n >= 2)
        rng = random.Random(int(seed) + 7919)
        self.basins = set(rng.sample(candidates, min(int(n_basins), len(candidates))))
        self.positions = {b: set(np.unique(np.linspace(1, units_per_epoch[b] - 1, int(probes_per_epoch))
                                           .round().astype(int)).tolist()) for b in self.basins}
        self.units_per_epoch = units_per_epoch
        self.out_file = Path(out_file)
        self.seconds = 0.0          # time spent in diagnostics in the current epoch
        self.total_seconds = 0.0
        self._rows: List[dict] = []
        self.start_epoch(0, float("nan"))
        LOGGER.info(f"### State diagnostics: {len(self.basins)} probe basins, up to {probes_per_epoch} probes per basin "
                    f"and epoch -> {self.out_file.name}")

    # -- bookkeeping ---------------------------------------------------------------------------------------------------
    def start_epoch(self, epoch: int, lr: float):
        self.epoch, self.lr = int(epoch), float(lr)
        self.seconds = 0.0
        self._unit_count: Dict[int, int] = {b: 0 for b in self.basins}
        # per probe basin: every unit of this epoch so far (cpu inputs, started-from-zero flag)
        self._history: Dict[int, List[Tuple[Dict, bool]]] = {b: [] for b in self.basins}
        # (parameters, update count) of the forward pass that produced the state the next unit will use
        self._produced: Dict[int, Tuple[torch.Tensor, int]] = {}

    def end_epoch(self):
        self.total_seconds += self.seconds
        if not self._rows:
            return
        new = not self.out_file.is_file()
        with self.out_file.open("a", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=DIAGNOSTIC_COLUMNS)
            if new:
                writer.writeheader()
            writer.writerows(self._rows)
        self._rows = []

    # -- entry points for the trainers ---------------------------------------------------------------------------------
    def parallel_batch(self, basin_ids: np.ndarray, data: Dict, hidden: Optional[State], carried: np.ndarray,
                       update: int):
        """Call before the forward pass of a parallel batch, with the initial state that will be used."""
        for row, basin in enumerate(np.asarray(basin_ids).tolist()):
            if basin not in self.basins:
                continue
            h0 = None if (hidden is None or not bool(carried[row])) else \
                (hidden[0][:, row:row + 1].detach(), hidden[1][:, row:row + 1].detach())
            unit = row_inputs(data, row)

            def loss_fn(preds, row=row):
                return self._row_loss(preds, data, row)

            self._unit(basin, unit, h0, loss_fn, update)

    def homogeneous_batch(self, basin_id: int, seg_data: Dict, hidden: Optional[State], data: Dict, batch_size: int,
                          seq_len: int, update: int):
        """Call before the forward pass of a homogeneous (flattened) batch, with the initial state that will be used."""
        if basin_id not in self.basins:
            return
        from neuralhydrology.utils.persistentutils import unflatten_predictions

        unit = {"x_d": seg_data["x_d"]}
        if "x_s" in seg_data:
            unit["x_s"] = seg_data["x_s"]
        h0 = None if hidden is None else (hidden[0].detach(), hidden[1].detach())

        def loss_fn(preds):
            valid = preds.get("input_valid", None)
            p = unflatten_predictions(preds, batch_size, seq_len)
            p.pop("input_valid", None)
            target = self._masked_targets(data, None if valid is None else valid.reshape(batch_size, seq_len))
            return self.loss_obj(p, target)[0]

        self._unit(basin_id, unit, h0, loss_fn, update)

    # -- internals -----------------------------------------------------------------------------------------------------
    def _unit(self, basin: int, unit: Dict, h0: Optional[State], loss_fn: Callable, update: int):
        t0 = time.perf_counter()
        k = self._unit_count[basin]
        if k in self.positions[basin] and h0 is not None and basin in self._produced:
            self._diagnose(basin, k, unit, h0, loss_fn, update)
        self._history[basin].append((detach_inputs(unit), h0 is None))
        self._unit_count[basin] = k + 1
        if (k + 1) in self.positions[basin]:
            self._produced[basin] = (flat_parameters(self.model), int(update))
        self.seconds += time.perf_counter() - t0

    @staticmethod
    def _masked_targets(data: Dict, valid: Optional[torch.Tensor]) -> Dict:
        out = dict(data)
        if valid is None:
            return out
        for key, value in data.items():
            if key.startswith("y") and torch.is_tensor(value) and tuple(value.shape[:2]) == tuple(valid.shape):
                keep = valid.reshape(*valid.shape, *([1] * (value.dim() - 2)))
                out[key] = torch.where(keep, value, torch.full_like(value, float("nan")))
        return out

    def _row_loss(self, preds: Dict, data: Dict, row: int):
        sub = {}
        n = next(iter(data["x_d"].values())).shape[0]
        for key, value in data.items():
            if torch.is_tensor(value) and value.dim() >= 1 and value.shape[0] == n:
                sub[key] = value[row:row + 1]
            elif not torch.is_tensor(value) and key != "date" and not key.startswith("x_"):
                sub[key] = value
        valid = preds.get("input_valid", None)
        p = {k: v for k, v in preds.items() if k not in ("hidden_state", "input_valid")}
        return self.loss_obj(p, self._masked_targets(sub, valid))[0]

    def _replay(self, basin: int) -> Optional[State]:
        """State after the basin's earlier units of this epoch, run with the current weights and the same resets."""
        hidden, segment = None, []
        for unit, reset in self._history[basin]:
            if reset and segment:
                hidden = self._run(segment, hidden)
                segment = []
            if reset:
                hidden = None
            segment.append(unit)
        if segment:
            hidden = self._run(segment, hidden)
        return hidden

    def _run(self, units: List[Dict], hidden: Optional[State]) -> Optional[State]:
        """Run the units in order, in calls of at most MAX_REPLAY_STEPS time steps (cuDNN refuses very long sequences:
        CUDNN_STATUS_NOT_SUPPORTED); the state is carried from call to call, so the result is the same."""
        group, steps = [], 0
        for unit in units:
            n = n_steps(unit)
            if group and steps + n > MAX_REPLAY_STEPS:
                hidden = self.model(to_device(concat_inputs(group), self.device), hidden_state=hidden)["hidden_state"]
                group, steps = [], 0
            group.append(unit)
            steps += n
        if group:
            hidden = self.model(to_device(concat_inputs(group), self.device), hidden_state=hidden)["hidden_state"]
        return hidden

    def _diagnose(self, basin: int, k: int, unit: Dict, h0: State, loss_fn: Callable, update: int):
        t0 = time.perf_counter()
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                fresh = self._replay(basin)
            if fresh is None:
                return
            params = [p for p in self.model.parameters() if p.requires_grad]
            losses, grads = [], []
            for start in (h0, fresh):
                # cuDNN cannot backpropagate through an LSTM in eval mode ("cudnn RNN backward can only be called in
                # training mode"), and train mode would draw dropout masks: use PyTorch's own LSTM kernels here
                with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                    preds = self.model(to_device(unit, self.device), hidden_state=(start[0].detach(),
                                                                                    start[1].detach()))
                    loss = loss_fn(preds)
                    if torch.isfinite(loss):
                        g = torch.autograd.grad(loss, params, allow_unused=True)
                        grads.append(torch.cat([(gi if gi is not None else torch.zeros_like(p)).reshape(-1)
                                                for gi, p in zip(g, params)]))
                    else:
                        grads.append(None)
                losses.append(float(loss.detach()))
            theta_now = flat_parameters(self.model)
            theta_then, produced_at = self._produced[basin]
            g_c, g_f = grads
            cos = float(torch.nn.functional.cosine_similarity(g_c, g_f, dim=0)) if g_c is not None and \
                g_f is not None else float("nan")
            rel_g = _rel(g_c, g_f) if g_c is not None and g_f is not None else float("nan")
            self._rows.append({
                "epoch": self.epoch, "update": int(update), "basin_idx": int(basin), "unit": int(k),
                "units_in_epoch": int(self.units_per_epoch[basin]), "state_age": int(update) - int(produced_at),
                "lr": self.lr, "param_drift": _rel(theta_now, theta_then) if theta_now.numel() else float("nan"),
                "h_gap": _rel(h0[0], fresh[0]), "c_gap": _rel(h0[1], fresh[1]),
                "h_norm": float(torch.linalg.vector_norm(fresh[0])), "c_norm": float(torch.linalg.vector_norm(fresh[1])),
                "loss_cached": losses[0], "loss_fresh": losses[1], "grad_cos": cos, "grad_rel_diff": rel_g,
                "history_steps": int(sum(n_steps(u) for u, _ in self._history[basin])),
                "seconds": time.perf_counter() - t0,
            })
        finally:
            self.model.train(was_training)


# ----------------------------------------------------------------------------------------------------------------------
# Burn-in (parallel strategy)
# ----------------------------------------------------------------------------------------------------------------------
class BurnIn:
    """Recomputes the carried initial state of every row from its basin's last `n_windows` windows (see module
    docstring). Keeps, per basin, the inputs and the initial state of its last `n_windows` windows of the epoch."""

    def __init__(self, n_windows: int):
        self.n_windows = int(n_windows)
        self.seconds = 0.0
        self.start_epoch()

    def start_epoch(self):
        self.seconds = 0.0
        # basin -> deque of (inputs on device, initial state used or None for a zero state)
        self._history: Dict[int, Deque[Tuple[Dict, Optional[State]]]] = {}

    def apply(self, model: torch.nn.Module, basin_ids: np.ndarray, hidden: Optional[State],
              carried: np.ndarray) -> Optional[State]:
        """The initial state of the batch with the carried rows recomputed by burn-in."""
        if hidden is None or self.n_windows < 1:
            return hidden
        t0 = time.perf_counter()
        h, c = hidden[0].clone(), hidden[1].clone()
        groups: Dict[Tuple[int, bool], List[Tuple[int, List[Dict], Optional[State]]]] = {}
        for row, basin in enumerate(np.asarray(basin_ids).tolist()):
            if not bool(carried[row]) or not self._history.get(basin):
                continue
            entries = list(self._history[basin])
            # start after the last window that began from a zero state (nothing older reaches this row's state)
            last_reset = max((i for i, (_, s) in enumerate(entries) if s is None), default=None)
            if last_reset is not None:
                entries = entries[last_reset:]
            start = entries[0][1]
            groups.setdefault((len(entries), start is None), []).append((row, [u for u, _ in entries], start))
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                for (_, from_zero), members in groups.items():
                    inputs = stack_rows([concat_inputs(units) for _, units, _ in members])
                    start = None if from_zero else (torch.cat([s[0] for _, _, s in members], dim=1),
                                                    torch.cat([s[1] for _, _, s in members], dim=1))
                    out = model(inputs, hidden_state=start)["hidden_state"]
                    rows = torch.as_tensor([r for r, _, _ in members], device=h.device)
                    h.index_copy_(1, rows, out[0].to(h.dtype))
                    c.index_copy_(1, rows, out[1].to(c.dtype))
        finally:
            model.train(was_training)
        self.seconds += time.perf_counter() - t0
        return h, c

    def record(self, basin_ids: np.ndarray, data: Dict, hidden: Optional[State], carried: np.ndarray):
        """Remember each row's inputs and the initial state it started from (after burn-in)."""
        for row, basin in enumerate(np.asarray(basin_ids).tolist()):
            start = None if (hidden is None or not bool(carried[row])) else \
                (hidden[0][:, row:row + 1].detach(), hidden[1][:, row:row + 1].detach())
            self._history.setdefault(basin, deque(maxlen=self.n_windows)).append(
                (detach_inputs(row_inputs(data, row), device=next(iter(data["x_d"].values())).device), start))

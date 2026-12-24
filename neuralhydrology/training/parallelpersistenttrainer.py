"""Parallel persistent-state training: several basins per batch, one (h, c) per basin, no flattening."""
import logging
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from neuralhydrology.datasetzoo.basedataset import BaseDataset
from neuralhydrology.training.basetrainer import BaseTrainer
from neuralhydrology.training.parallel_sampler import ParallelBasinBatchSampler
from neuralhydrology.training.statediagnostics import BurnIn
from neuralhydrology.utils.config import Config
from neuralhydrology.utils.persistentutils import carry_decision, has_finite_targets, mask_targets_at_missing_inputs

LOGGER = logging.getLogger(__name__)


class ParallelPersistentTrainer(BaseTrainer):
    """Trainer for 'training_strategy: parallel'.

    Homogeneous strategy (BaseTrainer):  batch = B consecutive windows of ONE basin, flattened to [1, B*L].
    Parallel strategy (this class):      batch = one window of each of up to B DIFFERENT basins, kept as [B, L].

        batch k:  basin 7, window t
                  basin 2, window t        -> LSTM input [B, L, F], initial state gathered row by row
                  basin 9, window t

    Per epoch (the state cache is empty at the start of every epoch, manuscript Eq. 14):
      1. Gather (h0, c0) row by row from the basin-indexed cache. With persistent_gap_handling 'carry' (default) a
         row carries its basin's cached state whenever that state comes from the same training period of the basin,
         also across windows left out because their forcing is missing; with 'reset' only if the state ended exactly
         one time step before the row's window starts. A row without a usable state (first window of the epoch or of
         a period, non-finite state, ablate_state_carry, or a gap in 'reset' mode) starts from zero.
      2. Forward pass over [B, L]; the loss covers every valid step of every row. In 'carry' mode the model skips a
         row's steps with missing forcing (state unchanged, no prediction) and their targets are not scored.
      3. Backpropagate through the current windows only (gradient depth = seq_length), update the parameters.
      4. Scatter the detached final (h, c) of every row back to its basin's slot, with the window's last time stamp
         and period.
    A batch without any observed target still propagates the states but makes no update (as in BaseTrainer).
    """

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        if not self.cfg.parallel_persistent:
            raise ValueError("ParallelPersistentTrainer requires 'training_strategy: parallel'.")
        if not (self.persistent_state and self.cfg.model.lower() == "persistentlstm"):
            raise ValueError("ParallelPersistentTrainer requires 'persistent_state: true' and 'model: persistentlstm'.")
        for key in ("parallel_sequence_sampling", "basin_state_cache"):
            if key in self.cfg.as_dict():
                LOGGER.warning(f"Config key '{key}' has no effect and is ignored: the parallel strategy always samples "
                               f"by time level and always keeps one state per basin.")
        self._n_state_slots = 0
        self._burn_in: Optional[BurnIn] = None

    # ------------------------------------------------------------------
    # Loader
    # ------------------------------------------------------------------
    def _build_persistent_loader(self, ds: BaseDataset) -> DataLoader:
        basin_to_items = self._collect_basin_windows(ds)
        self._n_state_slots = max(basin_to_items) + 1
        # units (windows) of every basin in one epoch, for the optional state diagnostics
        self._units_per_epoch = {int(b): len(items) for b, items in basin_to_items.items()}
        self._basin_batch_sampler = ParallelBasinBatchSampler(
            basin_to_items=basin_to_items,
            n_basins_per_batch=self.cfg.parallel_persistent_n_basins,
            step=self._persistent_time_step,
            fill_partial_batches=self.cfg.parallel_fill_partial_batches,
            seed=self.cfg.seed if self.cfg.seed is not None else 0,
        )
        LOGGER.info("### Using ParallelBasinBatchSampler (several basins per batch, chrono within basin, "
                    "no flattening).")
        return DataLoader(
            ds,
            batch_sampler=self._basin_batch_sampler,
            num_workers=self.cfg.num_workers,
            collate_fn=ds.collate_fn,
        )

    # ------------------------------------------------------------------
    # Basin-indexed state cache
    # ------------------------------------------------------------------
    def _reset_state_cache(self):
        """Empty cache: no basin has a state (manuscript Eq. 14, no carry across epochs)."""
        self._h_cache: Optional[torch.Tensor] = None  # [num_layers, n_basins, hidden], allocated at first use
        self._c_cache: Optional[torch.Tensor] = None
        self._has_state = np.zeros(self._n_state_slots, dtype=bool)
        self._state_end = np.full(self._n_state_slots, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        self._state_period = np.full(self._n_state_slots, -1, dtype=np.int64)

    def _gather_states(self, basin_ids: np.ndarray, first_dates: np.ndarray, ablate: bool,
                       periods: Optional[np.ndarray] = None
                       ) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Dict[str, int]]:
        """(h0, c0) of shape [num_layers, B, hidden] in row order, or None if every row starts from zero.

        `periods` holds the training period of each row's window (default: all 0, i.e. one period). Returns the
        initial state and counts of the rows whose cached state was dropped at a time gap ('gap_resets', reset mode)
        or a period boundary ('period_resets'), and of rows that carried their state across a gap ('gaps_bridged').
        """
        basin_ids = np.asarray(basin_ids)
        if periods is None:
            periods = np.zeros(len(basin_ids), dtype=np.int64)
        carry, counts = carry_decision(getattr(self, "_gap_mode", "carry"), self._has_state[basin_ids],
                                       self._state_end[basin_ids], self._state_period[basin_ids],
                                       np.asarray(first_dates, dtype="datetime64[ns]"), np.asarray(periods),
                                       self._persistent_time_step)
        self._last_carry = np.asarray(carry, dtype=bool) & (not ablate)
        if ablate or not carry.any():
            return None, counts
        index = torch.as_tensor(basin_ids, dtype=torch.long, device=self._h_cache.device)
        h0 = self._h_cache.index_select(1, index)
        c0 = self._c_cache.index_select(1, index)
        if not carry.all():
            # torch.where, not a 0/1 multiplication: 0 * NaN would still be NaN
            keep = torch.as_tensor(carry, device=h0.device).view(1, -1, 1)
            h0 = torch.where(keep, h0, torch.zeros_like(h0))
            c0 = torch.where(keep, c0, torch.zeros_like(c0))
        return (h0, c0), counts

    def _store_states(self, basin_ids: np.ndarray, last_dates: np.ndarray,
                      new_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]],
                      periods: Optional[np.ndarray] = None) -> int:
        """C[b] <- detach(h_T, c_T) for every row (manuscript Eq. 13), with the time stamp of the row's last step and
        the row's training period. Returns the number of non-finite states dropped."""
        self._state_period[basin_ids] = (np.zeros(len(np.asarray(basin_ids)), dtype=np.int64) if periods is None
                                         else np.asarray(periods))
        if new_hidden is None:
            self._has_state[basin_ids] = False
            return 0
        h, c = (t.detach() for t in new_hidden)
        if self._h_cache is None:
            shape = (h.shape[0], self._n_state_slots, h.shape[2])
            self._h_cache = torch.zeros(shape, dtype=h.dtype, device=h.device)
            self._c_cache = torch.zeros(shape, dtype=c.dtype, device=c.device)
        finite_t = torch.isfinite(h).all(dim=2).all(dim=0) & torch.isfinite(c).all(dim=2).all(dim=0)
        if not bool(finite_t.all()):
            keep = finite_t.view(1, -1, 1)
            h = torch.where(keep, h, torch.zeros_like(h))
            c = torch.where(keep, c, torch.zeros_like(c))
        index = torch.as_tensor(basin_ids, dtype=torch.long, device=h.device)
        self._h_cache.index_copy_(1, index, h)
        self._c_cache.index_copy_(1, index, c)
        finite = finite_t.cpu().numpy()
        self._has_state[basin_ids] = finite  # a non-finite state (e.g. after a NaN forcing) is never carried
        self._state_end[basin_ids] = np.asarray(last_dates, dtype="datetime64[ns]")
        return int((~finite).sum())

    # ------------------------------------------------------------------
    # Training epoch
    # ------------------------------------------------------------------
    def _train_epoch(self, epoch: int):
        self.model.train()
        self.experiment_logger.train()

        self._reset_state_cache()
        ablate_state_carry = bool(getattr(self.cfg, "ablate_state_carry", False))
        burn_in = getattr(self, "_burn_in", None)
        if burn_in is None and int(getattr(self.cfg, "persistent_burn_in_windows", 0) or 0) > 0:
            burn_in = self._burn_in = BurnIn(self.cfg.persistent_burn_in_windows)
        if burn_in is not None:
            burn_in.start_epoch()
        state_probe = getattr(self, "_state_probe", None)
        if state_probe is not None:
            state_probe.start_epoch(epoch, self.optimizer.param_groups[0]["lr"])
        n_updates, n_no_target, n_gap_resets, n_nonfinite_resets = 0, 0, 0, 0
        n_gaps_bridged, n_period_resets, n_steps_skipped = 0, 0, 0

        n_iter = min(self._max_updates_per_epoch, len(self.loader)) if self._max_updates_per_epoch is not None else None
        pbar = tqdm(self.loader, file=sys.stdout, disable=self._disable_pbar, total=n_iter)
        pbar.set_description(f"# Epoch {epoch} (parallel basins, chrono within basin)")

        nan_count = 0
        for i, data in enumerate(pbar):
            if self._max_updates_per_epoch is not None and i >= self._max_updates_per_epoch:
                break

            for key in data.keys():
                if key.startswith("x_d"):
                    data[key] = {k: v.to(self.device) for k, v in data[key].items()}
                elif not key.startswith("date"):
                    data[key] = data[key].to(self.device)

            data = self.model.pre_model_hook(data, is_train=True)

            if "basin_idx" not in data or not torch.is_tensor(data["basin_idx"]):
                raise RuntimeError("Parallel persistent training requires basin_idx in every batch.")
            basin_ids = data["basin_idx"].reshape(data["basin_idx"].shape[0], -1)[:, 0].cpu().numpy()
            if len(np.unique(basin_ids)) != len(basin_ids):
                raise RuntimeError("A parallel batch holds two windows of the same basin -> their states would "
                                   "collide. Fix the sampler.")

            dates = np.asarray(data["date"])
            any_xd = next(iter(data["x_d"].values()))
            if dates.shape[:2] != tuple(any_xd.shape[:2]):
                raise RuntimeError(f"Parallel persistent training: date array {dates.shape} does not match x_d "
                                   f"{tuple(any_xd.shape[:2])}.")

            # (1) initial state, row by row (zero for rows that cannot carry their basin's state)
            periods = self._window_periods(basin_ids, dates[:, 0])
            hidden, counts = self._gather_states(basin_ids, dates[:, 0], ablate=ablate_state_carry, periods=periods)
            n_gap_resets += counts["gap_resets"]
            n_gaps_bridged += counts["gaps_bridged"]
            n_period_resets += counts["period_resets"]

            carried = getattr(self, "_last_carry", np.zeros(len(basin_ids), dtype=bool))
            if hidden is None:
                carried = np.zeros(len(basin_ids), dtype=bool)
            # optional burn-in: recompute the carried rows' initial states with the current weights
            if burn_in is not None:
                hidden = burn_in.apply(self.model, basin_ids, hidden, carried)
                burn_in.record(basin_ids, data, hidden, carried)
            # optional diagnostics of the cached initial states (changes nothing in training)
            if state_probe is not None:
                state_probe.parallel_batch(basin_ids, data, hidden, carried, n_updates)

            # (2) forward pass over [B, L] -- no flattening, rows are independent basins. In 'carry' mode, steps with
            # missing forcing are skipped by the model (row state unchanged, no prediction) and not scored.
            preds = self.model(data, hidden_state=hidden)
            new_hidden = preds.get("hidden_state", None)
            n_steps_skipped += mask_targets_at_missing_inputs(data, preds.get("input_valid", None))

            if not has_finite_targets(data):
                n_nonfinite_resets += self._store_states(basin_ids, dates[:, -1], new_hidden, periods)
                n_no_target += 1
                continue

            self._add_target_noise(data)

            # every valid step of every row (predict_last_n == seq_length, see validate_persistent_config)
            loss_val, all_losses = self.loss_obj({k: v for k, v in preds.items() if k != "hidden_state"}, data)

            if torch.isnan(loss_val):
                nan_count += 1
                if nan_count > self._allow_subsequent_nan_losses:
                    raise RuntimeError(f"Loss was NaN for {nan_count} times in a row. Stopped training.")
                LOGGER.warning(f"Loss is NaN; ignoring step. (#{nan_count}/{self._allow_subsequent_nan_losses})")
                n_nonfinite_resets += self._store_states(basin_ids, dates[:, -1], new_hidden, periods)
                continue
            nan_count = 0

            # (3) truncated BPTT through the current windows only
            self.optimizer.zero_grad()
            loss_val.backward()
            if self.cfg.clip_gradient_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_gradient_norm)
            self.optimizer.step()
            n_updates += 1

            # (4) store the detached final state of every row in its basin's slot
            n_nonfinite_resets += self._store_states(basin_ids, dates[:, -1], new_hidden, periods)

            pbar.set_postfix_str(f"Loss: {loss_val.item():.4f}")
            self.experiment_logger.log_step(**{k: v.item() for k, v in all_losses.items()})

        if self._gap_mode == "reset":
            gap_text = f"{n_gap_resets} state resets at data gaps"
        else:
            gap_text = (f"{n_gaps_bridged} states carried across data gaps, {n_steps_skipped} time steps with missing "
                        f"forcing skipped, {n_period_resets} state resets at training-period boundaries")
        extra = ""
        if burn_in is not None:
            extra += f"; burn-in of {burn_in.n_windows} window(s): {burn_in.seconds:.1f} s"
        if state_probe is not None:
            state_probe.end_epoch()
            extra += f"; state diagnostics: {state_probe.seconds:.1f} s"
        LOGGER.info(f"Epoch {epoch}: {n_updates} optimizer updates; {n_no_target} batches without observed targets "
                    f"(states propagated, no update); {gap_text}; {n_nonfinite_resets} non-finite states "
                    f"dropped{extra}.")

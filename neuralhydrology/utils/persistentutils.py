"""Helpers shared by persistent-state LSTM training (BaseTrainer) and evaluation (BaseTester).

The persistent-state method (manuscript Sec. 2) requires:
  * single-frequency data split into non-overlapping, chronological segments of length L (Eq. 4-6),
  * homogeneous strategy: B consecutive segments of one basin flattened into one continuous stream of length
    T = B*L (Eq. 7-8); parallel strategy: one segment of each of up to B different basins, kept as [B, L],
  * the loss computed over every valid time step of that stream (Eq. 17, 20),
  * basin-specific (h, c) caches carried from segment to segment (Eq. 10-11). How missing dynamic inputs (forcing)
    are handled is set by 'persistent_gap_handling':
      - 'carry' (default): a time step with a missing input is skipped, i.e. (h, c) is left unchanged and nothing is
        predicted or scored there; a basin's cached state is carried across such gaps (also across segments left out
        because all their inputs are missing) until the basin's next separate training period, the next epoch or the
        next evaluation run;
      - 'reset': segments with any missing input are left out and a cached state is only carried between segments
        that are contiguous in time (the behaviour before 'persistent_gap_handling' existed).

The functions below implement the parts of this logic that the dataset, the model, the trainers and the tester need.
"""
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from pandas.tseries.frequencies import to_offset

LOGGER = logging.getLogger(__name__)


def uses_persistent_state(cfg) -> bool:
    """True if the run uses persistent-state training/evaluation."""
    return bool(getattr(cfg, "persistent_state", False)) and str(cfg.model).lower() == "persistentlstm"


def gap_handling(cfg) -> str:
    """'carry' or 'reset' (see Config.persistent_gap_handling); 'carry' if the config object has no such setting."""
    return str(getattr(cfg, "persistent_gap_handling", "carry")).lower()


def skips_missing_inputs(cfg) -> bool:
    """True if a persistent-state run skips time steps with missing dynamic inputs (persistent_gap_handling: carry)."""
    return uses_persistent_state(cfg) and gap_handling(cfg) == "carry"


def merged_periods(start_dates: List[Any], end_dates: List[Any],
                   step: np.timedelta64) -> List[Tuple[np.datetime64, np.datetime64]]:
    """A basin's periods as sorted, disjoint [start, end] intervals (both ends included).

    Periods that overlap or touch (a start at most one time step after the previous end) are merged, because the data
    between them is continuous. Separate periods are independent processing sequences: no state is carried from one
    to the next.
    """
    step = np.timedelta64(step, "ns")
    spans = sorted((np.datetime64(s, "ns"), np.datetime64(e, "ns")) for s, e in zip(start_dates, end_dates))
    merged: List[List[np.datetime64]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1] + step:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def configured_periods(start_dates: List[Any], end_dates: List[Any],
                       step: np.timedelta64) -> List[Tuple[np.datetime64, np.datetime64]]:
    """merged_periods of a basin's configured period dates, each end date covering its whole day.

    BaseDataset loads every period up to the last second of its end date (end_date + 1 day - 1 s), so for sub-daily
    data the hours of the last day after 00:00 belong to the period. Without this, a window ending on the last day of
    a training period would count as reaching outside the period and be left out ('carry' mode).
    """
    import pandas as pd
    ends = [pd.Timestamp(e) + pd.Timedelta(days=1, seconds=-1) for e in end_dates]
    return merged_periods(start_dates, ends, step)


def period_index(periods: List[Tuple[np.datetime64, np.datetime64]], dates: np.ndarray) -> np.ndarray:
    """Index of the merged period that contains each date (-1 for dates outside every period)."""
    dates = np.asarray(dates, dtype="datetime64[ns]")
    index = np.full(dates.shape, -1, dtype=np.int64)
    for k, (start, end) in enumerate(periods):
        index[(dates >= start) & (dates <= end)] = k
    return index


def window_flags_skipping_missing_inputs(step_valid: np.ndarray, period_idx: np.ndarray, seq_len: int) -> np.ndarray:
    """Training windows usable with persistent_gap_handling 'carry', by window end index.

    A window (the seq_len steps ending at index j) is usable if at least one of its steps has every dynamic input
    (training then skips the missing steps; a window without a single valid step would leave the state unchanged and
    is left out) and all its steps belong to one and the same period (so no window spans two separate periods).
    """
    step_valid = np.asarray(step_valid, dtype=bool)
    period_idx = np.asarray(period_idx)
    n = len(step_valid)
    flags = np.zeros(n, dtype=bool)
    if n < seq_len:
        return flags
    counts = np.concatenate([[0], np.cumsum(step_valid.astype(np.int64))])
    ends = np.arange(seq_len - 1, n)
    any_valid = counts[ends + 1] - counts[ends + 1 - seq_len] > 0
    first, last = period_idx[ends + 1 - seq_len], period_idx[ends]
    # periods are disjoint intervals, so equal period ids at both ends mean every step in between has that id
    one_period = (first == last) & (first >= 0)
    flags[ends] = any_valid & one_period
    return flags


def input_steps_valid(data: Dict[str, Any]) -> Optional[torch.Tensor]:
    """[B, L] bool: True where every dynamic input of the step is finite (None if the batch has no 'x_d')."""
    x_d = data.get("x_d") if isinstance(data, dict) else None
    if not isinstance(x_d, dict) or len(x_d) == 0:
        return None
    valid = None
    for value in x_d.values():
        finite = torch.isfinite(value).reshape(value.shape[0], value.shape[1], -1).all(dim=-1)
        valid = finite if valid is None else valid & finite
    return valid


def mask_targets_at_missing_inputs(data: Dict[str, Any], valid: Optional[torch.Tensor]) -> int:
    """Set the targets of the [B, L] steps where valid is False to NaN (in place), so the masked loss skips them.

    Returns the number of steps masked. Nothing is predicted for a step whose inputs are missing, so its observation
    cannot be scored.
    """
    if valid is None or bool(valid.all()):
        return 0
    for key, value in list(data.items()):
        if key.startswith("y") and torch.is_tensor(value) and tuple(value.shape[:2]) == tuple(valid.shape):
            keep = valid.reshape(*valid.shape, *([1] * (value.dim() - 2)))
            data[key] = torch.where(keep, value, torch.full_like(value, float("nan")))
    return int((~valid).sum())


def carry_decision(mode: str, has_state: np.ndarray, state_end: np.ndarray, state_period: np.ndarray,
                   window_start: np.ndarray, window_period: np.ndarray,
                   step: np.timedelta64) -> Tuple[np.ndarray, Dict[str, int]]:
    """Which rows may start from their basin's cached state (Eq. 11), for rows of one batch.

    mode 'reset' (Eq. 11 of the submitted manuscript): carry only if the cached state ended exactly one time step
    before the window starts; any other row starts from zero.
    mode 'carry': carry whenever the cached state comes from the same period of the same basin. A time gap between
    the cached state and the window (left-out windows without valid inputs) does not reset the state. A cached state
    that ends at or after the window start would come from the window's own time or its future: that never happens
    with chronological sampling, so it raises instead of being used or silently dropped.

    Returns (carry mask, counts) with counts 'gap_resets' (reset mode), 'gaps_bridged' and 'period_resets' (carry
    mode).
    """
    has_state = np.asarray(has_state, dtype=bool)
    state_end = np.asarray(state_end, dtype="datetime64[ns]")
    window_start = np.asarray(window_start, dtype="datetime64[ns]")
    step = np.timedelta64(step, "ns")
    contiguous = np.zeros(has_state.shape, dtype=bool)
    contiguous[has_state] = state_end[has_state] + step == window_start[has_state]
    if mode == "reset":
        carry = has_state & contiguous
        return carry, {"gap_resets": int((has_state & ~contiguous).sum()), "gaps_bridged": 0, "period_resets": 0}
    if mode != "carry":
        raise ValueError(f"Unknown persistent_gap_handling '{mode}'.")
    backward = np.zeros(has_state.shape, dtype=bool)
    backward[has_state] = window_start[has_state] <= state_end[has_state]
    if backward.any():
        raise RuntimeError("Persistent state: a window starts at or before the end of its basin's cached state, so "
                           "carrying the state would reuse information from the window's own time or its future. "
                           "Windows of a basin must be processed in chronological order. Fix the sampler.")
    same_period = np.asarray(state_period) == np.asarray(window_period)
    carry = has_state & same_period
    return carry, {"gap_resets": 0, "gaps_bridged": int((carry & ~contiguous).sum()),
                   "period_resets": int((has_state & ~same_period).sum())}

def _single_value(value: Union[int, Dict[str, int]], name: str) -> int:
    if isinstance(value, dict):
        if len(value) != 1:
            raise ValueError(f"Persistent-state training supports a single frequency, but '{name}' has "
                             f"{len(value)} entries: {value}")
        return int(next(iter(value.values())))
    return int(value)


def single_seq_length(cfg) -> int:
    """Segment length L (seq_length) of a single-frequency run."""
    return _single_value(cfg.seq_length, "seq_length")


def single_predict_last_n(cfg) -> int:
    """predict_last_n of a single-frequency run."""
    return _single_value(cfg.predict_last_n, "predict_last_n")


def validate_persistent_config(cfg) -> None:
    """Raise a ValueError if the configuration cannot reproduce the persistent-state method.

    Without these checks, wrong settings fail silently: overlapping windows would re-process time steps under a
    carried state, predict_last_n < seq_length would shrink the loss to part of each segment, and a model other
    than 'persistentlstm' would ignore persistent_state altogether.
    """
    if not bool(getattr(cfg, "persistent_state", False)):
        if str(cfg.model).lower() == "persistentlstm":
            # without this check the model would silently be trained like a standard LSTM
            raise ValueError("'model: persistentlstm' trains with the persistent-state method and needs "
                             "'persistent_state: true' (see test/test_configs/persistent_lstm_*.test.yml). For a "
                             "standard LSTM use 'model: cudalstm'; for the no-carry ablation keep "
                             "'persistent_state: true' and set 'ablate_state_carry: true'.")
        if bool(getattr(cfg, "ablate_state_carry", False)):
            raise ValueError("'ablate_state_carry' only applies to runs with 'persistent_state: true'.")
        for key in ("persistent_burn_in_windows", "state_diagnostics_probes_per_epoch"):
            if int(getattr(cfg, key, 0) or 0) > 0:
                raise ValueError(f"'{key}' only applies to runs with 'persistent_state: true'.")
        if bool(getattr(cfg, "parallel_persistent", False)):
            raise ValueError("'training_strategy: parallel' is a persistent-state strategy and needs "
                             "'persistent_state: true' and 'model: persistentlstm'.")
        return

    errors = []
    if str(cfg.model).lower() != "persistentlstm":
        errors.append(f"'persistent_state: true' requires 'model: persistentlstm' (got '{cfg.model}'). To train "
                      f"another model, use that model's own config file (e.g. "
                      f"test/test_configs/cuda_lstm_for_long_memory_basins.test.yml) without the persistent-state "
                      f"keys.")
    if cfg.use_frequencies and len(cfg.use_frequencies) > 1:
        errors.append(f"persistent-state training supports one frequency only (got {cfg.use_frequencies}).")
    if not cfg.non_overlapping_sequences:
        errors.append("'non_overlapping_sequences' must be true: overlapping windows would re-process time steps "
                      "that the carried state has already seen.")
    try:
        seq_len = single_seq_length(cfg)
        predict_last_n = single_predict_last_n(cfg)
    except ValueError as err:
        errors.append(str(err))
    else:
        if predict_last_n != seq_len:
            errors.append(f"'predict_last_n' ({predict_last_n}) must equal 'seq_length' ({seq_len}) so that the "
                          f"loss covers every time step of each segment (manuscript Eq. 17).")
        stride = int(cfg.seq_stride)
        if stride not in (1, seq_len):
            errors.append(f"'seq_stride' must be 1 or equal to 'seq_length' ({seq_len}) for persistent-state "
                          f"training (got {stride}).")
        warmup = int(cfg.eval_warmup_steps)
        if cfg.eval_warmup_from_preceding_period and warmup % seq_len != 0:
            errors.append(f"'eval_warmup_steps' ({warmup}) must be a multiple of 'seq_length' ({seq_len}) when "
                          f"'eval_warmup_from_preceding_period' is true, so that scoring starts exactly at the "
                          f"period start date.")
    if bool(getattr(cfg, "parallel_persistent", False)):
        try:
            cfg.parallel_persistent_n_basins
        except (ValueError, TypeError) as err:
            errors.append(str(err))
    try:
        burn_in = int(getattr(cfg, "persistent_burn_in_windows", 0) or 0)
        int(getattr(cfg, "state_diagnostics_probes_per_epoch", 0) or 0)
        int(getattr(cfg, "state_diagnostics_n_basins", 8) or 8)
    except (ValueError, TypeError) as err:
        errors.append(str(err))
        burn_in = 0
    if burn_in > 0 and not bool(getattr(cfg, "parallel_persistent", False)):
        errors.append("'persistent_burn_in_windows' is implemented for 'training_strategy: parallel' only.")
    if burn_in > 0 and bool(getattr(cfg, "ablate_state_carry", False)):
        errors.append("'persistent_burn_in_windows' has no effect with 'ablate_state_carry: true' (no state is carried).")
    try:
        gap_handling(cfg)
    except ValueError as err:
        errors.append(str(err))
    if cfg.persistent_state_init_file is not None and cfg.eval_warmup_from_preceding_period:
        errors.append("'persistent_state_init_file' and 'eval_warmup_from_preceding_period' are mutually exclusive: "
                      "a loaded state already summarizes the history before the period start.")
    if errors:
        raise ValueError("Invalid persistent-state configuration:\n  - " + "\n  - ".join(errors))


def frequency_time_step(freq: str) -> Optional[np.timedelta64]:
    """Length of one time step of a fixed frequency (e.g. '1D', '1h', '15min'), or None if not fixed."""
    try:
        return np.timedelta64(int(to_offset(freq).nanos), "ns")
    except (ValueError, TypeError, AttributeError):
        return None


def infer_time_step(dates: np.ndarray, freq: Optional[str] = None) -> np.timedelta64:
    """Time step of a dataset, from its frequency string or, if needed, from a [.., L] array of window dates."""
    step = frequency_time_step(freq) if freq is not None else None
    if step is not None:
        return step
    dates = np.asarray(dates)
    if dates.ndim >= 1 and dates.shape[-1] >= 2:
        return (dates.reshape(-1, dates.shape[-1])[0, 1] - dates.reshape(-1, dates.shape[-1])[0, 0]).astype(
            "timedelta64[ns]")
    raise ValueError(f"Cannot determine the time step for frequency '{freq}' with seq_length 1.")


def select_window_ends(flag: np.ndarray, seq_len: int, stride: int) -> np.ndarray:
    """Window end indices for non-overlapping, chronological segments on a FIXED time grid (manuscript Eq. 4-6).

    Segment k covers steps (k-1)*L .. k*L-1 (0-based), i.e. it ends at index k*L-1. Invalid windows (flag == 0) are
    left out, but the grid itself never shifts, so every kept window still starts exactly L steps after the previous
    grid position. (Thinning the list of valid windows by position, as before, shifted the grid after every gap.)
    """
    stride = int(seq_len) if int(stride) <= 1 else int(stride)
    grid = np.arange(int(seq_len) - 1, len(flag), stride)
    return grid[np.asarray(flag)[grid] == 1]


def contiguous_batches(items: List[Tuple[int, np.datetime64, np.datetime64]], batch_size: int,
                       step: np.timedelta64) -> List[List[int]]:
    """Group one basin's windows into batches of up to `batch_size` windows that are contiguous in time.

    `items` holds (dataset index, first date, last date) per window. Windows are sorted chronologically and split
    into runs wherever a window does not start exactly one time step after the previous window ended (a data gap).
    Each run is cut into batches of `batch_size` consecutive windows; only the last batch of a run can be shorter.
    Flattening a batch therefore always gives a truly continuous stream (manuscript Sec. 2.3).
    """
    items = sorted(items, key=lambda x: x[1])
    batches: List[List[int]] = []
    current: List[int] = []
    previous_end = None
    for idx, start, end in items:
        breaks_run = previous_end is not None and start != previous_end + step
        if current and (breaks_run or len(current) == batch_size):
            batches.append(current)
            current = []
        current.append(idx)
        previous_end = end
    if current:
        batches.append(current)
    return batches


def unflatten_time_batch(value: Any, batch_size: int, seq_len: int) -> Any:
    """Inverse of the [B, L, ...] -> [1, B*L, ...] flattening, for tensors that have that flattened shape."""
    if torch.is_tensor(value) and value.dim() >= 2 and value.shape[0] == 1 and value.shape[1] == batch_size * seq_len:
        return value.reshape(batch_size, seq_len, *value.shape[2:])
    return value


def unflatten_predictions(predictions: Dict[str, Any], batch_size: int, seq_len: int) -> Dict[str, Any]:
    """Model outputs reshaped back to [B, L, ...] so that the loss scores every step of every segment."""
    return {key: unflatten_time_batch(value, batch_size, seq_len)
            for key, value in predictions.items() if key != "hidden_state"}


def has_finite_targets(data: Dict[str, Any]) -> bool:
    """True if any target value in the batch is finite (otherwise the batch carries no supervision)."""
    for key, value in data.items():
        if key.startswith("y") and torch.is_tensor(value) and bool(torch.isfinite(value).any()):
            return True
    return False


def state_is_finite(hidden: Optional[Tuple[torch.Tensor, torch.Tensor]]) -> bool:
    """True if a cached (h, c) contains only finite values."""
    if hidden is None:
        return True
    return all(bool(torch.isfinite(t).all()) for t in hidden)

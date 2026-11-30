"""Batch sampler for the parallel persistent-state strategy (several basins per batch, no flattening)."""
import logging
import random
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
from torch.utils.data import Sampler

LOGGER = logging.getLogger(__name__)

# (basin id, dataset index) of one window
_Window = Tuple[int, int]


class ParallelBasinBatchSampler(Sampler[List[int]]):
    """Yields mini-batches that hold one window of each of several basins at the same time level.

    The persistent state stays correct because three rules always hold:

    1. A batch holds at most one window per basin, so every row of the batch has its own (h, c).
    2. The windows of every basin are yielded in chronological order (A1 before A2 before A3).
    3. Time levels are defined by DATE, not by a window's position in its basin's list: level k holds the windows that
       start in the k-th block of `window_span` (= seq_length time steps) after the earliest window start. A basin that
       lost windows (e.g. missing forcing) or starts later therefore stays aligned in time with the other basins.
       Two windows of one basin never fall into the same level, because windows do not overlap.

    Levels are processed in chronological order. Within a level the basins are shuffled (a new order every epoch,
    reproducible from `seed`) and split into batches of `n_basins_per_batch`.

    fill_partial_batches=False (default): every batch holds windows of one level only, so the last batch of a level can
    hold fewer basins ("move to level k+1 only after all basins finished level k").
    fill_partial_batches=True: that last batch is topped up with level k+1 windows of basins that are not in it, and
    is yielded before any other level k+1 batch. Rules 1-2 still hold; batches are full except near the very end.

    The trainer, not the sampler, decides whether a cached state may be carried into a window (persistent_gap_handling:
    with 'carry' across left-out windows of the same training period, with 'reset' only into the next contiguous
    window). Rule 2 guarantees that a state is never carried backwards in time.
    """

    def __init__(self, basin_to_items: Dict[int, List[Tuple[int, Any, Any]]], n_basins_per_batch: int,
                 step: np.timedelta64, fill_partial_batches: bool = False, seed: int = 0):
        """
        Parameters
        ----------
        basin_to_items
            basin id -> list of (dataset index, first date, last date) of that basin's windows.
        n_basins_per_batch
            Maximum number of basins (one window each) in a batch.
        step
            Length of one time step.
        fill_partial_batches
            Top up the last, partial batch of a level with next-level windows (see class docstring).
        seed
            Base seed; the shuffle of epoch e uses seed + e.
        """
        if int(n_basins_per_batch) < 1:
            raise ValueError("n_basins_per_batch must be >= 1.")
        self.n_basins_per_batch = int(n_basins_per_batch)
        self.fill_partial_batches = bool(fill_partial_batches)
        self.seed = int(seed)
        self._epoch = 0
        self._batches: Optional[List[List[int]]] = None
        self._batches_epoch: Optional[int] = None

        basin_to_items = {b: items for b, items in basin_to_items.items() if len(items) > 0}
        if not basin_to_items:
            raise ValueError("The parallel sampler needs at least one basin with at least one window.")

        step = np.timedelta64(step, "ns")
        first_idx, first_start, first_end = next(iter(basin_to_items.values()))[0]
        first_start, first_end = np.datetime64(first_start, "ns"), np.datetime64(first_end, "ns")
        self.window_span = first_end - first_start + step  # = seq_length time steps
        t0 = min(np.datetime64(start, "ns") for items in basin_to_items.values() for _, start, _ in items)

        levels: Dict[int, List[_Window]] = {}
        for basin, items in basin_to_items.items():
            seen = set()
            for idx, start, end in items:
                start, end = np.datetime64(start, "ns"), np.datetime64(end, "ns")
                if end - start + step != self.window_span:
                    raise ValueError(f"Basin {basin}: window {idx} spans {end - start + step}, expected "
                                     f"{self.window_span}. All windows must have the same length.")
                level = int((start - t0) // self.window_span)
                if level in seen:
                    raise ValueError(f"Basin {basin} has two windows in time level {level}: windows overlap. Use "
                                     f"'non_overlapping_sequences: true'.")
                seen.add(level)
                levels.setdefault(level, []).append((int(basin), int(idx)))

        # chronological list of levels; within a level, a fixed (basin-sorted) order that is shuffled per epoch
        self._levels: List[List[_Window]] = [sorted(levels[k]) for k in sorted(levels)]
        self.n_basins = len(basin_to_items)
        self.n_windows = sum(len(items) for items in basin_to_items.values())

        batches = self._get_batches()
        sizes = np.array([len(b) for b in batches])
        LOGGER.info(f"### Parallel persistent sampler: {self.n_windows} windows of {self.n_basins} basins in "
                    f"{len(self._levels)} time levels -> {len(batches)} batches per epoch "
                    f"(up to {self.n_basins_per_batch} basins per batch, "
                    f"fill_partial_batches={self.fill_partial_batches}); "
                    f"{int((sizes < self.n_basins_per_batch).sum())} batches hold fewer basins.")

    def set_epoch(self, epoch: int) -> None:
        """Call once per epoch so that the basin order within each level changes (reproducibly, given the seed)."""
        self._epoch = int(epoch)

    def _get_batches(self) -> List[List[int]]:
        if self._batches is None or self._batches_epoch != self._epoch:
            self._batches = self._make_batches(random.Random(self.seed + self._epoch))
            self._batches_epoch = self._epoch
        return self._batches

    def _make_batches(self, rng: random.Random) -> List[List[int]]:
        n = self.n_basins_per_batch
        batches: List[List[_Window]] = []
        carry: List[_Window] = []  # last, partial batch of the previous level (only with fill_partial_batches)
        for level in self._levels:
            windows = list(level)
            rng.shuffle(windows)
            if carry:
                carry_basins = {basin for basin, _ in carry}
                fill, rest = [], []
                for window in windows:
                    if len(carry) + len(fill) < n and window[0] not in carry_basins:
                        fill.append(window)
                    else:
                        rest.append(window)
                # yielded before every other batch of this level, so carried basins keep their order
                batches.append(carry + fill)
                windows, carry = rest, []
            for start in range(0, len(windows), n):
                chunk = windows[start:start + n]
                if len(chunk) < n and self.fill_partial_batches:
                    carry = chunk
                else:
                    batches.append(chunk)
        if carry:
            batches.append(carry)
        return [[idx for _, idx in batch] for batch in batches]

    def __len__(self) -> int:
        return len(self._get_batches())

    def __iter__(self) -> Iterator[List[int]]:
        yield from self._get_batches()


# Persistent-State LSTM for NeuralHydrology: homogeneous and parallel training

This repository extends the [NeuralHydrology](https://github.com/neuralhydrology/neuralhydrology) framework with
**persistent-state training** of LSTM rainfall-runoff models. Instead of starting every training sample from a zero
state, the LSTM carries each basin's hidden and cell state `(h, c)` from one segment of the basin's record to the next,
so that hydrological memory (snow, soil moisture, groundwater) is not cut off at the end of a fixed input window.

The repository contains **two training strategies** for the same persistent-state LSTM:

| | Homogeneous persistent LSTM | Parallel persistent LSTM |
|---|---|---|
| One training batch holds | consecutive segments of **one basin** | one segment of **many different basins**, at the same time |
| Config | `training_strategy: homogeneous` (default) | `training_strategy: parallel` |

Both strategies use the same model, the same segments, the same loss and the same evaluation code; only the way the
segments are grouped into batches differs. The sections below explain both in detail.

The configuration files with **every test of our paper** (the experiments planned after the review of our manuscript)
are in [`test/test_configs/combined_paper/`](test/test_configs/combined_paper/): `combined_paper_regimes.yml`, the
regime study for the publication (about 250 basins chosen by hydrological regime, equal-budget tuning, per-regime and
seasonal statistics; about 3 days on 2 GPUs), `combined_paper_one_day.yml`, the pilot (all tests on 40 basins, about
one day), and `combined_paper.yml`, the same tests on all 516 basins; see
[Paper experiments](#8-paper-experiments-the-configuration-files-we-use).

---

## Contents

1. [Why persistent-state training](#1-why-persistent-state-training)
2. [Strategy 1: homogeneous persistent LSTM](#2-strategy-1-homogeneous-persistent-lstm-one-basin-per-batch)
3. [Strategy 2: parallel persistent LSTM](#3-strategy-2-parallel-persistent-lstm-many-basins-per-batch)
4. [The two strategies side by side](#4-the-two-strategies-side-by-side)
5. [Stale states: the limitation of the homogeneous strategy and how the parallel strategy addresses it](#5-stale-states-the-limitation-of-the-homogeneous-strategy-and-how-the-parallel-strategy-addresses-it)
6. [What both strategies share](#6-what-both-strategies-share)
7. [Configuration](#7-configuration)
8. [Paper experiments: the configuration files we use](#8-paper-experiments-the-configuration-files-we-use)
9. [Reproducing earlier results](#9-reproducing-earlier-results)
10. [Tests](#10-tests)
11. [Repository layout](#11-repository-layout)
12. [Version history](#12-version-history)
13. [Relationship to NeuralHydrology and citation](#13-relationship-to-neuralhydrology-and-citation)

---

## 1. Why persistent-state training

The standard way to train an LSTM on hydrological time series, here called **FSSTS-LSTM** (fixed-sequence,
state-reset training; NeuralHydrology's `cudalstm`), cuts the record into input windows of fixed length (e.g. 365
days), starts each window from a zero state and scores the last step(s). Two consequences:

- the model can use at most one window of past information, and
- training (fresh window, zero state) differs from how an LSTM is often run in practice: forward in time as one
  continuous state, as in the NextGen framework.

**Persistent-state training** splits each basin's record into **non-overlapping, consecutive segments** of `L` time
steps on a fixed time grid and carries the basin's state from one segment to the next:

```
basin A:   | A1 | A2 | A3 | A4 | A5 | ... |        segment k = time steps (k-1)L+1 ... kL
              └─(h,c)─┘└─(h,c)─┘└─(h,c)─┘           the state at the end of A_k is the initial state of A_k+1
```

- Every time step of every segment is scored (`predict_last_n = seq_length`); missing targets are masked in the loss.
- Gradients flow only through the current batch (truncated backpropagation through time): after each optimizer
  update the final states are **detached** and stored in a per-basin cache.
- The cache is emptied at the start of every epoch, so every epoch runs each basin forward from a zero state.
- Evaluation runs each basin as **one continuous stream** over the evaluation period, after a warm-up.

How the segments are grouped into batches is what distinguishes the two strategies.

---

## 2. Strategy 1: homogeneous persistent LSTM (one basin per batch)

`training_strategy: homogeneous` (the default). This is the method of the first version of our manuscript.

**One batch = `batch_size` (B) consecutive segments of ONE basin**, flattened into one continuous stream of `B x L`
time steps (`[B, L, features] -> [1, B*L, features]`). The basin's static attributes are attached to every step.

```
Segments (L steps each):   basin A: A1 A2 A3 A4 A5 A6 ...   basin B: B1 B2 B3 ...   basin C: C1 C2 C3 ...

Homogeneous, B = 3:
  update 1:  [A1 A2 A3]   one stream of 3L steps, from A's cached state (zero at the start of the epoch)
  update 2:  [C1 C2 C3]   basins are interleaved at random ...
  update 3:  [B1 B2 B3]
  update 4:  [A4 A5 A6]   ... but every basin moves forward in time: A4-A6 start from the state that A3 ended with,
                          which was computed in update 1
```

Per epoch (`neuralhydrology/training/basetrainer.py`, `BasinChronoInterleaveBatchSampler`):

1. Each basin's segments are grouped into batches of up to `B` time-contiguous segments.
2. The batches of all basins are interleaved in a random order (new each epoch, reproducible from `seed`); within a
   basin they always come in chronological order.
3. For each batch: start from the basin's cached state, run the flattened stream, compute the loss over every valid
   step, update the weights, store the detached final state as the basin's cached state.

Properties:

- **Gradient depth** (how far back one update backpropagates): `B x L` time steps.
- Each update learns from **one basin** only.
- The LSTM processes one stream per update (batch size 1 for the GPU), which makes long streams slow.
- **State age**: between two batches of the same basin, the other basins' batches are processed, so a cached state is
  reused after about as many weight updates as there are basins (see [Section 5](#5-stale-states-the-limitation-of-the-homogeneous-strategy-and-how-the-parallel-strategy-addresses-it)).

---

## 3. Strategy 2: parallel persistent LSTM (many basins per batch)

`training_strategy: parallel`. A **non-homogeneous** batch: it mixes basins.

**One batch = one segment of each of up to `parallel_persistent_n_basins` (n) DIFFERENT basins at the same time
level**, kept as `[n, L, features]` (no flattening). Every row has its own `(h, c)`, gathered from and written back to
its basin's slot in the cache.

```
Parallel, every basin in every batch (n = number of basins):
  update 1:  [A1, B1, C1]   3 rows of L steps; every row starts from zero (start of the epoch)
  update 2:  [A2, B2, C2]   every row starts from its basin's state cached in update 1
  update 3:  [A3, B3, C3]   ... cached in update 2

Parallel, fewer basins per batch than basins (N = 6 basins A-F, n = 3):
  update 1:  [C1, A1, F1]   time level 1, basins shuffled ...
  update 2:  [B1, E1, D1]   ... and split into ceil(N/n) = 2 batches
  update 3:  [A2, D2, C2]   time level 2
  update 4:  [F2, B2, E2]
```

Per epoch (`neuralhydrology/training/parallel_sampler.py`, `neuralhydrology/training/parallelpersistenttrainer.py`):

1. Time levels are defined by **date**: level k holds the segments that start in the k-th block of `L` time steps.
   A basin that starts later, or lost segments to missing forcing, stays aligned in time with the others.
2. Levels are processed in chronological order. Within a level the basins are shuffled (new order each epoch,
   reproducible from `seed`) and split into batches of `n` basins. A batch never holds two segments of one basin, and
   every basin's segments are processed in chronological order.
3. For each batch: gather each row's initial state from its basin's cache (zero if there is none), run `[n, L]`,
   compute the loss over every valid step of every row, update the weights, scatter the detached final states back.

Properties:

- **Gradient depth**: `L` time steps.
- Each update learns from **n basins** at once (like FSSTS-LSTM, whose batches also mix basins).
- The LSTM processes n streams in parallel, so the GPU is used efficiently.
- **State age**: about `ceil(N / n)` updates; with every basin in every batch it is exactly **1**: the state was
  computed in the previous update.
- `parallel_fill_partial_batches: true` tops up the last, partial batch of a level with next-level segments of other
  basins, so that (almost) every batch is full.
- Optional **burn-in** (`persistent_burn_in_windows`, Section 5) refreshes the carried states with the current weights.

---

## 4. The two strategies side by side

| | Homogeneous | Parallel |
|---|---|---|
| Config | `training_strategy: homogeneous` | `training_strategy: parallel` |
| One batch | `batch_size` consecutive segments of one basin | one segment of each of up to `parallel_persistent_n_basins` basins, same time level |
| LSTM input per update | `[1, B*L, F]` (flattened) | `[n, L, F]` |
| Gradient depth | `B x L` | `L` |
| Basins per update | 1 | n (up to all training basins) |
| Order | basins interleaved at random, chronological within a basin | time level by time level, basins shuffled within a level |
| Updates per epoch | about `N x ceil(W / B)` | about `W x ceil(N / n)` |
| State age (updates between computing and reusing a state) | about N | about `ceil(N / n)`; 1 with all basins per batch |
| Burn-in | not available | `persistent_burn_in_windows` |
| Evaluation | one continuous stream per basin | identical |

N = number of training basins, W = segments per basin, L = `seq_length`, B = `batch_size`, n =
`parallel_persistent_n_basins`, F = number of inputs.

To compare the strategies at the same gradient depth, give the parallel strategy `seq_length` = homogeneous
`batch_size x seq_length`.

---

## 5. Stale states: the limitation of the homogeneous strategy and how the parallel strategy addresses it

A cached state is produced by the forward pass of one update and reused, as the initial state of the basin's next
batch, in a later update. By then the weights have changed, so the reused state is not the state the current weights
would produce: it is **stale**. The **state age** is the number of weight updates in between.

State ages computed with the repository's own samplers for **413 training basins** and the 13-year training period of
the paper configuration (complete data, one epoch):

| Strategy | Segment `L` | Batch | Gradient depth | Updates / epoch | Mean state age | Max state age |
|---|---|---|---|---|---|---|
| Homogeneous | 365 d | 8 segments | 2920 d | 826 | 200 | 771 |
| Homogeneous | 12 d | 8 segments | 96 d | 20,650 | 382 | 4,297 |
| Parallel | 12 d | 8 basins | 12 d | 20,392 | 51.6 | 103 |
| Parallel | 12 d | 32 basins | 12 d | 5,098 | 12.9 | 26 |
| Parallel | 12 d | 128 basins | 12 d | 1,275 | 3.2 | 7 |
| Parallel | 12 d | all 413 basins | 12 d | 395 | 1.0 | 1 |

With the homogeneous strategy, the state age grows with the number of basins and cannot be reduced without changing
what a batch is. With the parallel strategy it is set by the number of basins per batch, down to one update.

Two tools (`neuralhydrology/training/statediagnostics.py`; default off, no effect on other runs):

- **State diagnostics** (both strategies): for a few probe basins, several times per epoch, the current weights are
  run over the basin's earlier segments of the epoch (with the same resets) and the resulting *fresh* state is
  compared with the cached one: state age, parameter drift, relative gap of `h` and `c`, loss and gradient (cosine
  similarity) from either state. Written to `<run_dir>/state_diagnostics.csv`. Training is unchanged (tested bit for
  bit).
- **Burn-in** (parallel strategy; Kapturowski et al., 2019): before every update, each carried state is recomputed,
  without gradient, by running the current weights over the basin's last m segments from the state the oldest of
  them started from.

---

## 6. What both strategies share

- **Model**: `persistentlstm` (`neuralhydrology/modelzoo/persistentlstm.py`), the same input layer, LSTM and head as
  NeuralHydrology's `cudalstm`; the weights of a trained persistent model can be loaded into `cudalstm` and vice
  versa.
- **Segments**: non-overlapping segments on a fixed time grid (`non_overlapping_sequences: true`,
  `seq_stride = seq_length`, `predict_last_n = seq_length`); a basin index travels with every sample.
- **Loss**: the masked loss over every valid time step of every segment (missing targets are skipped). A batch
  without any observed target propagates the state but makes no update.
- **Missing forcing** (`persistent_gap_handling`): `carry` (default) skips time steps with missing dynamic inputs
  (state unchanged, no prediction, not scored) and carries the state across them; `reset` leaves out every segment
  with a missing input and restarts the basin from zero after the gap (the behaviour of version 2, for reproducing
  earlier results). With complete forcing both give identical results.
- **State-carry ablation** (`ablate_state_carry: true`): no state is carried between batches (homogeneous: every
  flattened batch starts from zero; parallel: every segment starts from zero), everything else unchanged. Comparing a
  run with and without it isolates the effect of carrying the state.
- **Evaluation** (`neuralhydrology/evaluation/tester.py`): each basin is run as one continuous stream over the
  evaluation period. `eval_warmup_steps` steps of warm-up update the state without being scored; with
  `eval_warmup_from_preceding_period: true` they are taken from the forcing before the period start, so the whole
  period is scored. With a carried state the predictions do not depend on how the stream is cut into segments, so
  evaluation is the same for both strategies.
- **Saved states**: `save_persistent_states: true` writes each basin's final `(h, c)`; `persistent_state_init_file`
  starts a later period from them.
- **Configuration checks** (`validate_persistent_config`, `neuralhydrology/utils/persistentutils.py`) stop a run at
  start-up if its settings would break the method.

---

## 7. Configuration

Install the package (`pip install -e .`, environments in `environments/`) and train or evaluate any configuration
the usual NeuralHydrology way:

```bash
nh-run train --config-file <config.yml>
nh-run evaluate --run-dir <run directory>
```

The config file alone decides what runs: `model: persistentlstm` with `persistent_state: true` selects persistent-state
training, `training_strategy` the strategy. Every other model (`cudalstm`, `mtslstm`, ...) runs NeuralHydrology's
original training and evaluation, unchanged.

**Homogeneous** (daily data, 365-day segments, 8 per batch):

```yaml
model: persistentlstm
persistent_state: true
training_strategy: homogeneous
seq_length: 365
predict_last_n: 365
non_overlapping_sequences: true
seq_stride: 365
batch_size: 8                          # segments of one basin per batch: gradient depth 8 x 365 days
eval_warmup_steps: 365
eval_warmup_from_preceding_period: true
```

**Parallel** (daily data, 12-day segments, every training basin in every batch):

```yaml
model: persistentlstm
persistent_state: true
training_strategy: parallel
seq_length: 12
predict_last_n: 12
non_overlapping_sequences: true
seq_stride: 12
parallel_persistent_n_basins: 413      # basins per batch (here: every training basin)
batch_size: 413
parallel_fill_partial_batches: true
eval_warmup_steps: 372                 # a multiple of seq_length
eval_warmup_from_preceding_period: true
```

All persistent-state keys:

| Key | Default | Meaning |
|---|---|---|
| `persistent_state` | `false` | Persistent-state training and evaluation (needs `model: persistentlstm`). |
| `training_strategy` | `homogeneous` | `homogeneous` or `parallel`. |
| `parallel_persistent_n_basins` | `batch_size` | Parallel: maximum number of basins per batch. |
| `parallel_fill_partial_batches` | `false` | Parallel: top up the last batch of a time level with next-level segments of other basins. |
| `seq_length`, `predict_last_n`, `seq_stride` | | Segment length `L`; `predict_last_n` must equal `seq_length`, `seq_stride` must be 1 or `seq_length`. |
| `non_overlapping_sequences` | `false` | Must be `true` for persistent-state runs. |
| `batch_size` | | Homogeneous: segments per batch (gradient depth `batch_size x seq_length`). |
| `eval_warmup_steps` | `0` | Warm-up steps before scoring starts. |
| `eval_warmup_from_preceding_period` | `false` | Take the warm-up from the forcing before the period start (warm-up must be a multiple of `seq_length`). |
| `persistent_gap_handling` | `carry` | `carry` or `reset` at missing forcing (Section 6). |
| `ablate_state_carry` | `false` | Carry no state between batches (ablation). |
| `persistent_burn_in_windows` | `0` | Parallel: recompute carried states over the last m segments before every update. |
| `state_diagnostics_probes_per_epoch` | `0` | Stale-state diagnostics: probes per epoch (0 = off). |
| `state_diagnostics_n_basins` | `8` | Number of probe basins. |
| `save_persistent_states` | `false` | Write each basin's final state at evaluation. |
| `persistent_state_init_file` | none | Start evaluation from saved states. |
| `qobs_15min_to_utc` | `true` | 15-min CAMELS-US data: convert USGS time stamps to UTC. |

Do not turn a persistent config into a baseline by changing only its `model:` line: the remaining persistent keys
would not describe the baseline, and the run stops with an error. Use the baseline's own config.

---

## 8. Paper experiments: the configuration files we use

### The combined paper (both strategies): `combined_paper.yml`

**[`test/test_configs/combined_paper/combined_paper.yml`](test/test_configs/combined_paper/combined_paper.yml) is the
configuration file we use to run every test of our paper** after the review of our manuscript: the homogeneous and
the parallel strategy, compared with FSSTS-LSTM and MTS-LSTM on the same data and settings. Its runner,
`combined_paper.py` in the same folder, reads only this file.

- **Data and split**: hourly CAMELS-US (NLDAS forcing), the benchmark split of Gauch et al. (2021): training
  1 Oct 1990 - 30 Sep 2003, validation 1 Oct 2003 - 30 Sep 2008, test 1 Oct 2008 - 30 Sep 2018; 103 basins held out
  for an ungauged test, the others train. Daily models use the daily means of the same data.
- **Identical for every model**: inputs (11 forcings, 27 static attributes), target, hidden size 256, MSE loss, Adam,
  learning-rate schedule, dropout, gradient clipping. Seeds 111-555: all 5 for the main comparison, the first 3 for
  most other tests (the synthetic test uses its own small setup on synthetic basins).
- **Models are short names**: `fssts-d365` (FSSTS-LSTM, 365-day window), `mts` (MTS-LSTM), `homog-d365x8`
  (homogeneous, 8 x 365-day segments per batch), `par-d12-all` (parallel, 12-day segments, every basin per batch),
  `par-d12-32` (32 basins per batch); options `+nocarry` (ablation), `+burn4` (burn-in over 4 segments), `+diag`
  (state diagnostics); `h` instead of `d` for hourly. A model used by several tests is trained once.

The tests (each lists the models it trains and the evaluations it needs, with the question it answers):

| Test | Priority | What it shows |
|---|---|---|
| `main` | 1 | Both strategies against FSSTS-LSTM and MTS-LSTM, daily and hourly, gauged and ungauged basins |
| `depth_and_carry` | 1 | Carrying the state vs not carrying it, at every gradient depth (truncation length) |
| `state_age` | 1 | How stale reused states are and whether it matters: homogeneous vs parallel, basins per batch, burn-in |
| `train_deploy` | 1 | Window-trained models run as one continuous state (as in NextGen), and persistent models run with windows |
| `cost` | 1 | Training time, GPU memory, time to accuracy, scaling with basins and resolution (incl. 15-min input) |
| `memory_horizon` | 2 | How much past information the models use: context length, warm-up length, response to one year of changed precipitation |
| `where_it_helps` | 2 | In which basins and flow regimes carrying the state helps (basin attributes, hydrological signatures) |
| `synthetic_memory` | 2 | Synthetic basins with known groundwater residence times; linear probes of the cell state |
| `ordering_bias` | 3 | Whether chronological training within an epoch favours the last training years |
| `missing_forcing` | 3 | Robustness to gaps in the forcing (`carry` vs `reset`) |

Run (from the repository root):

```bash
export PYTHONPATH=$PWD
python test/test_configs/combined_paper/combined_paper.py plan    --out-dir ~/combined_paper              # runs, epochs, rough GPU hours
python test/test_configs/combined_paper/combined_paper.py run     --out-dir ~/combined_paper --gpus 0 1 --check-only
python test/test_configs/combined_paper/combined_paper.py run     --out-dir ~/combined_paper --gpus 0 1   # train + evaluate
python test/test_configs/combined_paper/combined_paper.py results --out-dir ~/combined_paper              # tables + figures
python test/test_configs/combined_paper/combined_paper.py figures --out-dir ~/combined_paper              # figures only
```

- `run` continues where it stopped: finished runs are kept, missing or failed ones are trained, and a run whose
  settings changed in the YAML file is trained again in a new folder.
- `--priority 1` runs only the priority-1 tests; `--tests main state_age` and `--resolutions daily` select further.
- `--smoke-test` runs a tiny version of everything on the repository's 4-basin test data on the CPU, to check the
  whole chain (its numbers mean nothing).
- `results` writes `<out-dir>/results/RESULTS.md`, `tables/*.csv` and `figures/*.png|pdf`. Each test is scored on
  its own seeds, each paired comparison on the seeds both models have; per-basin differences come with bootstrap
  intervals, Wilcoxon tests and Holm's correction.
- `results` also saves `results/figure_data.pkl`: everything the figures need (result tables, basin attributes, the
  hydrograph series). `figures` redraws every figure from that file alone, without data or runs, so the figures can be
  restyled on any machine. Captions are written to `figures/CAPTIONS.md`; the bundled font (Liberation Sans,
  `assets/fonts`, SIL Open Font License) keeps the figures identical on every machine. After drawing, each figure is
  checked for text that overlaps other text or plotted data, and any finding is printed and listed in RESULTS.md.
- Set `data.data_dir` in the YAML file (or `--data-dir`) to your CAMELS-US folder.

### The one-day version: `combined_paper_one_day.yml`

**[`test/test_configs/combined_paper/combined_paper_one_day.yml`](test/test_configs/combined_paper/combined_paper_one_day.yml)
is the configuration file we use to run the paper tests**: every one of the ten tests above, with the same data,
split, model settings and statistics, on a smaller study that runs in about one day on 2 GPUs. What it changes:

| | `combined_paper.yml` (full) | `combined_paper_one_day.yml` |
|---|---|---|
| Basins | 516 (413 train, 103 held out) | 40 spread over the baseflow index (30 train, 10 held out, spread the same way) |
| Seeds | 5 (main models), 3 (other tests) | 3 |
| Main comparison | homogeneous 365 d x 8, parallel 12 d (daily); 438 h x 8, 288 h (hourly) | matched lengths: every persistent segment = the FSSTS-LSTM window (365 d, 4320 h), 1 segment per batch, the same gradient depth for all models |
| Depth test | 5 daily and 4 hourly lengths per method | 3 daily and 2-3 hourly lengths per method |
| Memory test | 5-6 context and warm-up lengths | 4-5 |
| State-age test | 8, 32, 128 or all basins per batch | 3, 10 or all 30 basins per batch; state ages of both samplers also for 413 basins (from the samplers, no training) |
| Timing benchmark | parallel batches of all training basins | parallel batches of 413 basins (random data: the full-scale cost) |
| Where carrying helps | held-out basins | the 30 training basins in the test period |
| Training (cost model) | about 66 GPU hours (old cost model) | about 17 GPU hours, about 25 with evaluations |

```bash
export PYTHONPATH=$PWD
C=test/test_configs/combined_paper/combined_paper_one_day.yml
python test/test_configs/combined_paper/combined_paper.py plan    --config $C --out-dir ~/combined_paper_one_day --draw-basins
python test/test_configs/combined_paper/combined_paper.py run     --config $C --out-dir ~/combined_paper_one_day --gpus 0 1
python test/test_configs/combined_paper/combined_paper.py results --config $C --out-dir ~/combined_paper_one_day
```

The basins are chosen with `data.n_basins` and `data.stratify_by` (one random basin from each of 40 equal-sized
strata of the basins sorted by the attribute; reproducible), the training-time estimate of `plan` with `cost_model`
(calibrated on the hourly homogeneous runs of the full study on our server).

### The regime study: `combined_paper_regimes.yml`

**[`test/test_configs/combined_paper/combined_paper_regimes.yml`](test/test_configs/combined_paper/combined_paper_regimes.yml)**
asks where the persistent strategies should beat window training, and tests it fairly. Same runner, data and model
settings, with its own split by water year: training Oct 1990-Sep 2010, validation Oct 2010-Sep 2012, test
Oct 2012-Sep 2014. What it adds:

| | What | Why |
|---|---|---|
| Basins by regime | `data.regimes`: mutually exclusive groups defined **before training, from training-period data only**, ordered by the time scale of their memory against the input windows (365 d daily, 180 d hourly): multi-year carry-over (`acf_365` >= 0.1, 36 basins), seasonal snow (`frac_snow` >= 0.3), rain-fed groundwater (`baseflow_index` >= 0.65, 38 basins), dry (`aridity` >= 1), flashy (bottom fifth of `memory_days`, little snow: the negative control), intermediate; 40 basins each unless fewer qualify (8 held out per group), spread over `memory_days`; plus two pre-selected groups of an earlier comparison, nonstationary (12) and Pacific-Northwest snow (7) basins | The regimes where memory should matter, a control where it should not, and the two groups in which an earlier version was less accurate than, or as accurate as, FSSTS-LSTM |
| Memory index | `memory_days`: e-folding time of the autocorrelation of standardised daily discharge anomalies, 1990-2010 (the residence time of a linear reservoir); `acf_365`: their one-year autocorrelation | A physical, pre-specified measure of catchment memory |
| Matched lengths, 5 seeds | segment = FSSTS-LSTM window (365 d, 4320 h), 1 segment per batch; identical settings | Only the training strategy differs |
| Equal-budget tuning | `tests.tuning`: 4 variants per strategy (learning rate /3, x1, x3, and one budget knob: `+lrd10`, `homog-d365x4`, `+upd10`, 32 basins per batch); each strategy's best chosen on the **validation** period; the test period only reports the choice | Every strategy at its best for the same effort |
| Per-regime and seasonal statistics | every comparison within each regime (Holm over regimes and pairs) and by season; TOST equivalence test (margin 0.02 NSE) for "no difference"; gain vs `memory_days` with a bootstrap interval of Spearman's rho | Where the strategies differ, and whether a small difference is equivalence |
| Deep and long baselines | FSSTS windows of 90 d to 4 years, homogeneous 4-year gradient depth, carry vs reset at 30 d to 4 years | Truncation length, memory persistence, state reset |
| Synthetic basins | residence times 30-1800 d, with a model deep enough (homogeneous 4 x 365 d) to learn the longest | Known memory beyond the window |
| New figures | regime map, gains by regime, gains by season, accuracy vs training time (frontier), tuning | Show the results above |

New model options: `+lrxK` and `+lrdK` (learning-rate schedule x K or / K) and `+updK` (at least K thousand optimizer
updates, persistent models). New evaluation: `validation` (training basins, validation period; tuning only).

```bash
export PYTHONPATH=$PWD
C=test/test_configs/combined_paper/combined_paper_regimes.yml
python test/test_configs/combined_paper/combined_paper.py plan    --config $C --out-dir ~/combined_paper_regimes --draw-basins
python test/test_configs/combined_paper/combined_paper.py run     --config $C --out-dir ~/combined_paper_regimes --gpus 0 1
python test/test_configs/combined_paper/combined_paper.py results --config $C --out-dir ~/combined_paper_regimes
```

`plan --draw-basins` draws the basins and writes `basin_lists/regimes.csv` (every eligible basin with its regime,
whether it was drawn and its attributes) and `subset.txt` (the thresholds and how many basins qualified per regime).
The cost model estimates about 184 GPU hours of training (it overestimated hourly FSSTS-LSTM about 1.8 x in the pilot).
Hourly FSSTS-LSTM is about a third of it: `--tests main tuning where_it_helps` first gives the headline comparison
early; finished runs are kept.

### Earlier experiment configurations

| Files | Experiments |
|---|---|
| `test/test_configs/run_paper_experiments.py`, `make_paper_results.py` and the `*.test.yml` files below | First manuscript version (homogeneous strategy), Sections 3.1-3.3 |
| `test/test_configs/hess_note_run_experiments.py`, `hess_note_make_results.py`, `hess_note_length_sweep.py`, `hess_note_seg12_all_basins.py` | HESS technical note: parallel strategy vs FSSTS-LSTM and MTS-LSTM, length sweep with state-carry ablation |
| `test/test_configs/parallel_persistent_run_seq365_comparison.py`, `parallel_persistent_make_seq365_results.py` | FSSTS-LSTM-365 vs homogeneous vs parallel at `seq_length: 365` |
| `test/test_configs/persistent_gap_experiment.py`, `persistent_gap_counterfactual.py` | Missing forcing: `carry` vs `reset` |

Configuration files of the first manuscript version (`test/test_configs/`):

| Configuration file | Experiment |
|---|---|
| `persistent_lstm_hourly.test.yml` | Persistent LSTM, hourly data (Section 3.1) |
| `persistent_lstm_15_mint.test.yml` | Persistent LSTM, 15-minute data (Section 3.1) |
| `mts_lstm_hourly.test.yml` | MTS-LSTM, hourly data (Section 3.1) |
| `persistent_lstm_nonstationary_basins.test.yml` | Persistent LSTM, nonstationary basins (Section 3.2) |
| `cuda_lstm_nonstationary_basins.test.yml` | FSSTS-LSTM, nonstationary basins (Section 3.2) |
| `persistent_lstm_for_long_memory_basins.test.yml` | Persistent LSTM, long-memory basins (Section 3.3) |
| `cuda_lstm_for_long_memory_basins.test.yml` | FSSTS-LSTM, long-memory basins (Section 3.3) |
| `parallel_persistentlstm_test.yml` | Example configuration of the parallel strategy |

Before running these on another machine, adjust `data_dir`, `run_dir`, `device` and the basin files.
`run_paper_experiments.py` writes complete configs with one basin list per experiment.

---

## 9. Reproducing earlier results

This repository started from the last commit of version 2 (`majid828/neuralhydrology-persistent-v2`, commit
`e8eabdf`); nothing of version 2 was removed. The homogeneous strategy is the version-2 persistent LSTM:

- With `persistent_gap_handling: reset`, homogeneous training gives weights and test predictions bit-identical to
  version 2, with or without missing forcing.
- With the default `carry`, results are identical to version 2 when the forcing is complete, and differ only where
  forcing is missing (the state is carried across the gap instead of being reset).

Checked on the repository's hourly test data (4 basins, CPU, deterministic). To reproduce version-2 results exactly,
add `persistent_gap_handling: reset` to the config. `python tools/diagnose_persistent_gaps.py <config>` shows whether
your data has forcing gaps.

---

## 10. Tests

All tests need PyTorch and no data except the repository's test data:

```bash
pytest -q test/test_persistent_lstm.py          # persistent LSTM: state continuity, truncation, loss coverage, guards
pytest -q test/test_parallel_persistent.py      # parallel strategy: sampler rules, per-basin states, gaps, guards
pytest -q test/test_persistent_gap_handling.py  # missing forcing: carry and reset
pytest -q test/test_state_diagnostics.py        # diagnostics leave training unchanged; burn-in
pytest -q test/test_combined_paper_setup.py     # the paper configuration file and its runner
pytest -q test/test_model_isolation.py          # non-persistent models identical to upstream NeuralHydrology
pytest -q test/                                 # everything, including NeuralHydrology's own tests
```

`tools/persistent_checks/run_checks.py` checks the version-2 training loop with a NumPy stand-in for PyTorch; it
does not cover the helpers added in this repository, so use the tests above here.

---

## 11. Repository layout

| Path | Contents |
|---|---|
| `neuralhydrology/modelzoo/persistentlstm.py` | Persistent-state LSTM (same layers as `cudalstm`, accepts an initial state, skips missing forcing) |
| `neuralhydrology/training/basetrainer.py` | Homogeneous strategy: sampler and training loop |
| `neuralhydrology/training/parallel_sampler.py` | Parallel strategy: batches by time level |
| `neuralhydrology/training/parallelpersistenttrainer.py` | Parallel strategy: training loop (state gather and scatter, burn-in) |
| `neuralhydrology/training/statediagnostics.py` | Stale-state diagnostics and burn-in |
| `neuralhydrology/training/train.py` | Chooses the trainer from `training_strategy` |
| `neuralhydrology/evaluation/tester.py` | Continuous per-basin evaluation with warm-up (both strategies) |
| `neuralhydrology/datasetzoo/basedataset.py` | Segments on a fixed grid, basin index, warm-up from the preceding period |
| `neuralhydrology/datasetzoo/fifteenminutecamelsus.py` | 15-minute CAMELS-US dataset |
| `neuralhydrology/utils/persistentutils.py` | Shared helpers and configuration checks |
| `test/test_configs/combined_paper/` | **The paper configuration files (`combined_paper_regimes.yml`, `combined_paper_one_day.yml`, `combined_paper.yml`) and their runner** |
| `test/test_configs/` | Earlier experiment runners and configuration files |
| `tools/` | Data diagnostics and checks |

---

## 12. Version history

- **Version 1** (`majid828/neuralhydrology-persistent`, release `v1.0.0`, Zenodo DOI below): homogeneous strategy,
  kept unchanged.
- **Version 2** (`majid828/neuralhydrology-persistent-v2`): corrects the places where version 1 did not do what the
  manuscript describes (table below). Results of version 1 and version 2 are not interchangeable.
- **This repository**: version 2 plus the parallel strategy, missing-forcing handling (`persistent_gap_handling`),
  stale-state diagnostics, burn-in and the paper experiment runners.

Changes from version 1 to version 2:

| # | Manuscript statement | v1 behaviour | v2 behaviour | Files |
|---|---|---|---|---|
| 1 | Loss over all valid steps of the flattened segment, T = BL (Sec. 2.6, Eq. 17, 20) | Only the last `L` steps of each flattened batch were scored (12.5% of training targets for the daily runs, 6.25% for the hourly and 15-min runs) | Predictions are mapped back to `[B, L, ...]`; every valid target of every segment is scored | `training/basetrainer.py`, `utils/persistentutils.py` |
| 2 | Non-overlapping chronological segments `S_k = {(k-1)L+1, ..., kL}`; continuous stream; resets only at basin/epoch boundaries (Sec. 2.2-2.4) | Valid windows were thinned by position, so the grid shifted after gaps and the state was carried across missing data | Segments on a fixed grid; windows with missing targets stay in the stream (loss masks them); batches never span a gap; the state is reset only where the *forcing* has a gap (logged) | `datasetzoo/basedataset.py`, `training/basetrainer.py` |
| 3 | Only the final incomplete segment is discarded (Sec. 2.2) | `drop_last=True` discarded each basin's last `n mod B` full segments every epoch | Every full segment is used once per epoch | `training/basetrainer.py` |
| 4 | States detached and cached after the optimizer update (Eq. 13, Algorithm 1 step 16) | Cached before the update (same values) | Cached after the update | `training/basetrainer.py` |
| 5 | Evaluation over the test period (Sec. 2.9) | Warm-up consumed the first 30-90 days of the test period, which were then not scored | `eval_warmup_from_preceding_period: true`: the warm-up runs on the forcing before the period start, so the whole period is scored (same dates as the baselines) | `datasetzoo/basedataset.py`, configs |
| 6 | States are saved and reloaded for operational initialization (Sec. 1) | Not implemented | `save_persistent_states: true` writes each basin's final `(h, c)` and time stamp; `persistent_state_init_file` initializes a following period from them | `evaluation/tester.py`, `utils/config.py` |
| 7 | Released configs reproduce the manuscript runs (Sec. 5) | Hourly YAML did not parse; dates given as `YYYY-MM-DD hh:mm:ss`, which NeuralHydrology cannot read; an unknown key in the MTS-LSTM config; file names with commas; no seed in the daily configs | Fixed indentation, dates as `DD/MM/YYYY` (same days), unknown key removed, renamed files, seeds added | `test/test_configs/` |
| 8 | 15-min forcing and discharge describe the same time steps (Sec. 3.1) | USGS local clock time used as if UTC | Converted to UTC with the `tz_cd` column (`qobs_15min_to_utc`, default true) | `datasetzoo/fifteenminutecamelsus.py` |

Further version-2 changes: configuration guards (`validate_persistent_config`); a non-finite state at evaluation is
reset instead of turning the rest of the basin's predictions into NaN; the evaluation loss covers every scored step;
the ablation switch `ablate_state_carry`; the non-persistent (baseline) training and evaluation paths are identical to
upstream NeuralHydrology (checked bit for bit by `.github/workflows/model-isolation.yml`).

Not changed in the code: NeuralHydrology's masked MSE contains a factor 1/2 that the manuscript's loss equations do
not show; changing it would change the effective learning rate of every model.

---

## 13. Relationship to NeuralHydrology and citation

This repository is a derivative of NeuralHydrology. The NeuralHydrology code is the base framework; this repository
adds the persistent-state LSTM, its two training strategies and the changes to the dataset, training and evaluation
workflow that they need. Non-persistent models run NeuralHydrology's original code.

Please cite NeuralHydrology as:

```bibtex
@article{kratzert2022joss,
  title = {NeuralHydrology -- A Python library for Deep Learning research in hydrology},
  author = {Frederik Kratzert and Martin Gauch and Grey Nearing and Daniel Klotz},
  journal = {Journal of Open Source Software},
  publisher = {The Open Journal},
  year = {2022},
  volume = {7},
  number = {71},
  pages = {4050},
  doi = {10.21105/joss.04050},
  url = {https://doi.org/10.21105/joss.04050}
}
```

Version 1.0.0 of the persistent LSTM extension (`majid828/neuralhydrology-persistent`) is archived on Zenodo,
https://doi.org/10.5281/zenodo.20479712. Please cite it as:

```bibtex
@software{shah_persistent_lstm_2026,
  author = {Shah, Majid Hussain},
  title = {Persistent LSTM Extension for NeuralHydrology},
  year = {2026},
  publisher = {Zenodo},
  version = {v1.0.0},
  doi = {10.5281/zenodo.20479712},
  url = {https://doi.org/10.5281/zenodo.20479712}
}
```

References cited above: Gauch, M., Kratzert, F., Klotz, D., Nearing, G., Lin, J., and Hochreiter, S. (2021).
Rainfall-runoff prediction at multiple timescales with a single Long Short-Term Memory network. *Hydrology and Earth
System Sciences*, 25, 2045-2062, https://doi.org/10.5194/hess-25-2045-2021. Kapturowski, S., Ostrovski, G., Quan, J., Munos, R., and Dabney, W. (2019).
Recurrent experience replay in distributed reinforcement learning. *International Conference on Learning
Representations*.

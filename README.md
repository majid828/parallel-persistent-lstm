
# Persistent LSTM Extension for NeuralHydrology (v2)

This code is derived from the open-source NeuralHydrology framework and extends its training workflow by adding persistent hidden- and cell-state handling across sequential hydrological batches. The LSTM carries hydrological memory across non-overlapping, chronological segments of each basin instead of resetting its states for every training sequence.

**This repository (`majid828/parallel-persistent-lstm`) is version 2 plus a second training strategy, the parallel persistent strategy (several basins per batch, no flattening); see [Parallel persistent strategy](#parallel-persistent-strategy).** Everything else, including the default homogeneous strategy, is identical to `majid828/neuralhydrology-persistent-v2`.

**This is version 2 of the repository.** Version 1 (`majid828/neuralhydrology-persistent`, release `v1.0.0`, Zenodo DOI below) is kept unchanged. Version 2 corrects the places where the v1 code did not do what the manuscript describes; see [Changes in version 2](#changes-in-version-2). Results produced with v1 and v2 are not interchangeable.

---

## Main modifications relative to NeuralHydrology

1. Persistent LSTM model: `neuralhydrology/modelzoo/persistentlstm.py`
2. Training workflow (`neuralhydrology/training/basetrainer.py`):
   - per-basin cache of the detached hidden and cell states, carried between chronological segments of the same basin
   - mini-batches of consecutive, time-contiguous segments of one basin, flattened `[B, L, d] -> [1, B*L, d]` into one continuous stream; static attributes reattached
   - basins randomly interleaved every epoch, chronological order within each basin
   - loss over every valid time step of the flattened stream; truncated backpropagation through time (states detached after each optimizer update)
   - states reset at the start of every epoch, at a basin's first segment, and where the forcing record has a gap
3. Evaluation workflow (`neuralhydrology/evaluation/tester.py`): one continuous stream per basin, optional causal warm-up (from the forcing before the period start), optional saving and reloading of final states
4. Dataset handling (`neuralhydrology/datasetzoo/basedataset.py`): non-overlapping segments on a fixed time grid and a basin index per sample (persistent-state runs only)
5. Shared helpers and configuration checks: `neuralhydrology/utils/persistentutils.py`
6. 15-minute CAMELS-US dataset: `neuralhydrology/datasetzoo/fifteenminutecamelsus.py`

---

## Changes in version 2

| # | Manuscript statement | v1 behaviour | v2 behaviour | Files |
|---|---|---|---|---|
| 1 | Loss over all valid steps of the flattened segment, T = BL (Sec. 2.6, Eq. 17, 20) | Only the last `L` steps of each flattened batch were scored (12.5% of training targets for the daily runs, 6.25% for the hourly and 15-min runs) | Predictions are mapped back to `[B, L, ...]`; every valid target of every segment is scored | `training/basetrainer.py`, `utils/persistentutils.py` |
| 2 | Non-overlapping chronological segments `S_k = {(k-1)L+1, ..., kL}`; continuous stream; resets only at basin/epoch boundaries (Sec. 2.2-2.4) | Valid windows were thinned by position, so the grid shifted after gaps and the state was carried across missing data | Segments on a fixed grid; windows with missing targets stay in the stream (loss masks them); batches never span a gap; the state is reset only where the *forcing* has a gap (logged) | `datasetzoo/basedataset.py`, `training/basetrainer.py` |
| 3 | Only the final incomplete segment is discarded (Sec. 2.2) | `drop_last=True` discarded each basin's last `n mod B` full segments every epoch | Every full segment is used once per epoch | `training/basetrainer.py` |
| 4 | States detached and cached after the optimizer update (Eq. 13, Algorithm 1 step 16) | Cached before the update (same values) | Cached after the update | `training/basetrainer.py` |
| 5 | Evaluation over the test period (Sec. 2.9) | Warm-up consumed the first 30-90 days of the test period, which were then not scored | New option `eval_warmup_from_preceding_period: true`: the warm-up runs on the forcing before the period start, so the whole period is scored (same dates as the baselines) | `datasetzoo/basedataset.py`, configs |
| 6 | States are saved and reloaded for operational initialization (Sec. 1) | Not implemented | `save_persistent_states: true` writes each basin's final `(h, c)` and time stamp; `persistent_state_init_file` initializes a following period from them | `evaluation/tester.py`, `utils/config.py` |
| 7 | Released configs reproduce the manuscript runs (Sec. 5) | Hourly YAML did not parse; the hourly and 15-min configs gave dates as `YYYY-MM-DD hh:mm:ss`, which NeuralHydrology cannot read (it expects `DD/MM/YYYY`); the MTS-LSTM config had a key NeuralHydrology does not know (`zero_center_target`, no effect); file names with commas; no seed in the daily configs | Fixed indentation, dates as `DD/MM/YYYY` (same days), unknown key removed, renamed files, seeds added | `test/test_configs/` |
| 8 | 15-min forcing and discharge describe the same time steps (Sec. 3.1) | USGS local clock time used as if UTC | Converted to UTC with the `tz_cd` column (`qobs_15min_to_utc`, default true) | `datasetzoo/fifteenminutecamelsus.py` |

Further v2 changes:
- Configuration guards (`validate_persistent_config`) stop runs whose settings would silently break the method (overlapping windows, `predict_last_n != seq_length`, `seq_stride` not in {1, `seq_length`}, multi-frequency, a model other than `persistentlstm`).
- At evaluation, a non-finite state (e.g. after a NaN forcing value) is reset instead of turning the rest of the basin's predictions into NaN.
- The evaluation loss covers every scored time step.
- Ablation switch `ablate_state_carry: true`: every flattened batch starts from a zero state, with everything else unchanged, to isolate the effect of carrying the state.
- The non-persistent (baseline) training and evaluation paths are identical to upstream NeuralHydrology again: target noise, `UncertaintyTester` sampling, finetuning (frozen modules), the validation-basin subset, `dynamic_learning_rate` (upstream fix #303) and the validation log line are as upstream, and samples of other models carry no `basin_idx`. `.github/workflows/model-isolation.yml` checks this bit for bit against upstream on every push.

Not changed in the code (manuscript wording):
- NeuralHydrology's masked MSE contains a factor 1/2 that Eq. 17 and 20 do not show. Changing it would change the effective learning rate of every model, so the equations should mention it instead.
- Each optimizer update backpropagates through `B*L` time steps (16 days for the daily runs, 16 days hourly, 4 days at 15 min), not only through the `seq_length` window. `batch_size` therefore sets the gradient horizon.

### New configuration keys

| Key | Default | Meaning |
|---|---|---|
| `eval_warmup_from_preceding_period` | `false` | Take the `eval_warmup_steps` warm-up from the forcing before the period start (targets there are always NaN). Requires `eval_warmup_steps` to be a multiple of `seq_length`. |
| `save_persistent_states` | `false` | Write `<run_dir>/<period>/<model_epochXXX>/<period>_persistent_states.p` when results are saved. |
| `persistent_state_init_file` | none | Initialize each basin from a saved state that ends one time step before the evaluation stream starts (stand-alone evaluation only; not combinable with `eval_warmup_from_preceding_period`). |
| `ablate_state_carry` | `false` | Start every flattened batch from a zero state (training and evaluation). |
| `qobs_15min_to_utc` | `true` | Convert USGS 15-min discharge time stamps to UTC using `tz_cd`. |

### Tests

- `pytest -q test/test_persistent_lstm.py` (needs PyTorch, no data): state continuity with the real LSTM, cell-state carry-over, gradient truncation, loss coverage, configuration guards, segment grid and batching.
- `python3 -I tools/persistent_checks/run_checks.py .` (needs only NumPy and pandas): runs the repository's own sampler, training loop, loss and evaluation code with a counting stand-in for the LSTM and checks every state hand-off, reset, scored time step, gap, warm-up and saved state.
- `python tools/diagnose_persistent_gaps.py <config>` (needs your data): per-basin segments, contiguous runs, batches and targets for a real configuration.

---

## Parallel persistent strategy

Set `training_strategy: parallel` (with `persistent_state: true` and `model: persistentlstm`). The default, `training_strategy: homogeneous`, is the method of the manuscript and is unchanged.

| | homogeneous (default) | parallel |
|---|---|---|
| One batch | `batch_size` consecutive windows of ONE basin | one window of each of up to `parallel_persistent_n_basins` DIFFERENT basins at the same time level |
| LSTM input | flattened to `[1, batch_size*seq_length, F]` | kept as `[n_basins, seq_length, F]` (no flattening) |
| Gradient depth | `batch_size * seq_length` | `seq_length` |
| State | one `(h, c)` per basin | one `(h, c)` per basin, gathered and scattered row by row |

How the parallel strategy keeps the persistent state correct (`neuralhydrology/training/parallel_sampler.py`, `parallelpersistenttrainer.py`):

- A batch never holds two windows of the same basin, and every basin's windows are processed in chronological order.
- Time levels are defined by date, not by a window's position in its basin's list, so basins stay aligned in time after a data gap or a later start.
- A row carries its basin's cached state only if that state ended exactly one time step before the row's window starts; otherwise (first window, gap in the forcing, non-finite state) only that row starts from zero.
- Windows whose targets are all missing are kept: the state is propagated through them and the masked loss ignores them (as in v2). A batch without any observed target makes no update.
- The state cache is emptied at the start of every epoch; states are detached after every batch (truncated BPTT).
- Evaluation is the v2 per-basin continuous evaluation; with carried states its predictions do not depend on the training strategy. With `ablate_state_carry: true`, evaluation resets the state every window, as parallel training does.

| Key | Default | Meaning |
|---|---|---|
| `training_strategy` | `homogeneous` | `homogeneous` or `parallel`. |
| `parallel_persistent_n_basins` | `batch_size` | Maximum number of basins per batch (parallel only). |
| `parallel_fill_partial_batches` | `false` | `false`: a batch never mixes time levels, so the last batch of a level can be smaller. `true`: that batch is topped up with next-level windows of other basins. |

`seq_length` is the gradient depth of the parallel strategy. To compare it with the homogeneous strategy at the same gradient depth, set the parallel `seq_length` to the homogeneous `batch_size * seq_length`.

Comparison at `seq_length: 365` (daily, the manuscript's Section 3.2 and 3.3 basins, 5 seeds): FSSTS-LSTM-365 vs persistent LSTM (homogeneous) vs persistent LSTM (parallel). Train and test with `python test/test_configs/parallel_persistent_run_seq365_comparison.py --data-dir <CAMELS-US> --out-dir <out> --gpus 0`, then make the tables and figures with `python test/test_configs/parallel_persistent_make_seq365_results.py --out-dir <out>`.

All training basins in every batch, with short segments (HESS note, default 12 days or 12 hours): `test/test_configs/hess_note_seg12_all_basins.py` trains only the parallel model with `parallel_persistent_n_basins` = number of training basins, copies the basin lists of an earlier `hess_note_run_experiments.py` output folder into a new one, links that folder's FSSTS-LSTM and MTS-LSTM runs (unchanged), and compares them on the held-out basins. Train and test with `PYTHONPATH=$PWD python test/test_configs/hess_note_seg12_all_basins.py run --old-out-dir <earlier out> --out-dir <new out> --resolution daily --gpus 0`, then `... results --out-dir <new out> --resolution daily`. If the test period is not a whole number of segments, every model is scored on the same, shorter test window.

Length sweep with a state-carry ablation (HESS note, ungauged test): `test/test_configs/hess_note_length_sweep.py` trains FSSTS-LSTM at several input-window lengths, the parallel model at several segment lengths (all training basins in every batch), and the same parallel model with `ablate_state_carry: true` at the same segment lengths, each length in its own folder with the basin lists of an earlier output folder; that folder's FSSTS-LSTM (default length) and MTS-LSTM runs are reused. Check with `PYTHONPATH=$PWD python test/test_configs/hess_note_length_sweep.py run --resolution daily --old-out-dir <earlier out> --out-dir <sweep out> --gpus 0 --check-only`, train without `--check-only`, then `... results --resolution daily --old-out-dir <earlier out> --out-dir <sweep out>` for the summary table, paired tests and the figure (median NSE against length and against training time; per-basin effect of carrying the state against snow fraction and baseflow index). Lengths and options are at the top of the file.

Tests: `pytest -q test/test_parallel_persistent.py` (needs PyTorch, no data): sampler rules (one window per basin per batch, chronological order, every window exactly once, levels by date), per-basin outputs equal to one continuous run, row independence, per-row gap resets, non-finite states, configuration guards. Example configuration: `test/test_configs/parallel_persistentlstm_test.yml`.

### Stale states: diagnostics and burn-in

A cached state is produced by the forward pass of one optimizer update and reused, as the initial state of the basin's next unit, in a later update, when the weights have changed. The *state age* is the number of updates in between: about the number of basins for the homogeneous strategy, about basins / basins per batch for the parallel strategy (1 with every basin in every batch). `neuralhydrology/training/statediagnostics.py` adds two options (both strategies unless noted; default off, no effect on other runs):

| Key | Default | Meaning |
|---|---|---|
| `state_diagnostics_probes_per_epoch` | `0` | For `state_diagnostics_n_basins` probe basins, this many times per epoch: run the current weights over the basin's earlier windows of the epoch (with the same resets) and compare the resulting *fresh* state with the cached one: state age, parameter drift, relative gap of h and c, loss and gradient (cosine) from either state. Writes `<run_dir>/state_diagnostics.csv`. Uses eval mode and `torch.autograd.grad`, so training is unchanged (tested bit for bit). |
| `state_diagnostics_n_basins` | `8` | Number of probe basins (drawn once from the seed). |
| `persistent_burn_in_windows` | `0` | Parallel strategy: before every update, recompute each carried state by running the current weights, without gradient, over the basin's last m windows from the state the oldest of them started from (burn-in, Kapturowski et al., 2019). |

Tests: `pytest -q test/test_state_diagnostics.py`.

### Combined paper: every experiment from one file

`test/test_configs/combined_paper/combined_paper.yml` defines every experiment of the combined paper (homogeneous and parallel strategy, the reviewer's comments 2-5 of the EAAI submission and further tests): models are written as short names (`fssts-d365`, `mts`, `homog-d365x8`, `par-d12-all`, `par-d12-32+nocarry`, `par-d12-8+burn4`), each test lists the models it trains and the evaluations it needs, and a model used by several tests is trained once.

```bash
export PYTHONPATH=$PWD
python test/test_configs/combined_paper/combined_paper.py plan    --out-dir ~/combined_paper              # runs, epochs, rough GPU hours
python test/test_configs/combined_paper/combined_paper.py run     --out-dir ~/combined_paper --gpus 0 1 --check-only
python test/test_configs/combined_paper/combined_paper.py run     --out-dir ~/combined_paper --gpus 0 1   # train + evaluate
python test/test_configs/combined_paper/combined_paper.py results --out-dir ~/combined_paper              # RESULTS.md, tables, figures
```

`--priority 1` runs only the tests needed for the resubmission, `--tests main state_age` or `--resolutions daily` select further; `--smoke-test` checks the whole chain on the repository's 4-basin test data on the CPU (its numbers mean nothing). Running `run` again continues where it stopped. Tests (in the YAML file, each with the comment it answers): `main` (both strategies vs FSSTS-LSTM and MTS-LSTM, gauged and ungauged, daily and hourly), `depth_and_carry` (carry vs no carry at every gradient depth), `state_age` (state diagnostics, basins per batch, burn-in), `memory_horizon` (persistent models run as window models of length K, warm-up length, response to one year of changed precipitation), `train_deploy` (window models run as a continuous state, as in NextGen, and the reverse), `cost` (microbenchmark incl. 15-min input, scaling with basins, time to accuracy), `where_it_helps`, `ordering_bias`, `synthetic_memory` (synthetic basins with known groundwater residence times and linear probes of the cell state), `missing_forcing`. Checks: `pytest -q test/test_combined_paper_setup.py`.

## Relationship to NeuralHydrology

This repository is a derivative of the original NeuralHydrology package. The original NeuralHydrology code was used as the base hydrological deep-learning framework, and this repository extends it by adding a Persistent LSTM model and modifying the training and dataset workflow to support persistent hidden-state handling across sequential hydrological batches.

The original NeuralHydrology software should be cited as:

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

---

## Citation for this repository

Version 1.0.0 (the original repository, `majid828/neuralhydrology-persistent`) is archived on Zenodo with DOI:

https://doi.org/10.5281/zenodo.20479712

Please cite this repository as:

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

---

## Selecting the model in the config file

The config file alone decides which model is trained and how; there is nothing else to switch. Train and evaluate any of them the usual way:

```bash
nh-run train --config-file test/test_configs/persistent_lstm_for_long_memory_basins.test.yml
nh-run train --config-file test/test_configs/cuda_lstm_for_long_memory_basins.test.yml
nh-run evaluate --run-dir <run directory>
```

| In the config file | What runs |
|---|---|
| `model: persistentlstm` and `persistent_state: true` | Persistent-State LSTM with the manuscript method (Sec. 2): per-basin state carried across non-overlapping chronological segments, interleaved basins, truncated BPTT, one continuous evaluation stream per basin |
| `model: cudalstm`, `mtslstm`, `ealstm`, ... (no `persistent_state`) | That model with its original NeuralHydrology training and evaluation, unchanged |

Where the code reads this:
- `neuralhydrology/modelzoo/__init__.py` (`get_model`): the `model` key builds the network.
- `neuralhydrology/utils/persistentutils.py` (`uses_persistent_state`): true only for `model: persistentlstm` with `persistent_state: true`. Only then do the trainer (`training/basetrainer.py`), the tester (`evaluation/tester.py`) and the dataset (`datasetzoo/basedataset.py`) switch to the persistent-state code; every other model takes the upstream code path.
- `validate_persistent_config` in the same file stops the run at start-up if the keys do not fit together: `persistent_state: true` with another model, `model: persistentlstm` without `persistent_state: true`, or persistent settings that would break the method (see the guards above).

So to switch models, use that model's own config file. Do not only change the `model:` line of a persistent config: the remaining persistent keys and the persistent sequence length would not describe the baseline, and the run stops with an error that points to the baseline config.

## Manuscript configuration files

The configuration files used to generate the manuscript results are provided in:

`test/test_configs/`

The following configuration files were used for the experiments reported in the manuscript:

| Configuration file | Purpose |
|---|---|
| `persistent_lstm_hourly.test.yml` | Persistent LSTM experiment using hourly hydrological data |
| `persistent_lstm_15_mint.test.yml` | Persistent LSTM experiment using 15-minute hydrological data |
| `persistent_lstm_for_long_memory_basins.test.yml` | Persistent LSTM experiment for long-memory basin analysis |
| `persistent_lstm_nonstationary_basins.test.yml` | Persistent LSTM experiment for nonstationary basin analysis |
| `cuda_lstm_for_long_memory_basins.test.yml` | Standard CUDA LSTM comparison for long-memory basins |
| `cuda_lstm_nonstationary_basins.test.yml` | Standard CUDA LSTM comparison for nonstationary basins |
| `mts_lstm_hourly.test.yml` | Multi-timescale LSTM experiment using hourly hydrological data |

These files define the model settings used in the manuscript, including the model type, basin selection, input features, training period, validation period, test period, sequence length, batch size, and other training options.

Before running them on another machine, adjust `data_dir`, `run_dir`, `device` and the basin files. All configs currently point to the same basin list (`list_250_OWP6.txt`); store one basin list per experiment (high-resolution Washington basins, nonstationary basins, snow-influenced Pacific Northwest basins) and point each config to its own list.

---

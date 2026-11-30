"""Counterfactual gap rules, evaluation only, on the trained runs of persistent_gap_experiment.py.

Same trained weights, test forcing with gaps, persistent_gap_handling 'carry', evaluation batch size 1. A wrapper around
the model restarts a basin from the zero state at the first valid day after a gap, either after every gap or only after
gaps of at least 30 days. Compared with plain 'carry', this shows whether a gap-length limit would help. The rule is
applied here only, for analysis; it is not an option of the training or evaluation code.

    python test/test_configs/persistent_gap_counterfactual.py <out-dir of persistent_gap_experiment.py>

Writes <out-dir>/predictions_counterfactual.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

EXP = Path(sys.argv[1]).expanduser().resolve()


def reset_days(miss: pd.DataFrame, min_len: int) -> dict:
    """basin -> set of dates (first valid day after a gap of at least min_len days)."""
    out = {}
    for b in miss.columns:
        m = miss[b].to_numpy().astype(int)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], m, [0]])))
        days = set()
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s >= min_len and e < len(m):
                days.add(np.datetime64(miss.index[e], "ns"))
        out[str(b).zfill(8)] = days
    return out


def evaluate_with_resets(run_dir: Path, data_dir: Path, restarts: dict) -> pd.DataFrame:
    from neuralhydrology.evaluation import get_tester
    from neuralhydrology.utils.config import Config

    cfg = Config(run_dir / "config.yml")
    cfg.update_config({"data_dir": str(data_dir), "persistent_gap_handling": "carry", "batch_size": 1,
                       "run_dir": str(run_dir)})
    tester = get_tester(cfg=cfg, run_dir=run_dir, period="test", init_model=True)
    model = tester.model
    original = model.forward

    def forward(data, hidden_state=None):
        dates = np.asarray(data["date"]).reshape(-1).astype("datetime64[ns]")
        basin_days = restarts.get(tester._persistent_basin_eval, set())
        cuts = [i for i, d in enumerate(dates) if d in basin_days]
        if not cuts:
            return original(data, hidden_state=hidden_state)
        bounds = [0] + cuts + [len(dates)]
        outs, hidden = [], hidden_state
        for a, b in zip(bounds[:-1], bounds[1:]):
            if a == b:
                continue
            if a in cuts:
                hidden = None                      # restart from zero at the first day after the gap
            piece = {}
            for k, val in data.items():
                if isinstance(val, dict):
                    piece[k] = {f: v[:, a:b] for f, v in val.items()}
                elif torch.is_tensor(val) and val.dim() >= 2 and val.shape[1] == len(dates) and k != "x_s":
                    piece[k] = val[:, a:b]
                else:
                    piece[k] = val
            out = original(piece, hidden_state=hidden)
            hidden = out["hidden_state"]
            outs.append(out)
        y_hat = torch.cat([o["y_hat"] for o in outs], dim=1)
        return {"y_hat": y_hat, "hidden_state": hidden}

    model.forward = forward
    results = tester.evaluate(epoch=cfg.epochs, save_results=False, metrics=["NSE"])  # loads the weights
    rows = []
    for basin, res in results.items():
        xr = res["1D"]["xr"]
        rows.append(pd.DataFrame({"basin": basin, "date": pd.to_datetime(xr["datetime"].values),
                                  "obs": xr["QObs(mm/d)_obs"].values.reshape(-1),
                                  "sim": xr["QObs(mm/d)_sim"].values.reshape(-1)}))
    return pd.concat(rows, ignore_index=True)


def main():
    miss = pd.read_csv(EXP / "missing_forcing.csv", index_col=0, parse_dates=True)
    rules = {"restart after every gap": reset_days(miss, 1), "restart after gaps >= 30 d": reset_days(miss, 30)}
    preds = []
    for run_dir in sorted((EXP / "runs").iterdir()):
        name = run_dir.name.split("_seed")[0]
        if name not in ("carry", "reference"):
            continue
        seed = int(run_dir.name.split("_seed")[1].split("_")[0])
        for rule, days in rules.items():
            print(name, seed, rule, flush=True)
            preds.append(evaluate_with_resets(run_dir, EXP / "data_gaps", days).assign(model=name, seed=seed,
                                                                                       rule=rule))
    pd.concat(preds, ignore_index=True).to_csv(EXP / "predictions_counterfactual.csv", index=False)


if __name__ == "__main__":
    main()
